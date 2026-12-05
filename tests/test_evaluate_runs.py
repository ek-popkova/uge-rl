"""Test-time evaluation driver ``scripts/evaluate_runs.py``.

Fast tests use a fake chunk function (no environment); the slow test runs a real (untrained) PPO checkpoint through the
driver and checks it equals ``common.evaluate.evaluate`` and is independent of ``--workers``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from common.config import REWARDS, TEST_CONDITIONS
from common.metrics import recompute_return
from common.paths import load_eval_episodes
from scripts import evaluate_runs as er


def _make_runs(root: Path, specs: list[tuple[str, str, str, int]]) -> None:
    for algo, reward, variant, seed in specs:
        d = root / "runs" / algo / reward / variant / f"seed{seed}"
        d.mkdir(parents=True)
        (d / "final.pt").write_bytes(b"")


SPECS = [
    ("ppo", "balanced", "main", 0),
    ("ppo", "balanced", "main", 1),
    ("ppo", "default", "main", 0),
    ("ppo", "balanced", "lr=0.0001", 0),
    ("ppo", "balanced", "supp-ppo-kl", 0),
    ("ppo", "speed", "supp-speed", 0),
    ("ppo", "balanced", "tune-default", 99),
]


def fake_chunk(task):
    """Deterministic fake records from the seed (columns needed by ``finalize_frame`` and the summaries)."""
    _agent, condition, reward, seeds = task
    records = []
    for s in seeds:
        crashed = bool(s % 3 == 0)
        length = 10 if crashed else er.condition_duration(condition)
        records.append({
            "seed": s, "episode_return": float(s % 7), "return_env": float(s % 5), "crashed": crashed,
            "completed": not crashed, "truncated": not crashed, "length": length, "sum_high_speed": 0.1 * (s % 11),
            "sum_right_lane": 0.2 * (s % 13), "lane_changes": s % 4, "distance_m": 25.0 * length,
            "mean_speed": 25.0, "overtakes": s % 2, "min_ttc": float("nan"),
        })
    return {"records": records, "steps": sum(r["length"] for r in records), "wall_s": 0.01}


def _run(tmp_path, jobs, seeds, **kw):
    return er.run_jobs(jobs, tmp_path, seeds, chunk_fn=fake_chunk, factory=lambda run: None,
                       extra_meta={"commit": "abc", "dirty": False}, **kw)


def test_discovery_excludes_tuning_and_orders_by_role(tmp_path):
    _make_runs(tmp_path, SPECS)
    runs = er.discover_runs(tmp_path / "runs")
    assert [r.label for r in runs] == [
        "ppo/balanced/main/seed0", "ppo/balanced/main/seed1", "ppo/default/main/seed0",
        "ppo/balanced/lr=0.0001/seed0", "ppo/balanced/supp-ppo-kl/seed0", "ppo/speed/supp-speed/seed0",
    ]
    assert not any(r.variant.startswith("tune-") for r in er.discover_runs(tmp_path / "runs", variants=["tune-*"]))
    assert [r.label for r in er.discover_runs(tmp_path / "runs", rewards=["bal*"], seeds=[1])] == ["ppo/balanced/main/seed1"]
    assert {r.role for r in er.discover_runs(tmp_path / "runs", roles=["supplementary"])} == {"supplementary"}


def test_conditions_per_role(tmp_path):
    _make_runs(tmp_path, SPECS)
    runs = {r.variant: r for r in er.discover_runs(tmp_path / "runs")}
    assert er.conditions_for(runs["main"]) == list(TEST_CONDITIONS)
    assert er.conditions_for(runs["lr=0.0001"]) == ["main"]
    assert er.conditions_for(runs["supp-speed"]) == ["main"]
    with pytest.raises(ValueError):
        er.conditions_for(er.Run("ppo", "balanced", "tune-default", 99, tmp_path))
    jobs = er.plan_jobs(er.discover_runs(tmp_path / "runs"))
    assert len(jobs) == 3 * len(TEST_CONDITIONS) + 3
    assert len(er.plan_jobs(er.discover_runs(tmp_path / "runs"), ["long"])) == 3


def test_outputs_layout_meta_returns_and_loader(tmp_path):
    _make_runs(tmp_path, SPECS)
    seeds = list(range(10000, 10007))
    jobs = er.plan_jobs(er.discover_runs(tmp_path / "runs"), ["main"])
    done = _run(tmp_path, jobs, seeds, chunk_size=3)
    assert len(done) == len(jobs)
    for job in jobs:
        df = pd.read_csv(job.csv(tmp_path))
        assert df["seed"].tolist() == seeds
        assert list(df.columns[:2]) == ["condition", "reward"] and (df["reward"] == job.run.reward).all()
        for name in REWARDS:
            pd.testing.assert_series_equal(df[f"return_{name}"], recompute_return(df, name), check_names=False)
        assert not (job.out_dir(tmp_path) / er.TASK_DIR).exists()  # chunk files removed
        meta = json.loads((job.out_dir(tmp_path) / er.META_NAME).read_text())
        m = meta["conditions"]["main"]
        assert m["n_episodes"] == len(seeds) and m["seeds"] == seeds and m["deterministic"] is True
        assert m["commit"] == "abc" and m["dirty"] is False and m["run_dir"] == str(job.run.run_dir)
        assert meta["model"]["role"] == job.run.role
    speed = pd.read_csv(er.Job(er.discover_runs(tmp_path / "runs", variants=["supp-speed"])[0], "main").csv(tmp_path))
    pd.testing.assert_series_equal(speed["return_speed"], recompute_return(speed, "speed"), check_names=False)
    # The protocol loaders read the files; meta and task files are not mistaken for conditions.
    eps = load_eval_episodes(tmp_path)
    assert set(eps["variant"]) == {"main", "lr=0.0001"} and set(eps["condition"]) == {"main"}
    assert len(load_eval_episodes(tmp_path, include_supplementary=True)) == len(jobs) * len(seeds)


def test_rerun_skips_complete_and_redoes_incomplete(tmp_path):
    _make_runs(tmp_path, SPECS[:1])
    seeds = list(range(10000, 10006))
    jobs = er.plan_jobs(er.discover_runs(tmp_path / "runs"), ["main", "low"])
    assert len(_run(tmp_path, jobs, seeds, chunk_size=2)) == 2
    assert _run(tmp_path, jobs, seeds, chunk_size=2) == []  # everything complete
    truncated = pd.read_csv(jobs[0].csv(tmp_path)).iloc[:-1]
    truncated.to_csv(jobs[0].csv(tmp_path), index=False)
    assert not er.is_complete(jobs[0], tmp_path, seeds)
    assert _run(tmp_path, jobs, seeds, chunk_size=2) == [jobs[0]]
    assert er.is_complete(jobs[0], tmp_path, seeds)
    assert not er.is_complete(jobs[0], tmp_path, seeds + [10099])  # a different plan is not complete


class _Crash(Exception):
    pass


def test_resume_reuses_finished_chunks_and_equals_uninterrupted(tmp_path):
    _make_runs(tmp_path / "a", SPECS[:1])
    _make_runs(tmp_path / "b", SPECS[:1])
    seeds = list(range(10000, 10009))
    job_a = er.plan_jobs(er.discover_runs(tmp_path / "a" / "runs"), ["main"])
    er.run_jobs(job_a, tmp_path / "a", seeds, chunk_size=3, chunk_fn=fake_chunk, factory=lambda r: None)

    job_b = er.plan_jobs(er.discover_runs(tmp_path / "b" / "runs"), ["main"])
    calls, crash = [], [True]

    def crashing(task):
        calls.append(task[3])
        if crash[0] and len(calls) == 2:
            raise _Crash
        return fake_chunk(task)

    with pytest.raises(_Crash):
        er.run_jobs(job_b, tmp_path / "b", seeds, chunk_size=3, chunk_fn=crashing, factory=lambda r: None)
    assert not job_b[0].csv(tmp_path / "b").exists()
    calls.clear()
    crash[0] = False
    er.run_jobs(job_b, tmp_path / "b", seeds, chunk_size=3, chunk_fn=crashing, factory=lambda r: None)
    assert calls == [(10003, 10004, 10005), (10006, 10007, 10008)]  # the finished first chunk is not re-run
    a, b = pd.read_csv(job_a[0].csv(tmp_path / "a")), pd.read_csv(job_b[0].csv(tmp_path / "b"))
    pd.testing.assert_frame_equal(a, b)


def test_cli_refuses_tuning_variant(tmp_path):
    with pytest.raises(SystemExit):
        er.main(["--variant", "tune-default", "--runs-root", str(tmp_path), "--dry-run"])


@pytest.mark.slow
def test_driver_equals_evaluate_and_is_worker_independent(tmp_path):
    from common.evaluate import evaluate
    from ppo.agent import PPOAgent
    from scripts.record_video import load_agent

    import torch

    for root in ("w1", "w2"):  # the same untrained actor in two output trees
        d = tmp_path / root / "runs" / "ppo" / "balanced" / "main" / "seed0"
        d.mkdir(parents=True)
        torch.manual_seed(0)
        PPOAgent().save(str(d / "final.pt"))
    seeds = [10000, 10001, 10002]
    frames = []
    for root, workers in (("w1", 1), ("w2", 2)):
        jobs = er.plan_jobs(er.discover_runs(tmp_path / root / "runs"), ["main"])
        er.run_jobs(jobs, tmp_path / root, seeds, workers=workers, chunk_size=2)
        frames.append(pd.read_csv(jobs[0].csv(tmp_path / root)))
    pd.testing.assert_frame_equal(frames[0], frames[1])
    ref = evaluate(load_agent("ppo", str(tmp_path / "w1" / "runs" / "ppo" / "balanced" / "main" / "seed0" / "final.pt")),
                   "main", "balanced", seeds)
    cols = list(ref.columns)
    pd.testing.assert_frame_equal(frames[0][cols], ref, check_dtype=False)
