"""Night queue (``scripts/run_queue.py``): plans and skip / resume / fresh decisions on a fake results tree.

Fast tier: no environment, no training, no child process.
"""

from __future__ import annotations

import datetime as dt
import os
import sys

import pytest

from common.config import REWARDS, TRAIN_SEEDS
from common.train_config import expand_sensitivity_grid, expand_supplementary_runs
from scripts import run_queue as rq


def _make(run: rq.QueuedRun, root, files: dict[str, float]) -> None:
    """Create the run directory with ``files`` (name -> age in seconds)."""
    d = run.directory(root)
    d.mkdir(parents=True, exist_ok=True)
    now = 1_000_000.0
    for name, age in files.items():
        (d / name).write_text("x")
        os.utime(d / name, (now - age, now - age))


NOW = 1_000_000.0
OLD = 10 * rq.ACTIVE_WINDOW_S


def test_main_plan_order():
    names = [(r.reward, r.seed) for r in rq.plan_main()]
    assert len(names) == len(set(names)) == len(REWARDS) * len(TRAIN_SEEDS) == 20
    assert names[:3] == [("balanced", 0), ("balanced", 1), ("balanced", 2)]  # the sensitivity base point first
    assert names[3:6] == [("default", 0), ("efficiency", 0), ("safety", 0)]  # then by seed, rewards in the agreed order
    assert [s for _, s in names[3:]] == sorted(s for _, s in names[3:])
    assert all(r.variant == "main" and r.cli_args == ("--reward", r.reward, "--seed", str(r.seed)) for r in rq.plan_main())


def test_sensitivity_and_supplementary_plans_come_from_the_code():
    sens = rq.plan_sensitivity()
    assert [(r.variant, r.seed) for r in sens] == [(g.variant, g.seed) for g in expand_sensitivity_grid() if g.algo == "ppo"]
    assert len(sens) == 12 and all(r.reward == "balanced" for r in sens)
    supp = rq.plan_supplementary()
    assert [(r.variant, r.reward, r.seed) for r in supp] == [
        (g.variant, g.reward, g.seed) for g in expand_supplementary_runs() if g.algo == "ppo"
    ]
    assert len(supp) == 20 and all(r.variant.startswith("supp-") for r in supp)


def test_plans_are_concatenated_in_the_given_order():
    plan = rq.build_plan(["sensitivity", "main", "sensitivity"])
    assert [r.plan for r in plan] == ["sensitivity"] * 12 + ["main"] * 20  # a repeated name is used once
    assert len({r.name for r in rq.build_plan(list(rq.PLAN_NAMES))}) == 20 + 12 + 20  # run names (log files) are unique


def test_supplementary_dry_run_skips_the_finished_runs_and_starts_the_new_ones(tmp_path, capsys):
    finished = {"supp-ppo-kl", "supp-a2c"}  # the 6 runs done before the entries added after the main grid
    for run in rq.plan_supplementary():
        if run.variant in finished:
            _make(run, tmp_path, {"final.pt": OLD, "resume.pt": OLD})
    assert rq.main(["--plan", "supplementary", "--dry-run", "--out-dir", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    rows = [line.split() for line in lines[:-1]]
    assert [r[1] for r in rows] == [rq.SKIP] * 6 + [rq.FRESH] * 14
    assert [r[3].split("_supp-")[1].rsplit("_seed", 1)[0] for r in rows[6:]] == ["speed"] * 5 + ["ent01"] * 6 + ["a2c-std"] * 3
    assert lines[-1] == "total 20: fresh 14, resume 0, skip 6, blocked 0"


def test_classify_skip_resume_fresh_blocked(tmp_path):
    run = rq.plan_main()[0]
    assert rq.classify(run, tmp_path, NOW) == rq.FRESH  # directory absent
    run.directory(tmp_path).mkdir(parents=True)
    assert rq.classify(run, tmp_path, NOW) == rq.FRESH  # directory empty
    _make(run, tmp_path, {"resume.pt": OLD, "train_log.csv": OLD})
    assert rq.classify(run, tmp_path, NOW) == rq.RESUME
    _make(run, tmp_path, {"final.pt": OLD})
    assert rq.classify(run, tmp_path, NOW) == rq.SKIP  # final.pt wins over resume.pt

    other = rq.plan_main()[1]
    _make(other, tmp_path, {"train_log.csv": OLD})
    assert rq.classify(other, tmp_path, NOW) == rq.BLOCKED  # logs without a checkpoint: never overwritten

    busy = rq.plan_main()[2]
    _make(busy, tmp_path, {"resume.pt": OLD, "train_log.csv": 60})
    assert rq.classify(busy, tmp_path, NOW) == rq.BLOCKED  # written a minute ago: a process may still run it
    assert (run.directory(tmp_path) / "final.pt").exists()  # classification deletes nothing


def test_child_command(tmp_path):
    run = rq.plan_sensitivity()[0]
    fresh, resumed = rq.child_command(run, rq.FRESH), rq.child_command(run, rq.RESUME)
    assert fresh[:3] == [sys.executable, "-m", "ppo.train"]
    assert fresh[3:3 + len(run.cli_args)] == list(run.cli_args)
    assert fresh[-3:] == ["--workers", "1", "--force"]
    assert resumed == fresh + ["--resume"]
    assert "--overwrite" not in fresh + resumed


def test_ddqn_plans_commands_and_directories(tmp_path):
    main, sens = rq.plan_main("ddqn"), rq.plan_sensitivity("ddqn")
    # same order as PPO (balanced seeds 0-2 first), only the algorithm differs
    assert [(r.reward, r.seed) for r in main] == [(r.reward, r.seed) for r in rq.plan_main()]
    assert len(main) == 20 and all(r.algo == "ddqn" for r in main)
    assert [(r.variant, r.seed) for r in sens] == [(g.variant, g.seed) for g in expand_sensitivity_grid() if g.algo == "ddqn"]
    assert len(sens) == 12 and {r.variant for r in sens} == {
        "lr=0.000166667", "lr=0.0015", "eps_decay_fraction=0.1", "eps_decay_fraction=0.5"}
    assert rq.plan_supplementary("ddqn") == []  # the registry holds PPO entries only
    plan = rq.build_plan(["main", "sensitivity", "supplementary"], "ddqn")
    assert len(plan) == 32 and len({r.name for r in plan}) == 32 and all(r.name.startswith("ddqn_") for r in plan)
    assert main[0].directory(tmp_path) == tmp_path / "runs" / "ddqn" / "balanced" / "main" / "seed0"
    cmd = rq.child_command(main[0], rq.FRESH)
    assert cmd[:3] == [sys.executable, "-m", "ddqn.train"] and cmd[-3:] == ["--workers", "1", "--force"]
    assert rq.plan_main()[0].algo == "ppo" and rq.child_command(rq.plan_main()[0], rq.FRESH)[2] == "ppo.train"  # default
    with pytest.raises(ValueError, match="unknown algorithm"):
        rq.build_plan(["main"], "dqn")


def test_ddqn_dry_run_lists_the_ddqn_runs(tmp_path, capsys):
    assert rq.main(["--algo", "ddqn", "--plan", "main", "sensitivity", "--dry-run", "--out-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "ddqn_balanced_main_seed0" in out and "ppo_" not in out and "total 32: fresh 32" in out


def test_deadline_is_the_next_occurrence_of_the_local_time():
    start = dt.datetime(2026, 11, 29, 23, 0)
    assert rq.parse_deadline("03:30", start) == dt.datetime(2026, 11, 30, 3, 30)
    assert rq.parse_deadline("23:30", start) == dt.datetime(2026, 11, 29, 23, 30)
    assert rq.parse_deadline("23:00", start) == dt.datetime(2026, 11, 30, 23, 0)  # strictly after the start
    assert rq.parse_deadline(None, start) is None


def test_queue_respects_slots_stagger_skip_and_deadline(tmp_path, monkeypatch):
    runs = rq.plan_main()[:4]
    _make(runs[0], tmp_path, {"final.pt": OLD})  # finished: skipped
    _make(runs[1], tmp_path, {"resume.pt": OLD})  # resumed
    started: list[tuple[str, str]] = []

    class FakeProc:
        pid = 1

        def poll(self):
            return 0  # every run exits at once

    monkeypatch.setattr(rq.Queue, "start", lambda self, run, action: (started.append((run.name, action)),
                                                                      self.running.__setitem__(run.name, (run, FakeProc(), 0.0))))
    q = rq.Queue(runs, tmp_path, max_parallel=1, stagger_s=0, deadline=None, log_path=tmp_path / "queue.log")
    q.count_busy = lambda: 0  # no look at the real process list
    q.run(poll_s=0)
    assert started == [(runs[1].name, rq.RESUME), (runs[2].name, rq.FRESH), (runs[3].name, rq.FRESH)]
    assert set(q.exit_codes) == {r.name for r in runs[1:]} and not q.running

    started.clear()
    q = rq.Queue(runs[2:], tmp_path, 8, 0, dt.datetime.now() - dt.timedelta(seconds=1), tmp_path / "queue2.log")
    q.count_busy = lambda: 0
    q.run(poll_s=0)
    assert started == []  # past --no-start-after: nothing new starts
    assert "past --no-start-after" in (tmp_path / "queue2.log").read_text()


def test_lock_refuses_a_second_live_queue(tmp_path):
    lock = tmp_path / "_launch" / "queue.lock"
    rq.acquire_lock(lock)
    assert lock.read_text() == str(os.getpid())
    with pytest.raises(SystemExit):
        rq.acquire_lock(lock)  # this process is alive
    lock.write_text("not a pid")
    rq.acquire_lock(lock)  # a stale / garbled lock is taken over


def test_leaf_process_count_counts_each_run_once():
    rows = [
        (10, 1, "python -m scripts.run_queue --plan main"),  # the queue itself is not a run
        (20, 10, "C:/venv/python.exe -m ppo.train --reward balanced"),  # venv launcher ...
        (21, 20, "C:/base/python.exe -m ppo.train --reward balanced"),  # ... and its real interpreter: one run
        (30, 1, "python -m ppo.train --reward safety --seed 1"),  # a run whose launcher is gone
        (40, 1, "python -m pytest"),
    ]
    assert rq.count_leaf_train_processes(rows) == 2
    assert rq.count_leaf_train_processes([]) == 0


def test_slots_count_runs_of_an_earlier_queue(tmp_path, monkeypatch):
    runs = rq.plan_main()[:2]
    started: list[str] = []
    monkeypatch.setattr(rq.Queue, "start", lambda self, run, action: started.append(run.name))
    # 6 foreign runs occupy all 6 slots: nothing starts, and the deadline ends the wait
    q = rq.Queue(runs, tmp_path, 6, 0, dt.datetime.now() + dt.timedelta(seconds=0.3), tmp_path / "q.log")
    q.count_busy = lambda: 6
    q.run(poll_s=0.05)
    assert started == []
    q = rq.Queue(runs, tmp_path, 6, 0, None, tmp_path / "q2.log")
    q.count_busy = lambda: 5  # one slot free: the first run starts; the fake start adds no process, so the second follows
    q.run(poll_s=0.05)
    assert started == [r.name for r in runs]
