"""Test-time evaluation of trained models (algorithm-independent; docs/evaluation_protocol.md sections 3, 4, 6, 9).

Loads ``results/runs/<algo>/<reward>/<variant>/seed<s>/final.pt`` with the agents' ``load_agent`` registry
(``scripts/record_video.py``) and runs the protocol episodes through ``common.evaluate.run_chunk``: the same code path as
``validate()`` during training, so the per-episode metrics are exactly those of ``val_log.csv``. Outputs:

    results/eval/<algo>/<reward>/<variant>/seed<s>/<condition>.csv     per-episode test results (protocol section 9)
    results/eval/<algo>/<reward>/<variant>/seed<s>/eval_meta.json      per condition: commit, dirty flag, episodes, seeds, ...
    results/eval/<algo>/<reward>/<variant>/seed<s>/_tasks/             one file per finished seed chunk (deleted once the
                                                                       condition's CSV is written)

What is evaluated (protocol, plus the rule for what it leaves open):

- every condition of ``TEST_CONDITIONS`` for the ``main`` runs (sections 3-4);
- sensitivity and supplementary runs: the protocol does not list their conditions, so they get ``main`` only
  (``conditions_for``);
- tuning runs (``tune-*``) are NEVER evaluated on ``TEST_SEEDS`` (sections 2, 10): they are refused, not filtered.

The env is built with the run's training reward (as in ``validate``), so ``episode_return`` is the return under that
reward; ``return_<preset>`` is added for every standard preset, and ``return_<reward>`` too for a supplementary reward
(e.g. ``return_speed``). Episodes: one per seed, ``env.reset(seed=seed)``, ``act(obs, deterministic=True)``.

A (model, condition) pair whose CSV holds exactly the expected seeds and whose ``eval_meta.json`` entry exists is
skipped, so running again is safe; finished seed chunks of an interrupted pair are kept and not re-run.

Usage (from the repository root):
    python -m scripts.evaluate_runs --dry-run --workers 5                    # plan, quiet benchmark, estimate
    python -m scripts.evaluate_runs --workers 5 --force                       # everything, main grid first
    python -m scripts.evaluate_runs --algo ppo --variant main --seed 0 --conditions main
"""

from __future__ import annotations

import os

# Thread limits must be set before numpy/torch are imported (CLAUDE.md rule 7).
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import fnmatch
import functools
import json
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import pandas as pd

from common.config import BASE_CONFIG, REWARDS, TEST_CONDITIONS, TEST_SEEDS
from common.evaluate import make_chunks, records_to_frame, run_chunk
from common.metrics import add_return_columns, recompute_return
from common.parallel import run_tasks
from common.paths import ALGORITHMS, RESULTS_DIR, eval_dir, is_tuning_variant, variant_role

ROLE_ORDER = ("main", "sensitivity", "supplementary")  # evaluation order: the most important tables complete first
ASSUMED_SPEEDUP_CAP = 4.0  # parallel scaling plateaus at about 3.5-5x here (docs/performance_analysis.md C5)
META_NAME = "eval_meta.json"
TASK_DIR = "_tasks"


@dataclass(frozen=True)
class Run:
    algo: str
    reward: str
    variant: str
    seed: int
    run_dir: Path

    @property
    def role(self) -> str:
        return variant_role(self.variant)

    @property
    def checkpoint(self) -> Path:
        return self.run_dir / "final.pt"

    @property
    def label(self) -> str:
        return f"{self.algo}/{self.reward}/{self.variant}/seed{self.seed}"


@dataclass(frozen=True)
class Job:
    """One (model, condition): ``len(seeds)`` episodes written to one CSV."""

    run: Run
    condition: str

    def out_dir(self, out_root: Path) -> Path:
        return eval_dir(self.run.algo, self.run.reward, self.run.seed, out_root, self.run.variant)

    def csv(self, out_root: Path) -> Path:
        return self.out_dir(out_root) / f"{self.condition}.csv"


def condition_duration(condition: str) -> int:
    """Episode length limit in steps (``duration`` seconds at ``policy_frequency = 1``)."""
    return int(TEST_CONDITIONS[condition]["overrides"].get("duration", BASE_CONFIG["duration"]))


def conditions_for(run: Run) -> list[str]:
    """Protocol conditions of a run: all for ``main``; ``main`` only for sensitivity / supplementary (not specified by
    the protocol); tuning runs are never evaluated on TEST_SEEDS."""
    if run.role == "tuning":
        raise ValueError(f"{run.label}: tuning runs are never evaluated on TEST_SEEDS")
    return list(TEST_CONDITIONS) if run.role == "main" else ["main"]


def _matches(value: Any, patterns: Optional[Sequence[str]]) -> bool:
    return not patterns or any(fnmatch.fnmatchcase(str(value), p) for p in patterns)


def discover_runs(
    runs_root: Path,
    algos: Optional[Sequence[str]] = None,
    rewards: Optional[Sequence[str]] = None,
    variants: Optional[Sequence[str]] = None,
    seeds: Optional[Sequence[int]] = None,
    roles: Optional[Sequence[str]] = None,
) -> list[Run]:
    """Every ``<runs_root>/<algo>/<reward>/<variant>/seed<s>/final.pt`` matching the filters (glob patterns for algo,
    reward and variant). Tuning runs are always left out. Sorted by role (main, sensitivity, supplementary), then
    algo, reward, variant, seed."""
    out = []
    for algo in ALGORITHMS:
        if not _matches(algo, algos):
            continue
        for ckpt in sorted((Path(runs_root) / algo).glob("*/*/seed*/final.pt")):
            seed_dir = ckpt.parent
            variant, reward = seed_dir.parent.name, seed_dir.parent.parent.name
            seed = int(seed_dir.name.removeprefix("seed"))
            if is_tuning_variant(variant):
                continue
            run = Run(algo, reward, variant, seed, seed_dir)
            if not (_matches(reward, rewards) and _matches(variant, variants)):
                continue
            if seeds is not None and seed not in seeds:
                continue
            if roles and run.role not in roles:
                continue
            out.append(run)
    return sorted(out, key=lambda r: (ROLE_ORDER.index(r.role), r.algo, r.reward, r.variant, r.seed))


def plan_jobs(runs: Sequence[Run], conditions: Optional[Sequence[str]] = None) -> list[Job]:
    """Jobs in evaluation order: by run order (role first), each run's conditions in ``TEST_CONDITIONS`` order."""
    return [Job(run, c) for run in runs for c in conditions_for(run) if not conditions or c in conditions]


def read_meta(out_dir: Path) -> dict[str, Any]:
    path = out_dir / META_NAME
    return json.loads(path.read_text()) if path.exists() else {}


def is_complete(job: Job, out_root: Path, seeds: Sequence[int]) -> bool:
    """The CSV holds exactly ``seeds`` (one row each) and ``eval_meta.json`` has the condition's entry."""
    path = job.csv(out_root)
    if not path.exists() or job.condition not in read_meta(job.out_dir(out_root)).get("conditions", {}):
        return False
    try:
        got = pd.read_csv(path, usecols=["seed"])["seed"].tolist()
    except (ValueError, pd.errors.EmptyDataError):
        return False
    return sorted(got) == sorted(int(s) for s in seeds)


def finalize_frame(records: list[dict[str, Any]], condition: str, reward: str) -> pd.DataFrame:
    """Per-episode frame of one (model, condition): ``records_to_frame`` + ``return_<preset>`` for every standard preset,
    plus ``return_<reward>`` for a supplementary training reward."""
    df = add_return_columns(records_to_frame(records, condition, reward))
    if reward not in REWARDS:
        df[f"return_{reward}"] = recompute_return(df, reward)
    return df


def agent_factory(run: Run) -> Callable[[], Any]:
    """Picklable factory: the worker loads ``final.pt`` itself with the agents' registry."""
    from scripts.record_video import load_agent

    return functools.partial(load_agent, run.algo, str(run.checkpoint))


def _chunk_stem(idx: int) -> str:
    return f"chunk{idx:03d}"


def _write_atomic(path: Path, write: Callable[[Path], None]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def write_chunk(task_dir: Path, idx: int, res: dict[str, Any]) -> None:
    """Persist one finished seed chunk (records, steps, wall time) so a crash loses at most one task."""
    task_dir.mkdir(parents=True, exist_ok=True)
    payload = {"records": res["records"], "steps": res["steps"], "wall_s": res["wall_s"]}
    _write_atomic(task_dir / f"{_chunk_stem(idx)}.json", lambda p: p.write_text(json.dumps(payload, default=_jsonable)))


def _jsonable(value: Any) -> Any:
    if hasattr(value, "item"):  # numpy scalars
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value)}")


def write_job(
    job: Job, out_root: Path, seeds: Sequence[int], n_chunks: int, extra_meta: dict[str, Any]
) -> pd.DataFrame:
    """Assemble the chunk files of a finished job into ``<condition>.csv`` and record it in ``eval_meta.json``."""
    out_dir = job.out_dir(out_root)
    task_dir = out_dir / TASK_DIR / job.condition
    records, steps, wall = [], 0, 0.0
    for idx in range(n_chunks):
        data = json.loads((task_dir / f"{_chunk_stem(idx)}.json").read_text())
        records += data["records"]
        steps, wall = steps + data["steps"], wall + data["wall_s"]
    df = finalize_frame(records, job.condition, job.run.reward)
    if sorted(df["seed"].tolist()) != sorted(int(s) for s in seeds):
        raise RuntimeError(f"{job.run.label} {job.condition}: episode seeds do not match the plan")
    _write_atomic(job.csv(out_root), lambda p: df.to_csv(p, index=False))
    meta = read_meta(out_dir)
    meta.setdefault("model", {
        "algorithm": job.run.algo, "train_reward": job.run.reward, "variant": job.run.variant,
        "role": job.run.role, "train_seed": job.run.seed,
    })
    meta.setdefault("conditions", {})[job.condition] = {
        **extra_meta,
        "condition": job.condition,
        "env_reward": job.run.reward,
        "n_episodes": int(len(df)),
        "seeds": [int(s) for s in seeds],
        "deterministic": True,
        "checkpoint": str(job.run.checkpoint),
        "run_dir": str(job.run.run_dir),
        "env_steps": int(steps),
        "task_wall_s_sum": float(wall),
        "steps_per_s_per_process": float(steps / wall) if wall else None,
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write_atomic(out_dir / META_NAME, lambda p: p.write_text(json.dumps(meta, indent=2)))
    shutil.rmtree(task_dir, ignore_errors=True)
    try:
        (out_dir / TASK_DIR).rmdir()  # only if empty
    except OSError:
        pass
    return df


def run_jobs(
    jobs: Sequence[Job],
    out_root: Path,
    seeds: Sequence[int],
    workers: int = 1,
    chunk_size: int = 25,
    extra_meta: Optional[dict[str, Any]] = None,
    chunk_fn: Callable[[Any], dict[str, Any]] = run_chunk,
    factory: Callable[[Run], Any] = agent_factory,
    progress: bool = False,
) -> list[Job]:
    """Evaluate ``jobs`` (skipping complete ones and finished chunks), one task per (job, seed chunk) in job order;
    each job's CSV is written as soon as its last chunk finishes. Returns the jobs that were (re)written."""
    seeds = [int(s) for s in seeds]
    chunks = make_chunks(seeds, chunk_size)
    extra_meta = dict(extra_meta or {})
    todo = [j for j in jobs if not is_complete(j, out_root, seeds)]
    tasks, keys, remaining = [], [], {}
    for job in todo:
        task_dir = job.out_dir(out_root) / TASK_DIR / job.condition
        missing = [i for i in range(len(chunks)) if not (task_dir / f"{_chunk_stem(i)}.json").exists()]
        remaining[job] = len(missing)
        for i in missing:
            tasks.append((factory(job.run), job.condition, job.run.reward, chunks[i]))
            keys.append((job, i))
    for job in todo:  # every chunk already on disk (crash after the last chunk, before the CSV)
        if remaining[job] == 0:
            write_job(job, out_root, seeds, len(chunks), extra_meta)

    def on_result(k: int, res: dict[str, Any]) -> None:
        job, idx = keys[k]
        write_chunk(job.out_dir(out_root) / TASK_DIR / job.condition, idx, res)
        remaining[job] -= 1
        if remaining[job] == 0:
            write_job(job, out_root, seeds, len(chunks), extra_meta)

    run_tasks(chunk_fn, tasks, workers=workers, desc="eval", progress=progress, on_result=on_result)
    return list(todo)


def planned_steps(jobs: Sequence[Job], n_episodes: int) -> dict[str, int]:
    """Upper bound of env steps per condition (every episode runs to the time limit)."""
    out: dict[str, int] = {}
    for job in jobs:
        out[job.condition] = out.get(job.condition, 0) + n_episodes * condition_duration(job.condition)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", nargs="+", default=None, help="algorithms (glob patterns), default all")
    p.add_argument("--reward", nargs="+", default=None, help="training rewards (glob patterns), default all")
    p.add_argument("--variant", nargs="+", default=None, help="variants (glob patterns), default all but tune-*")
    p.add_argument("--seed", type=int, nargs="+", default=None, help="training seeds, default all")
    p.add_argument("--role", nargs="+", choices=ROLE_ORDER, default=None, help="roles, default all three")
    p.add_argument("--conditions", nargs="+", choices=list(TEST_CONDITIONS), default=None,
                   help="restrict to these conditions (each run still gets only its protocol conditions)")
    p.add_argument("--workers", type=int, default=5, help="processes (scaling plateaus near 8 here)")
    p.add_argument("--chunk-size", type=int, default=25, help="episodes per task")
    p.add_argument("--runs-root", type=Path, default=RESULTS_DIR, help="root holding runs/ (read only)")
    p.add_argument("--out-root", type=Path, default=RESULTS_DIR, help="root receiving eval/")
    p.add_argument("--benchmark-steps", type=int, default=200)
    p.add_argument("--max-minutes", type=float, default=45.0, help="refuse to start above this estimate")
    p.add_argument("--force", action="store_true", help="start even if the estimate exceeds --max-minutes")
    p.add_argument("--dry-run", action="store_true", help="list jobs, benchmark and estimate; evaluate nothing")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.variant and any(is_tuning_variant(v) for v in args.variant):
        sys.exit("tuning runs (tune-*) are never evaluated on TEST_SEEDS")
    from common.run_meta import git_info, hostname, cpu_model

    seeds = list(TEST_SEEDS)
    runs = discover_runs(args.runs_root / "runs", args.algo, args.reward, args.variant, args.seed, args.role)
    jobs = plan_jobs(runs, args.conditions)
    todo = [j for j in jobs if not is_complete(j, args.out_root, seeds)]
    print(f"{len(runs)} models, {len(jobs)} (model, condition) jobs, {len(todo)} to evaluate, "
          f"{len(seeds)} episodes each ({len(todo) * len(seeds)} episodes)")
    by_role: dict[tuple[str, str], int] = {}
    for j in todo:
        by_role[(j.run.role, j.condition)] = by_role.get((j.run.role, j.condition), 0) + 1
    for (role, cond), n in sorted(by_role.items(), key=lambda kv: (ROLE_ORDER.index(kv[0][0]), list(TEST_CONDITIONS).index(kv[0][1]))):
        print(f"  {role:<14} {cond:<8} {n:>3} models")
    if args.dry_run:
        for j in todo:
            print(f"  {j.run.label:<45} {j.condition}")
    if not todo:
        return

    # Quiet benchmark (before any worker starts), then the estimate (CLAUDE.md rule 1).
    from scripts.eval_baselines import benchmark

    planned = planned_steps(todo, len(seeds))
    speed = {c: benchmark(c, args.benchmark_steps) for c in planned}
    serial_s = sum(planned[c] / speed[c] for c in planned)
    speedup = min(float(args.workers), ASSUMED_SPEEDUP_CAP)
    print("condition   steps/s  planned steps (upper bound)")
    for c in planned:
        print(f"{c:<10} {speed[c]:>8.1f}  {planned[c]:>9d}")
    print(f"total planned steps {sum(planned.values())}, serial estimate {serial_s / 60:.1f} min, estimate with "
          f"{args.workers} workers (speedup capped at {speedup:.1f}x) {serial_s / speedup / 60:.1f} min", flush=True)
    if args.dry_run:
        return
    if serial_s / speedup / 60 > args.max_minutes and not args.force:
        sys.exit(f"Estimate exceeds {args.max_minutes} min; reduce the plan or pass --force.")

    git = git_info()
    if git["dirty"]:
        print("WARNING: the working tree is dirty; eval_meta.json records dirty = true", flush=True)
    extra_meta = {
        "commit": git["commit"], "dirty": git["dirty"], "workers": args.workers, "chunk_size": args.chunk_size,
        "hostname": hostname(), "cpu_model": cpu_model(),
        "quiet_benchmark_steps_per_s": {c: round(v, 2) for c, v in speed.items()},  # random policy, this process
    }
    t0 = time.perf_counter()
    done = run_jobs(todo, args.out_root, seeds, workers=args.workers, chunk_size=args.chunk_size,
                    extra_meta=extra_meta, progress=True)
    print(f"wrote {len(done)} (model, condition) CSVs in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
