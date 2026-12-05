"""Night queue for training runs of one algorithm: sequential starts, bounded parallelism, resumable.

    python -m scripts.run_queue --plan main --max-parallel 8 --stagger-seconds 120 --no-start-after 03:30
    python -m scripts.run_queue --plan main sensitivity supplementary --dry-run
    python -m scripts.run_queue --algo ddqn --plan main sensitivity --dry-run

``--algo`` (``ppo`` by default, or ``ddqn``) selects the algorithm; each machine trains one algorithm (CLAUDE.md, "Two
machines, split BY ALGORITHM"). Plans are built from the code (never typed by hand) and concatenated in the order given:

    main           4 rewards x seeds 0-4; balanced seeds 0, 1, 2 first (they are also the sensitivity base point)
    sensitivity    the algorithm's runs of ``common.train_config.expand_sensitivity_grid()``
    supplementary  the algorithm's runs of ``common.train_config.expand_supplementary_runs()`` (none for DDQN so far)

The run directory decides what happens to each run (nothing is ever deleted, ``--overwrite`` is never used):

    final.pt present                      skip   (finished)
    resume.pt present, no final.pt        resume (``--resume``)
    absent or empty                       fresh
    anything else / written very recently blocked: logged and skipped, needs a human (the harness would refuse it, and a
                                          recent write means a process may still be running)

Each run is a child process ``python -m <algo>.train <run args> --workers 1 --force`` (one simulator process per run, so
``--max-parallel`` is the number of busy simulator processes; CLAUDE.md allows at most 8). Output goes to
``results/_launch/<plan>/<run>.{out,err}.log``; every start / finish / exit code to ``results/_launch/queue_<date>.log``.
A run that exits non-zero is logged and not retried in the same session.

Slots count every ``ppo.train`` / ``ddqn.train`` process on the machine, also runs of an earlier queue that was stopped
while its children kept going (their directories are written recently, so they are not started twice).

``--no-start-after HH:MM`` is the next local time HH:MM after the queue starts; no new run starts after it, running ones
continue and the queue waits for them (so ``queue.lock`` is held until the last child has exited, which keeps a second
queue from starting the same runs). ``--detach`` re-launches the queue as a background process that survives the end of
the terminal / agent session.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

from common.config import REWARDS, TRAIN_SEEDS
from common.paths import RESULTS_DIR, run_dir
from common.train_config import expand_sensitivity_grid, expand_supplementary_runs

ALGOS = ("ppo", "ddqn")
DEFAULT_ALGO = "ppo"
PLAN_NAMES = ("main", "sensitivity", "supplementary")
MAIN_REWARD_ORDER = ("balanced", "default", "efficiency", "safety")
SENSITIVITY_SEEDS_FIRST = 3  # balanced seeds 0, 1, 2 first: the base point of every sensitivity setting
ACTIVE_WINDOW_S = 30 * 60  # a file written within this window means a process may still be running this run

SKIP, RESUME, FRESH, BLOCKED = "skip", "resume", "fresh", "blocked"


@dataclass(frozen=True)
class QueuedRun:
    plan: str
    reward: str
    variant: str
    seed: int
    cli_args: tuple[str, ...]  # arguments of ``python -m <algo>.train`` identifying the run (no --workers / --force / --resume)
    algo: str = DEFAULT_ALGO

    @property
    def name(self) -> str:
        """File-name-safe run id for the log files."""
        return f"{self.algo}_{self.reward}_{self.variant}_seed{self.seed}"

    def directory(self, root: Path) -> Path:
        return run_dir(self.algo, self.reward, self.seed, root, self.variant)


# ----------------------------------------------------------------------------------------------------------------------
# Planning


def plan_main(algo: str = DEFAULT_ALGO) -> list[QueuedRun]:
    """Main grid: balanced seeds 0-2 first, then the remaining runs by seed (rewards in MAIN_REWARD_ORDER)."""
    assert set(MAIN_REWARD_ORDER) == set(REWARDS), "MAIN_REWARD_ORDER must list every training reward preset"
    pairs = [(r, s) for r in MAIN_REWARD_ORDER for s in TRAIN_SEEDS]
    first = SENSITIVITY_SEEDS_FIRST

    def key(pair: tuple[str, int]) -> tuple:
        reward, seed = pair
        base_point = reward == "balanced" and seed < first
        return (0, seed, 0) if base_point else (1, seed, MAIN_REWARD_ORDER.index(reward))

    return [
        QueuedRun("main", r, "main", s, ("--reward", r, "--seed", str(s)), algo) for r, s in sorted(pairs, key=key)
    ]


def plan_sensitivity(algo: str = DEFAULT_ALGO) -> list[QueuedRun]:
    runs = []
    for r in expand_sensitivity_grid():
        if r.algo != algo:
            continue
        args = tuple(r.cli_args())
        reward = args[args.index("--reward") + 1]
        runs.append(QueuedRun("sensitivity", reward, r.variant, r.seed, args, algo))
    return runs


def plan_supplementary(algo: str = DEFAULT_ALGO) -> list[QueuedRun]:
    return [
        QueuedRun("supplementary", r.reward, r.variant, r.seed, tuple(r.cli_args()), algo)
        for r in expand_supplementary_runs()
        if r.algo == algo
    ]


PLANS: dict[str, Callable[[str], list[QueuedRun]]] = {
    "main": plan_main, "sensitivity": plan_sensitivity, "supplementary": plan_supplementary,
}


def build_plan(names: Sequence[str], algo: str = DEFAULT_ALGO) -> list[QueuedRun]:
    """Concatenate the named plans of ``algo`` in the order given (a name given twice is used once, at its first place)."""
    if algo not in ALGOS:
        raise ValueError(f"unknown algorithm {algo!r}; choose from {ALGOS}")
    runs: list[QueuedRun] = []
    for name in dict.fromkeys(names):
        runs += PLANS[name](algo)
    return runs


# ----------------------------------------------------------------------------------------------------------------------
# What to do with a run: decided by its directory only


def newest_mtime(directory: Path) -> float:
    files = [p for p in directory.rglob("*") if p.is_file()]
    return max((p.stat().st_mtime for p in files), default=0.0)


def classify(run: QueuedRun, root: Path, now: Optional[float] = None) -> str:
    d = run.directory(root)
    if not d.exists() or not any(d.iterdir()):
        return FRESH
    if (d / "final.pt").exists():
        return SKIP
    now = time.time() if now is None else now
    if now - newest_mtime(d) < ACTIVE_WINDOW_S:
        return BLOCKED  # written recently: probably still running (orphan of an earlier queue)
    if (d / "resume.pt").exists():
        return RESUME
    return BLOCKED  # logs but no checkpoint: ``<algo>.train`` refuses it without --overwrite; needs a human


def child_command(run: QueuedRun, action: str) -> list[str]:
    cmd = [sys.executable, "-m", f"{run.algo}.train", *run.cli_args, "--workers", "1", "--force"]
    if action == RESUME:
        cmd.append("--resume")
    return cmd


# ----------------------------------------------------------------------------------------------------------------------
# Time and process helpers


def parse_deadline(text: Optional[str], start: dt.datetime) -> Optional[dt.datetime]:
    """The next local time ``HH:MM`` strictly after ``start`` (None if ``text`` is None)."""
    if text is None:
        return None
    hour, minute = (int(x) for x in text.split(":"))
    deadline = start.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return deadline if deadline > start else deadline + dt.timedelta(days=1)


def pid_alive(pid: int) -> bool:
    if os.name == "nt":  # os.kill(pid, 0) would send CTRL_C_EVENT on Windows, so ask the process handle instead
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def count_leaf_train_processes(rows: Sequence[tuple[int, int, str]]) -> int:
    """Busy simulator processes among ``rows`` = (pid, parent pid, command line): the ``ppo.train`` / ``ddqn.train`` leaves.

    On Windows a venv python is a launcher that starts the real interpreter with the same command line, so one run shows as
    two matching processes (parent and child); only the one without a matching child counts.
    """
    matching = {pid: ppid for pid, ppid, cmd in rows if "ppo.train" in cmd or "ddqn.train" in cmd}
    parents = set(matching.values())
    return sum(1 for pid in matching if pid not in parents)


def busy_train_processes() -> int:
    """Number of training runs currently stepping an env on this machine (0 if the process list cannot be read)."""
    try:
        if os.name == "nt":
            ps = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                  "ForEach-Object { \"$($_.ProcessId)|$($_.ParentProcessId)|$($_.CommandLine)\" }")
            text = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                                  timeout=60).stdout
        else:
            text = subprocess.run(["ps", "-eo", "pid=,ppid=,args="], capture_output=True, text=True, timeout=60).stdout
            text = "\n".join("|".join(line.split(None, 2)) for line in text.splitlines())
        rows = []
        for line in text.splitlines():
            parts = line.strip().split("|", 2)
            if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
                rows.append((int(parts[0]), int(parts[1]), parts[2]))
        return count_leaf_train_processes(rows)
    except (OSError, subprocess.SubprocessError):
        return 0


def acquire_lock(lock: Path) -> None:
    """One queue at a time: the lock names the queue's PID and is held until its last child has exited."""
    lock.parent.mkdir(parents=True, exist_ok=True)
    if lock.exists():
        try:
            other = int(lock.read_text().strip())
        except ValueError:
            other = -1
        if other > 0 and pid_alive(other):
            raise SystemExit(f"another queue is running (PID {other}, {lock}); not starting a second one")
    lock.write_text(str(os.getpid()))


# ----------------------------------------------------------------------------------------------------------------------
# The queue


class Queue:
    def __init__(self, runs: Sequence[QueuedRun], root: Path, max_parallel: int, stagger_s: float,
                 deadline: Optional[dt.datetime], log_path: Path):
        self.runs, self.root, self.max_parallel, self.stagger_s = list(runs), root, max_parallel, stagger_s
        self.deadline, self.log_path = deadline, log_path
        self.running: dict[str, tuple[QueuedRun, subprocess.Popen, float]] = {}
        self.exit_codes: dict[str, int] = {}
        self.count_busy: Callable[[], int] = busy_train_processes  # training runs on this machine, also not ours
        self._busy_checked, self._busy = -1e18, 0

    def log(self, message: str) -> None:
        line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}  {message}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def reap(self) -> None:
        for name, (run, proc, started) in list(self.running.items()):
            code = proc.poll()
            if code is None:
                continue
            del self.running[name]
            self.exit_codes[name] = code
            minutes = (time.time() - started) / 60
            self.log(f"{'finish' if code == 0 else 'FAILED'} {name} exit={code} after {minutes:.1f} min")

    def start(self, run: QueuedRun, action: str) -> None:
        log_dir = self.root / "_launch" / run.plan
        log_dir.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0  # Ctrl+C on the queue spares the runs
        with open(log_dir / f"{run.name}.out.log", "ab") as out, open(log_dir / f"{run.name}.err.log", "ab") as err:
            proc = subprocess.Popen(child_command(run, action), stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                                    env=env, cwd=Path(__file__).resolve().parents[1], creationflags=flags)
        self.running[run.name] = (run, proc, time.time())
        self._busy_checked = -1e18  # re-count: the new process may not be in the last count yet
        self._busy = max(self._busy, len(self.running))
        self.log(f"start  {run.name} [{action}] pid={proc.pid} ({len(self.running)}/{self.max_parallel} running)")

    def busy(self) -> int:
        """Busy simulator processes: ours, or more if runs of an earlier queue still go (checked at most every 30 s)."""
        if time.time() - self._busy_checked >= 30:
            self._busy, self._busy_checked = self.count_busy(), time.time()
        return max(len(self.running), self._busy)

    def past_deadline(self) -> bool:
        return self.deadline is not None and dt.datetime.now() >= self.deadline

    def run(self, poll_s: float = 10.0) -> None:
        self.log(f"queue pid={os.getpid()} runs={len(self.runs)} max_parallel={self.max_parallel} "
                 f"stagger={self.stagger_s:g}s no_start_after={self.deadline}")
        last_start = -1e18
        for run in self.runs:
            action = classify(run, self.root)  # decided when its turn comes, not at queue start
            if action == SKIP:
                self.log(f"skip   {run.name} (final.pt present)")
                continue
            if action == BLOCKED:
                self.log(f"BLOCKED {run.name}: {run.directory(self.root)} needs a human (recent writes or no checkpoint)")
                continue
            while True:  # wait for a free slot and the stagger
                self.reap()
                if self.past_deadline():
                    self.log(f"past --no-start-after: no new runs; {len(self.running)} still running")
                    return self.drain(poll_s)
                if self.busy() < self.max_parallel and time.time() - last_start >= self.stagger_s:
                    break
                time.sleep(poll_s)
            self.start(run, action)
            last_start = time.time()
        self.drain(poll_s)

    def drain(self, poll_s: float) -> None:
        while self.running:
            time.sleep(poll_s)
            self.reap()
        failed = [n for n, c in self.exit_codes.items() if c != 0]
        self.log(f"queue done: {len(self.exit_codes)} exited, {len(failed)} failed {failed}")


# ----------------------------------------------------------------------------------------------------------------------
# CLI


def describe(runs: Sequence[QueuedRun], root: Path) -> str:
    lines = [f"{i:3d}  {classify(r, root):7s}  {r.plan:13s}  {r.name}" for i, r in enumerate(runs, 1)]
    counts = {a: sum(classify(r, root) == a for r in runs) for a in (FRESH, RESUME, SKIP, BLOCKED)}
    return "\n".join(lines + [f"total {len(runs)}: " + ", ".join(f"{k} {v}" for k, v in counts.items())])


def detach(argv: Sequence[str]) -> int:
    """Re-launch this queue (without --detach) as a background process that outlives the terminal and the agent session."""
    cmd = [sys.executable, "-m", "scripts.run_queue", *[a for a in argv if a != "--detach"]]
    root = Path(__file__).resolve().parents[1]
    (RESULTS_DIR / "_launch").mkdir(parents=True, exist_ok=True)
    out = open(RESULTS_DIR / "_launch" / f"queue_{dt.date.today():%Y-%m-%d}.stdout.log", "ab")
    if os.name == "nt":
        # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW; breakaway leaves the job object of the parent shell
        flags = 0x00000008 | 0x00000200 | 0x08000000
        try:
            proc = subprocess.Popen(cmd, cwd=root, stdout=out, stderr=out, stdin=subprocess.DEVNULL,
                                    creationflags=flags | 0x01000000)  # CREATE_BREAKAWAY_FROM_JOB
        except OSError:  # the job does not allow breakaway
            proc = subprocess.Popen(cmd, cwd=root, stdout=out, stderr=out, stdin=subprocess.DEVNULL, creationflags=flags)
    else:
        proc = subprocess.Popen(cmd, cwd=root, stdout=out, stderr=out, stdin=subprocess.DEVNULL, start_new_session=True)
    print(f"queue started in the background, PID {proc.pid}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--algo", choices=ALGOS, default=DEFAULT_ALGO, help="algorithm whose runs are queued (one per machine)")
    p.add_argument("--plan", nargs="+", choices=PLAN_NAMES, default=["main"], help="plans to run, in this order")
    p.add_argument("--max-parallel", type=int, default=8, help="busy simulator processes (CLAUDE.md: at most 8)")
    p.add_argument("--stagger-seconds", type=float, default=120.0, help="pause between starts (start-up benchmarks)")
    p.add_argument("--no-start-after", metavar="HH:MM", default=None, help="no new run starts after this local time")
    p.add_argument("--dry-run", action="store_true", help="print the ordered list with skip / resume / fresh and exit")
    p.add_argument("--detach", action="store_true", help="run the queue as a background process and return")
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR, help="results root (default results/)")
    args = p.parse_args(argv)
    if not 1 <= args.max_parallel <= 8:
        p.error("--max-parallel must be in 1..8 (agreed resource limit)")

    runs = build_plan(args.plan, args.algo)
    if args.dry_run:
        print(describe(runs, args.out_dir))
        return 0
    if args.detach:
        return detach(argv)
    root = args.out_dir
    acquire_lock(root / "_launch" / "queue.lock")
    log_path = root / "_launch" / f"queue_{dt.date.today():%Y-%m-%d}.log"
    queue = Queue(runs, root, args.max_parallel, args.stagger_seconds, parse_deadline(args.no_start_after, dt.datetime.now()),
                  log_path)
    queue.log(f"algo={args.algo} plans={args.plan}")
    try:
        queue.run()
    finally:
        (root / "_launch" / "queue.lock").unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
