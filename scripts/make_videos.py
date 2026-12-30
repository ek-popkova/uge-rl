"""Captioned video collection of the learned policies (the video deliverable), sorted into folders for sharing.

    python -m scripts.make_videos --workers 8        # finished recordings are reused

Episodes: the fixed rule of ``docs/evaluation_protocol.md`` section 11 (training seed 0 of each reward, condition ``main``,
``video_episode_seeds``), for both algorithms and all checkpoints (10% / 25% / 50% milestones and final), plus the
fallback for an empty ``both_*`` category and the episodes of the two frame figures of the report. Rendering happens only
in ``scripts.record_video.record``; this script picks the episodes, adds captions and arranges the files. Every episode
of a final checkpoint must reproduce its test CSV row (length and crash), otherwise the script stops.

Output (git-ignored): ``results/videos/collection/`` (upload this folder), raw recordings in ``results/videos/_raw/``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from common.parallel import limit_threads, run_tasks

limit_threads()  # before numpy / torch

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.failure_cases import seeds_by_outcome, video_episode_seeds  # noqa: E402
from common.paths import RESULTS_DIR, eval_csv, final_checkpoint, milestone_checkpoint  # noqa: E402
from common.train_config import TrainBudget  # noqa: E402

REWARDS = ("default", "efficiency", "safety", "balanced")
ALGOS = ("ddqn", "ppo")
ALGO_NAMES = {"ddqn": "Double DQN", "ppo": "PPO"}
FILE_NAMES = {"ddqn": "DDQN", "ppo": "PPO"}
CATEGORY_TEXT = {
    "both_completed": "both final models complete the episode",
    "both_crashed": "both final models crash",
    "ddqn_crashed_only": "only the final Double DQN model crashes",
    "ppo_crashed_only": "only the final PPO model crashes",
}
FINAL = 1.0
FPS = 10  # 5 simulation frames per simulated second, so the videos play at twice real time
SPEEDUP = 2
WIDTH, ROAD_H, BAR_H = 1200, 300, 84
HOLD_S = 1.5  # the last frame stays on screen
LANES = {0: "left", 1: "middle", 2: "right"}


@dataclass(frozen=True)
class Clip:
    """One recorded episode of one checkpoint (``fraction`` of the training budget, 1.0 = final)."""

    algo: str
    reward: str
    variant: str
    fraction: float
    seed: int

    @property
    def model(self) -> tuple[str, str, str, float]:
        return self.algo, self.reward, self.variant, self.fraction

    @property
    def raw_dir(self) -> str:
        return f"{self.algo}_{self.reward}_{self.variant}_{round(self.fraction * 100)}pct"

    @property
    def checkpoint_text(self) -> str:
        steps = round(self.fraction * TrainBudget().total_env_steps)
        name = "final model" if self.fraction == FINAL else f"{round(self.fraction * 100)}% of training"
        return f"{name} ({steps:,} steps)"

    def file_name(self, outcome: str) -> str:
        order = [*sorted(TrainBudget().milestone_fractions), FINAL].index(self.fraction) + 1
        stage = "final" if self.fraction == FINAL else f"{round(self.fraction * 100)}pct"
        reward = "" if self.variant == "main" else f"_{self.reward}"
        return f"{FILE_NAMES[self.algo]}{reward}_{order}_{stage}_{outcome}.mp4"


@dataclass(frozen=True)
class Folder:
    """One output folder: its clips and, optionally, the pair (top, bottom) of the comparison video."""

    path: str
    text: str
    clips: tuple[Clip, ...]
    pair: Optional[tuple[Clip, Clip]] = None


def plan(root: Path = RESULTS_DIR) -> list[Folder]:
    """All folders of the collection, from the test CSVs only (nothing is picked by looking at a video)."""
    fractions = [*sorted(TrainBudget().milestone_fractions), FINAL]
    out = []
    for i, reward in enumerate(REWARDS, start=1):
        csvs = {a: eval_csv(a, reward, 0, "main", root) for a in ALGOS}
        for category, seed in video_episode_seeds(csvs["ddqn"], csvs["ppo"]).items():
            base = f"{i}_reward_{reward}"
            if seed is not None:
                clips = tuple(Clip(a, reward, "main", f, seed) for a in ALGOS for f in fractions)
                pair = tuple(Clip(a, reward, "main", FINAL, seed) for a in ALGOS)
                out.append(Folder(f"{base}/{category}_seed{seed}", CATEGORY_TEXT[category], clips, pair))
            elif category.startswith("both_"):
                for a in ALGOS:
                    seeds = seeds_by_outcome(csvs[a], category.removeprefix("both_"), 1)
                    out += [Folder(f"{base}/{FILE_NAMES[a]}_{category.removeprefix('both_')}_seed{s}",
                                   f"no test episode where {CATEGORY_TEXT[category]}; the crash of {ALGO_NAMES[a]} "
                                   "with the lowest return instead", (Clip(a, reward, "main", FINAL, s),)) for s in seeds]
    from scripts.figlib.frames import ALGO_MODELS, DEFAULT_MODELS, pick_episodes

    for name, models in (("PPO_balanced_vs_PPO_speed", DEFAULT_MODELS), ("PPO_vs_DDQN_balanced", ALGO_MODELS)):
        a, b = (pd.read_csv(eval_csv(m.algo, m.reward, m.seed, "main", root, m.variant)) for m in models)
        for e in pick_episodes(a, b):
            pair = tuple(Clip(m.algo, m.reward, m.variant, FINAL, e.seed) for m in models)
            out.append(Folder(f"5_report_figures/{name}/seed{e.seed}", "episode of a frame figure in the report", pair, pair))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------------------------------------------------
def raw_paths(clip: Clip, raw: Path) -> tuple[Path, Path]:
    d = raw / clip.raw_dir
    return d / f"clip-main-seed{clip.seed}-episode-0.mp4", d / f"seed{clip.seed}.json"


def record_model(task: tuple[tuple[Clip, ...], str, str]) -> None:
    """Record the missing episodes of one checkpoint; the state file is written last and marks a finished episode."""
    clips, root, raw = task
    from scripts.record_video import load_agent, record

    c = clips[0]
    if c.fraction == FINAL:
        checkpoint = final_checkpoint(c.algo, c.reward, 0, Path(root), c.variant)
    else:
        checkpoint = milestone_checkpoint(c.algo, c.reward, 0, c.fraction, Path(root), c.variant)
    agent = load_agent(c.algo, str(checkpoint))
    limit_threads()
    states: dict[int, list] = {x.seed: [] for x in clips}

    def on_state(seed: int, env, info: dict) -> None:
        ego = env.vehicle
        states[seed].append([float(ego.speed), int(ego.lane_index[2]), bool(ego.crashed)])

    record(agent, "clip", "main", c.reward, list(states), str(Path(raw) / c.raw_dir), smooth=True, on_state=on_state)
    for x in clips:
        raw_paths(x, Path(raw))[1].write_text(json.dumps(states[x.seed]), encoding="utf-8")


def outcome(states: list) -> str:
    return "crash" if states[-1][2] else "completed"


def check_against_csv(clip: Clip, states: list, root: Path) -> None:
    df = pd.read_csv(eval_csv(clip.algo, clip.reward, 0, "main", root, clip.variant)).set_index("seed")
    row = df.loc[clip.seed]
    if len(states) - 1 != int(row["length"]) or states[-1][2] != bool(row["crashed"]):
        raise RuntimeError(f"{clip} does not reproduce its test episode: {len(states) - 1} steps, {outcome(states)}; "
                           f"CSV: {int(row['length'])} steps, crashed {row['crashed']}")


# ---------------------------------------------------------------------------------------------------------------------
# Captions and layout
# ---------------------------------------------------------------------------------------------------------------------
def font(size: int, bold: bool = False):
    import matplotlib
    from PIL import ImageFont

    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)


def panel(clip: Clip, raw: Path) -> list[np.ndarray]:
    """Frames ``(BAR_H + ROAD_H, WIDTH, 3)``: a caption bar above the road."""
    import imageio.v2 as iio
    from PIL import Image, ImageDraw

    video, state_file = raw_paths(clip, raw)
    states = json.loads(state_file.read_text(encoding="utf-8"))
    with iio.get_reader(str(video)) as reader:
        frames = [np.asarray(f) for f in reader]
    n_steps = len(states) - 1
    per_step = (len(frames) - 1) / n_steps
    if per_step != 5:  # simulation_frequency / policy_frequency
        raise RuntimeError(f"{video}: {len(frames)} frames for {n_steps} steps, expected 5 per step")
    title = f"{ALGO_NAMES[clip.algo]}  |  reward: {clip.reward}  |  {clip.checkpoint_text}"
    big, small, bold = font(26, True), font(22), font(24, True)
    out = []
    for i, frame in enumerate(frames):
        t = min(int(i // per_step), n_steps)
        last = i == len(frames) - 1
        speed, lane, _ = states[t]
        img = Image.new("RGB", (WIDTH, BAR_H + ROAD_H), (28, 32, 38))
        img.paste(Image.fromarray(frame).resize((WIDTH, ROAD_H), Image.LANCZOS), (0, BAR_H))
        draw = ImageDraw.Draw(img)
        draw.text((14, 8), title, font=big, fill="white")
        draw.text((14, 46), f"test episode {clip.seed}   t = {t:2d} s   {speed:4.1f} m/s   {LANES[lane]} lane",
                  font=small, fill=(200, 206, 214))
        if last:
            text, color = ("CRASH", (255, 90, 80)) if states[-1][2] else ("COMPLETED", (110, 220, 130))
            draw.text((WIDTH - 14, 44), text, font=bold, fill=color, anchor="ra")
        out.append(np.asarray(img))
    return out


def stack(columns: Sequence[Sequence[np.ndarray]]) -> list[np.ndarray]:
    """Panels above each other; a shorter episode keeps its last frame."""
    n = max(map(len, columns))
    return [np.vstack([c[min(i, len(c) - 1)] for c in columns]) for i in range(n)]


def write(path: Path, frames: Sequence[np.ndarray], hold: bool = True) -> None:
    import imageio.v2 as iio

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".part.mp4")
    with iio.get_writer(str(tmp), fps=FPS, codec="libx264", pixelformat="yuv420p", macro_block_size=4,
                        output_params=["-crf", "20", "-movflags", "+faststart"]) as w:
        for f in frames:
            w.append_data(f)
        for _ in range(round(HOLD_S * FPS) if hold else 0):
            w.append_data(frames[-1])
    os.replace(tmp, path)


def write_folder(task: tuple[Folder, str, str]) -> None:
    folder, raw, out = task
    target = Path(out) / folder.path
    panels = {c: panel(c, Path(raw)) for c in folder.clips}
    for c, frames in panels.items():
        states = json.loads(raw_paths(c, Path(raw))[1].read_text(encoding="utf-8"))
        write(target / c.file_name(outcome(states)), frames)
    if folder.pair:
        write(target / "0_comparison_final_models.mp4", stack([panels[c] for c in folder.pair]))


def card(lines: Sequence[str]) -> list[np.ndarray]:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (WIDTH, 2 * (BAR_H + ROAD_H)), (28, 32, 38))
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        draw.text((WIDTH // 2, 300 + 56 * i), line, font=font(38 if i == 0 else 26, i == 0), fill="white", anchor="mm")
    return [np.asarray(img)] * round(2.5 * FPS)


def progress_grid(clips: Sequence[Clip], raw: Path) -> list[np.ndarray]:
    """Learning progress: one column per algorithm, one row per checkpoint, at half size."""
    from PIL import Image, ImageDraw

    small = font(17, True)
    cols = []
    for algo in ALGOS:
        rows = []
        for c in [c for c in clips if c.algo == algo]:
            full = panel(c, raw)
            crash = json.loads(raw_paths(c, raw)[1].read_text(encoding="utf-8"))[-1][2]
            tiles = []
            for i, f in enumerate(full):
                img = Image.new("RGB", (WIDTH // 2, 192), (28, 32, 38))
                img.paste(Image.fromarray(f[BAR_H:]).resize((WIDTH // 2, ROAD_H // 2), Image.LANCZOS), (0, 42))
                draw = ImageDraw.Draw(img)
                draw.text((8, 12), f"{ALGO_NAMES[algo]}, {c.checkpoint_text}", font=small, fill="white")
                if i == len(full) - 1:
                    draw.text((WIDTH // 2 - 8, 12), "CRASH" if crash else "COMPLETED", font=small, anchor="ra",
                              fill=(255, 90, 80) if crash else (110, 220, 130))
                tiles.append(np.asarray(img))
            rows.append(tiles)
        cols.append(stack(rows))
    n = max(map(len, cols))
    return [np.hstack([c[min(i, len(c) - 1)] for c in cols]) for i in range(n)]


def write_segment(task: tuple[int, str, str, object]) -> None:
    """One part of the overview: a title card followed by the comparison (or the learning-progress grid)."""
    index, raw, tmp, item = task
    folder: Folder = item  # type: ignore[assignment]
    reward, seed = folder.clips[0].reward, folder.clips[0].seed
    if index == 0:
        head = card(["Highway driving with Double DQN and PPO", "Same traffic for both algorithms, training seed 0,",
                     f"deterministic policies, playback at {SPEEDUP}x real time"])
        frames = head + card(["Learning progress", f"reward: {reward}, test episode {seed}",
                              "10%, 25%, 50% and 100% of training"]) + progress_grid(folder.clips, Path(raw))
    else:
        category = Path(folder.path).name.rsplit("_seed", 1)[0]
        frames = card([f"Reward: {reward}", f"test episode {seed}", CATEGORY_TEXT[category]])
        frames = frames + stack([panel(c, Path(raw)) for c in folder.pair])
    write(Path(tmp) / f"{index:02d}.mp4", frames)


def write_overview(folders: Sequence[Folder], raw: Path, out: Path, workers: int) -> None:
    import subprocess

    import imageio_ffmpeg

    main = [f for f in folders if f.pair and f.path[0] in "1234"]
    progress = next(f for f in main if "balanced/both_completed" in f.path)
    tmp = raw / "_overview"
    run_tasks(write_segment, [(i, str(raw), str(tmp), f) for i, f in enumerate([progress, *main])], workers, "overview", True)
    parts = [tmp / f"{i:02d}.mp4" for i in range(len(main) + 1)]
    (tmp / "list.txt").write_text("".join(f"file '{p.name}'\n" for p in parts), encoding="utf-8")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-i", "list.txt", "-c", "copy",
                    "-movflags", "+faststart", str((out / "0_overview.mp4").resolve())], check=True, cwd=tmp)


def readme(folders: Sequence[Folder]) -> str:
    lines = [
        "Videos of the learned driving policies: Double DQN vs PPO in HighwayEnv", "",
        "Start with 0_overview.mp4: learning progress, then Double DQN (top) and PPO (bottom) in the same episodes.", "",
        f"All videos: training seed 0, medium traffic density, deterministic policy, {SPEEDUP}x real time.",
        "The green car is controlled by the agent; an episode lasts at most 30 s of simulated time.",
        "The same test episode number means the same initial traffic for every model.", "",
        "Folders 1-4: one per training reward, then one per test episode. The episode is the lowest test seed of its",
        "category (a fixed rule, not picked by looking at videos). A category without any such episode has no folder.",
        "Files: <algorithm>_<1-4>_<checkpoint>_<outcome>.mp4; checkpoints after 10%, 25%, 50% of training and final.",
        "The folder name describes the final models; earlier checkpoints may end differently.",
        "0_comparison_final_models.mp4 shows the two final models together.",
        "Folder 5: the episodes of the frame figures in the report.", "", "Content:"]
    return "\n".join(lines + [f"  {f.path}: {f.text}" for f in folders]) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=4, help="processes (at most 8, CLAUDE.md)")
    p.add_argument("--root", type=Path, default=RESULTS_DIR)
    p.add_argument("--raw-dir", type=Path, default=RESULTS_DIR / "videos" / "_raw")
    args = p.parse_args(argv)
    out_dir = RESULTS_DIR / "videos" / "collection"  # fixed: this folder is replaced on every run
    folders = plan(args.root)
    clips = list(dict.fromkeys(c for f in folders for c in f.clips))
    todo: dict[tuple, list[Clip]] = {}
    for c in clips:
        if not all(x.exists() for x in raw_paths(c, args.raw_dir)):
            todo.setdefault(c.model, []).append(c)
    tasks = sorted(((tuple(v), str(args.root), str(args.raw_dir)) for v in todo.values()), key=lambda t: -len(t[0]))
    print(f"{len(folders)} folders, {len(clips)} episodes, {sum(map(len, todo.values()))} to record")
    run_tasks(record_model, tasks, args.workers, "record", True)
    for c in clips:
        if c.fraction == FINAL:
            check_against_csv(c, json.loads(raw_paths(c, args.raw_dir)[1].read_text(encoding="utf-8")), args.root)
    if out_dir.exists():
        shutil.rmtree(out_dir)  # generated by this script only
    out_dir.mkdir(parents=True)
    run_tasks(write_folder, [(f, str(args.raw_dir), str(out_dir)) for f in sorted(folders, key=lambda f: -len(f.clips))],
              args.workers, "captions", True)
    write_overview(folders, args.raw_dir, out_dir, args.workers)
    (out_dir / "README.txt").write_text(readme(folders), encoding="utf-8")
    print(f"done: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
