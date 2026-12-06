"""F8: qualitative frames of the same test episodes driven by two models.

Videos are recorded ONLY by ``scripts/record_video.py`` (the one script allowed to render), run as a subprocess with
explicit ``--seeds`` from the final checkpoints (deterministic actions). ``env.reset(seed=...)`` reproduces the test
episode that the per-episode test CSV measured, so the chosen seeds are picked from those CSVs:

* contrast episodes: both models complete the episode and the second model passes many more vehicles (the
  difference following vs overtaking is visible);
* a failure case: an episode in which one of the models crashes (the second model preferred), if there is one.

Videos stay in ``results/videos/<algo>_<reward>_<variant>_seed<s>/`` (git-ignored); existing videos are reused.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.paths import ROOT, eval_csv, final_checkpoint
from scripts.figlib.style import FULL_WIDTH, MUTED_TEXT, log, reward_color

VIDEO_DIR = ROOT / "results" / "videos"


@dataclass(frozen=True)
class Model:
    algo: str
    reward: str
    variant: str
    seed: int
    label: str

    @property
    def key(self) -> str:
        return f"{self.algo}_{self.reward}_{self.variant}_seed{self.seed}"


DEFAULT_MODELS = (
    Model("ppo", "balanced", "main", 0, "PPO balanced"),
    Model("ppo", "speed", "supp-speed", 0, "PPO speed (supp.)"),
)


@dataclass(frozen=True)
class Episode:
    seed: int
    kind: str  # "contrast" | "failure"
    lengths: tuple[int, ...]  # episode length [steps = s] per model
    crashed: tuple[bool, ...]


def pick_episodes(a: pd.DataFrame, b: pd.DataFrame, n_contrast: int = 2) -> list[Episode]:
    """Test episodes for the frame figure from the per-episode test CSVs of model ``a`` (reference) and ``b``.

    Contrast: both completed, sorted by the difference in overtakes (b - a), then lane changes (b - a), then the seed
    (deterministic). Failure: an episode where ``b`` crashed and ``a`` did not; else any episode where either crashed;
    the earliest seed. Returns at most ``n_contrast + 1`` episodes."""
    m = a.merge(b, on="seed", suffixes=("_a", "_b"))
    if m.empty:
        return []
    crashed_a, crashed_b = m["crashed_a"].astype(bool), m["crashed_b"].astype(bool)
    both_ok = m[~crashed_a & ~crashed_b].copy()
    both_ok["d_overtakes"] = both_ok["overtakes_b"] - both_ok["overtakes_a"]
    both_ok["d_lanes"] = both_ok["lane_changes_b"] - both_ok["lane_changes_a"]
    both_ok = both_ok.sort_values(["d_overtakes", "d_lanes", "seed"], ascending=[False, False, True])
    out = [Episode(int(r["seed"]), "contrast", (int(r["length_a"]), int(r["length_b"])), (False, False))
           for _, r in both_ok.head(n_contrast).iterrows()]
    fail = m[crashed_b & ~crashed_a]
    if fail.empty:
        fail = m[crashed_a | crashed_b]
    if not fail.empty:
        r = fail.sort_values("seed").iloc[0]
        out.append(Episode(int(r["seed"]), "failure", (int(r["length_a"]), int(r["length_b"])),
                           (bool(r["crashed_a"]), bool(r["crashed_b"]))))
    return out


def video_path(model: Model, seed: int, condition: str = "main", video_dir: Path = VIDEO_DIR) -> Path:
    name = f"{model.algo}-{final_checkpoint(model.algo, model.reward, model.seed, variant=model.variant).stem}"
    return video_dir / model.key / f"{name}-{condition}-seed{seed}-episode-0.mp4"


def record(model: Model, seeds: Sequence[int], condition: str = "main", root: Path = ROOT / "results",
           video_dir: Path = VIDEO_DIR) -> list[Path]:
    """Record the missing episodes of ``model`` with ``scripts/record_video.py`` (final checkpoint, deterministic)."""
    missing = [s for s in seeds if not video_path(model, s, condition, video_dir).exists()]
    if missing:
        ckpt = final_checkpoint(model.algo, model.reward, model.seed, root, model.variant)
        cmd = [sys.executable, "-m", "scripts.record_video", "--algo", model.algo, "--checkpoint", str(ckpt),
               "--reward", model.reward, "--condition", condition, "--seeds", *map(str, missing),
               "--out-dir", str(video_dir / model.key)]
        log.info("F8: recording %s seeds %s", model.key, missing)
        subprocess.run(cmd, check=True, cwd=ROOT)
    return [video_path(model, s, condition, video_dir) for s in seeds]


def read_frames(path: Path) -> np.ndarray:
    """All frames of an mp4 as ``(n, height, width, 3)`` (imageio with the imageio-ffmpeg backend of the lock file)."""
    import imageio.v2 as iio

    with iio.get_reader(str(path)) as reader:
        return np.stack([np.asarray(frame) for frame in reader])


def frame_times(length_s: int, n: int) -> list[float]:
    """``n`` time points in seconds: evenly spread over the episode, the last one is its final frame (the crash
    in a failure episode)."""
    return [float(t) for t in np.linspace(0, length_s, n + 1)[1:]] if length_s > 0 else [0.0] * n


def frame_at(frames: np.ndarray, t: float, length_s: int) -> np.ndarray:
    idx = int(round(t / max(length_s, 1e-9) * (len(frames) - 1)))
    return frames[min(max(idx, 0), len(frames) - 1)]


def fig_frames(models: Sequence[Model] = DEFAULT_MODELS, condition: str = "main", n_frames: int = 3,
               root: Path = ROOT / "results", video_dir: Path = VIDEO_DIR):
    """Record (if needed) and assemble the frame figure.

    Returns ``([Figure], episodes, videos)``; three empty lists if the test CSVs of the models are missing."""
    from scripts.figlib.figures import Figure

    csvs = [eval_csv(m.algo, m.reward, m.seed, condition, root, m.variant) for m in models]
    if not all(p.exists() for p in csvs):
        log.info("F8: test CSVs of %s missing, skipped", [m.key for m, p in zip(models, csvs) if not p.exists()])
        return [], [], []
    episodes = pick_episodes(pd.read_csv(csvs[0]), pd.read_csv(csvs[1]))
    if not episodes:
        log.info("F8: no common test episodes, skipped")
        return [], [], []
    videos = {m: record(m, [e.seed for e in episodes], condition, root, video_dir) for m in models}

    n_rows = len(episodes) * len(models)
    fig, axes = plt.subplots(n_rows, n_frames, figsize=(FULL_WIDTH, 0.62 * n_rows + 0.2), squeeze=False,
                             gridspec_kw={"wspace": 0.03, "hspace": 0.08})
    for e_i, ep in enumerate(episodes):
        for m_i, model in enumerate(models):
            r = e_i * len(models) + m_i
            frames = read_frames(videos[model][e_i])
            length = ep.lengths[m_i]
            for c, t in enumerate(frame_times(length, n_frames)):
                ax = axes[r, c]
                ax.imshow(frame_at(frames, t, length))
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_color(reward_color(model.reward))
                    spine.set_linewidth(1.2)
                status = "crash" if ep.crashed[m_i] and c == n_frames - 1 else ""
                ax.text(0.01, 0.95, f"t = {t:.0f} s" + (f" ({status})" if status else ""), transform=ax.transAxes,
                        fontsize=6.3, va="top", ha="left", color="#111111",
                        bbox={"facecolor": "white", "alpha": 0.75, "lw": 0, "pad": 0.8})
            failed = ep.kind == "failure" and ep.crashed[m_i]
            label = f"{model.label}\nseed {ep.seed}" + ("\n(failure case)" if failed else "")
            axes[r, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=7, labelpad=4)
    fig.align_ylabels(axes[:, 0])
    seeds = ", ".join(str(e.seed) for e in episodes)
    caption = (f"Frames of the same test episodes (seeds {seeds}, condition \\code{{{condition}}}) driven by "
               + " and by ".join(f"{m.label.replace('(supp.)', '(supplementary)')} (training seed {m.seed})"
                                 for m in models)
               + " (frame border = reward colour), final checkpoints, deterministic actions. The camera follows the "
               f"green ego vehicle; traffic drives to the right. Frames at {n_frames} evenly spaced time points; the "
               f"last frame is the end of the episode. The first {sum(e.kind == 'contrast' for e in episodes)} episodes "
               "are those in which both models complete the episode and the second passes the most vehicles more than "
               "the first; the last one is a failure case (the first test seed in which one model crashes). Full "
               "videos: appendix.")
    all_videos = [p for m in models for p in videos[m]]
    return [Figure("f8_frames", fig, caption)], episodes, all_videos
