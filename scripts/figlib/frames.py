"""F8: qualitative frames of the same test episodes driven by two models.

Videos are recorded ONLY by ``scripts/record_video.py`` (the one script allowed to render), run as a subprocess with
explicit ``--seeds`` from the final checkpoints (deterministic actions). ``env.reset(seed=...)`` reproduces the test
episode that the per-episode test CSV measured, so the episodes are picked from those CSVs:

* contrast episodes: both models complete the episode and the second model passes many more vehicles (the
  difference following vs overtaking is visible);
* a failure case: an episode in which one of the models crashes (the second model preferred), if there is one.

The frames are chosen from the data: the same episodes are replayed WITHOUT rendering (``trace_model``: one env per
model, reused for every seed) to read the ego speed, lane and the step of its first overtake; the replay must match the
test CSV (length and crash), otherwise the figure is refused. Contrast episodes show the steps around the second model's
first overtake (the same steps for both models), the failure case the last steps up to the crash. Each frame is cropped
around the ego vehicle and annotated with the time, ego speed and lane.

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
# DDQN vs PPO under the same reward (training seed 0, main condition: the report video rule, CLAUDE.md "videos").
ALGO_MODELS = (
    Model("ppo", "balanced", "main", 0, "PPO balanced"),
    Model("ddqn", "balanced", "main", 0, "Double DQN balanced"),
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
    """All frames of an mp4 as ``(n, height, width, 3)`` (imageio with the imageio-ffmpeg backend of the lock file).
    ``RecordVideo`` stores the frame after ``reset`` and one per step: frame ``t`` is the state after step ``t``."""
    import imageio.v2 as iio

    with iio.get_reader(str(path)) as reader:
        return np.stack([np.asarray(frame) for frame in reader])


# ---------------------------------------------------------------------------------------------------------------------
# Replay without rendering: ego speed, lane and the first overtake per step
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Trace:
    """One replayed episode; index ``t`` = state after step ``t`` (``t = 0``: after reset)."""

    speed: tuple[float, ...]  # ego speed [m/s]
    lane: tuple[int, ...]  # ego lane index (0 = leftmost)
    crashed: bool
    first_overtake: Optional[int]  # first step after which a vehicle that was ahead is behind the ego

    @property
    def length(self) -> int:
        return len(self.speed) - 1


def first_overtake_step(ahead: Sequence[set]) -> Optional[int]:
    """First step ``t >= 1`` at which a vehicle that was ahead of the ego at ``t - 1`` is no longer ahead (the ego
    passed it); ``ahead[t]`` is the set of vehicle ids ahead of the ego after step ``t``. None if it never happens.
    Same notion as the ``overtakes`` metric (vehicles passed, not manoeuvres)."""
    for t in range(1, len(ahead)):
        if ahead[t - 1] - ahead[t]:
            return t
    return None


def trace_model(model: Model, seeds: Sequence[int], condition: str = "main",
                root: Path = ROOT / "results") -> dict[int, Trace]:
    """Replay ``model`` (final checkpoint, deterministic) on ``seeds`` without rendering; one env for all seeds."""
    from common.envs import make_test_env
    from scripts.record_video import load_agent

    agent = load_agent(model.algo, str(final_checkpoint(model.algo, model.reward, model.seed, root, model.variant)))
    env = make_test_env(condition, model.reward)  # render_mode None
    out = {}
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            agent.start_episode(seed)
            u = env.unwrapped
            speed, lane, ahead = [], [], []

            def snapshot() -> None:
                ego = u.vehicle
                speed.append(float(ego.speed))
                lane.append(int(ego.lane_index[2]))
                ahead.append({id(v) for v in u.road.vehicles if v is not ego and v.position[0] > ego.position[0]})

            snapshot()
            done, info = False, {}
            while not done:
                obs, _, terminated, truncated, info = env.step(agent.act(obs, deterministic=True))
                snapshot()
                done = terminated or truncated
            out[seed] = Trace(tuple(speed), tuple(lane), bool(info.get("crashed", False)), first_overtake_step(ahead))
    finally:
        env.close()
    return out


def choose_steps(ep: Episode, traces: Sequence[Trace], n: int = 3, gap: int = 2) -> list[int]:
    """Steps to show (the same for every model of the episode).

    Contrast: ``n`` steps ``gap`` apart around the second model's first overtake (``first_overtake - gap`` ... );
    without an overtake, evenly spread. Failure: the last ``n`` steps ``gap`` apart of the model that crashed, ending at
    its crash. Steps are clipped to [0, the crashed / longest episode]."""
    if ep.kind == "failure":
        i = next(k for k, c in enumerate(ep.crashed) if c)
        end = traces[i].length
        return sorted({max(0, end - gap * (n - 1 - k)) for k in range(n)})
    longest = max(t.length for t in traces)
    t0 = traces[-1].first_overtake
    if t0 is None:
        return [int(round(x)) for x in np.linspace(longest / n, longest, n)]
    start = min(max(0, t0 - gap), max(0, longest - gap * (n - 1)))
    return [start + gap * k for k in range(n)]


LANE_NAMES = {0: "left", 1: "middle", 2: "right"}  # 3 lanes (common.config.BASE_CONFIG)
# Crop around the ego (highway-env draws it at centering_position = (0.3, 0.5) of the 600 x 150 screen): a little
# behind, mostly ahead, all three lanes in either direction.
CROP = (0.2, 0.72, 0.16, 0.84)  # x0, x1, y0, y1 as fractions of the frame width / height


def crop(frame: np.ndarray, box: tuple[float, float, float, float] = CROP) -> np.ndarray:
    h, w = frame.shape[:2]
    x0, x1, y0, y1 = box
    return frame[int(round(y0 * h)):int(round(y1 * h)), int(round(x0 * w)):int(round(x1 * w))]


def frame_label(t: int, trace: Trace, crashed_here: bool) -> str:
    t = min(t, trace.length)
    text = f"t = {t} s, {trace.speed[t]:.1f} m/s, {LANE_NAMES.get(trace.lane[t], trace.lane[t])} lane"
    return text + (" (crash)" if crashed_here else "")


def fig_frames(models: Sequence[Model] = DEFAULT_MODELS, condition: str = "main", n_frames: int = 3,
               root: Path = ROOT / "results", video_dir: Path = VIDEO_DIR, name: str = "f8_frames"):
    """Record (if needed), replay and assemble the frame figure.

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
    seeds = [e.seed for e in episodes]
    videos = {m: record(m, seeds, condition, root, video_dir) for m in models}
    traces = {m: trace_model(m, seeds, condition, root) for m in models}
    for m in models:  # the replay must be the test episode
        for e in episodes:
            i = models.index(m)
            tr = traces[m][e.seed]
            if tr.length != e.lengths[i] or tr.crashed != e.crashed[i]:
                raise RuntimeError(f"F8: replay of {m.key} seed {e.seed} differs from the test CSV "
                                   f"(length {tr.length} vs {e.lengths[i]}, crashed {tr.crashed} vs {e.crashed[i]})")

    n_rows = len(episodes) * len(models)
    fig, axes = plt.subplots(n_rows, n_frames, figsize=(FULL_WIDTH, 0.8 * n_rows + 0.1), squeeze=False,
                             gridspec_kw={"wspace": 0.03, "hspace": 0.32})
    chosen = {}
    for e_i, ep in enumerate(episodes):
        steps = choose_steps(ep, [traces[m][ep.seed] for m in models], n_frames)
        chosen[ep.seed] = steps
        for m_i, model in enumerate(models):
            r = e_i * len(models) + m_i
            frames = read_frames(videos[model][e_i])
            trace = traces[model][ep.seed]
            for c in range(n_frames):
                ax = axes[r, c]
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_color(reward_color(model.reward))
                    spine.set_linewidth(1.2)
                if c >= len(steps):
                    continue
                t = min(steps[c], trace.length)
                ax.imshow(crop(frames[min(t, len(frames) - 1)]), interpolation="lanczos")
                crashed_here = trace.crashed and t == trace.length
                ax.text(0.5, -0.04, frame_label(t, trace, crashed_here), transform=ax.transAxes, fontsize=6.3,
                        va="top", ha="center", color="#111111")  # under the frame: no lane is covered
            failed = ep.kind == "failure" and ep.crashed[m_i]
            label = f"{model.label}\nseed {ep.seed}" + ("\n(failure case)" if failed else "")
            axes[r, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=7, labelpad=4)
    fig.align_ylabels(axes[:, 0])
    contrast = [e for e in episodes if e.kind == "contrast"]
    caption = (f"Frames of the same test episodes (condition \\code{{{condition}}}) driven by "
               + " and by ".join(f"{m.label.replace('(supp.)', '(supplementary)')} (training seed {m.seed})"
                                 for m in models)
               + " (frame border = reward colour), final checkpoints, deterministic actions; each frame is cropped "
               "around the green ego vehicle (traffic drives to the right) and labelled with the time, the ego speed "
               "and lane. Speed, lane and overtakes come from a replay of the same seeds without rendering (identical "
               "to the test episodes: same length and outcome). "
               + (f"Seeds {', '.join(str(e.seed) for e in contrast)}: both models complete the episode and the second "
                  "passes the most vehicles more than the first; shown are the steps around its first overtake, the "
                  "same steps for both models. " if contrast else "")
               + "".join(f"Seed {e.seed} (failure case): the last steps up to the crash. " for e in episodes
                         if e.kind == "failure")
               + "Full videos: appendix.")
    log.info("F8 frames (seed: steps): %s", chosen)
    all_videos = [p for m in models for p in videos[m]]
    return [Figure(name, fig, caption)], episodes, all_videos
