"""Figures F1-F7 of the report (F8, the video frames, is in ``frames.py``).

Every function takes a ``ResultsData`` and returns a list of ``Figure`` records (name, matplotlib figure, draft caption);
an empty list means "no data for this figure" (logged, never an error). Algorithms are discovered from the data, so a
DDQN series appears with its own marker / line style as soon as its results exist, with the same colours and axes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from common.actions import N_ACTIONS
from common.config import (
    REWARDS,
    SENSITIVITY_REWARD,
    SENSITIVITY_SEEDS,
    TARGET_CONSECUTIVE,
    TARGET_PERFORMANCE,
    is_supplementary_reward,
)
from common.paths import ALGORITHMS, MAIN_VARIANT, supplementary_variant
from common.train_config import (
    CONFIG_CLASSES,
    SENSITIVITY_GRID,
    SUPPLEMENTARY_BASE_REWARD,
    SUPPLEMENTARY_RUNS,
    expand_sensitivity_grid,
)
from scripts.figlib.data import ResultsData, finite, nanmean, return_column, seed_stats
from scripts.figlib.labels import PointLabel, place_labels, spread_1d
from scripts.figlib.style import (
    ACTION_COLORS,
    ACTION_LABELS,
    ACTION_ORDER,
    BASELINE_ORDER,
    BASELINE_STYLE,
    CONDITION_LABELS,
    FULL_WIDTH,
    MUTED_TEXT,
    REWARD_ORDER,
    TARGET_FILL,
    algo_label,
    algo_marker,
    log,
    panel_letter,
    reward_color,
)


@dataclass
class Figure:
    name: str
    fig: Any
    caption: str


STEP_LABEL = r"environment steps [$\times 10^3$]"
SEED_ALPHA = 0.35
BAND_ALPHA = 0.16


def _sorted_rewards(rewards) -> list[str]:
    known = [r for r in REWARD_ORDER if r in set(rewards)]
    return known + sorted(set(rewards) - set(known))


def _note_algorithms(figure: str, algos: list[str]) -> None:
    missing = [a for a in ALGORITHMS if a not in algos]
    if missing:
        log.info("%s: %s only (no data for %s)", figure, ", ".join(algo_label(a) for a in algos),
                 ", ".join(algo_label(a) for a in missing))


# Valid ranges of bounded metrics. FIGURES clip the displayed interval to them (a t-interval over a few seeds of a rate
# near 0 can reach below 0); the TABLES keep the protocol's unclipped t-interval.
UNIT_METRICS = {"crash_rate", "completion_rate", "near_miss_rate", "rightmost_lane_share", "clip_fraction"}
NON_NEGATIVE_METRICS = {"lane_changes", "overtakes", "overtakes_per_km", "crashes_per_km", "lane_change_reversals",
                        "n_speed_changes", "distance_m", "mean_speed", "entropy", "approx_kl", "kl_after_update",
                        "epsilon", "grad_norm", "td_loss"}
CLIP_NOTE = "Displayed intervals are clipped to the valid range of the metric (rates in [0, 1], counts $\\geq 0$)."


def valid_range(metric: str) -> tuple[float, float]:
    if metric in UNIT_METRICS or metric.startswith("share_"):
        return 0.0, 1.0
    if metric in NON_NEGATIVE_METRICS:
        return 0.0, math.inf
    if metric == "explained_variance":
        return -math.inf, 1.0
    return -math.inf, math.inf


def clip_interval(metric: str, lo, hi):
    """``(lo, hi)`` clipped to ``valid_range(metric)`` (scalars or arrays; NaN stays NaN)."""
    a, b = valid_range(metric)
    return np.clip(lo, a, b), np.clip(hi, a, b)


def _ci_err(row: pd.Series, metric: str) -> Optional[np.ndarray]:
    """``[[mean - lo], [hi - mean]]`` for ``errorbar``, the interval clipped to the valid range; None without an
    interval (fewer than two seeds)."""
    lo, hi, m = row.get(f"{metric}_lo"), row.get(f"{metric}_hi"), row.get(metric)
    if not (finite(lo) and finite(hi)):
        return None
    lo, hi = clip_interval(metric, float(lo), float(hi))
    return np.array([[max(m - lo, 0.0)], [max(hi - m, 0.0)]])


def _band(ax, x, curve: pd.DataFrame, metric: str, color: str, shift: float = 0.0) -> None:
    """95% band of a learning curve, clipped to the valid range of ``metric`` (before an optional shift)."""
    lo, hi = clip_interval(metric, curve["ci_low"].to_numpy(float), curve["ci_high"].to_numpy(float))
    ax.fill_between(x, lo - shift, hi - shift, color=color, alpha=BAND_ALPHA, lw=0, zorder=2)


def dash_span(seeds) -> str:
    """Seed range for FIGURE text with a real en dash (``0–2``); LaTeX text uses ``--`` (``_seed_span``)."""
    return _seed_span(seeds).replace("--", "–")


def _dot_ci(ax, x, y, xerr, yerr, color, marker, supplementary=False, size=6.5, zorder=4, lw=1.1, dashed=False):
    """Mean marker with its 95% interval (error bars in one or both directions); open marker = supplementary run."""
    eb = ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt=marker, color=color, ms=size, mew=1.2, elinewidth=lw, capsize=0,
                     mfc="white" if supplementary else color, mec=color, zorder=zorder)
    if dashed:
        for line in eb[2]:
            line.set_linestyle((0, (2, 1.5)))
    return eb


def top_legend(fig, handles, ncol: Optional[int] = None, gap_in: float = 0.2) -> None:
    """Shared key above the panels, ``gap_in`` inches above the top of the subplot area (room for panel letters)."""
    top = fig.subplotpars.top + gap_in / fig.get_figheight()
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, top), ncol=ncol or len(handles), fontsize=7.5,
               handletextpad=0.4, columnspacing=1.2, handlelength=1.6)


def _target_regions() -> list[tuple[str, float, float]]:
    """(level, minimum mean speed, maximum crash rate) of every ``TARGET_PERFORMANCE`` level, loosest first."""
    regions = []
    for level, conditions in TARGET_PERFORMANCE.items():
        bounds = {c["metric"]: float(c["value"]) for c in conditions}
        if "mean_speed" in bounds and "crash_rate" in bounds:
            regions.append((level, bounds["mean_speed"], bounds["crash_rate"]))
    return sorted(regions, key=lambda r: (r[1], -r[2]))


def _shade_targets(ax, label: bool) -> None:
    for i, (level, speed, crash) in enumerate(_target_regions()):
        ax.add_patch(Rectangle((speed, -10), 100, crash + 10, facecolor=TARGET_FILL, alpha=0.45, lw=0, zorder=0))
        if label:
            ax.text(speed + 0.12, crash - 0.015, level.replace("_", " "), fontsize=7, color=MUTED_TEXT, ha="left",
                    va="top", zorder=1)


def _zoom_window(models: pd.DataFrame, stats: pd.DataFrame) -> tuple[tuple[float, float], tuple[float, float]]:
    """x (mean speed) and y (crash rate) limits around the given models: every seed and every 95% interval with a 12%
    margin, never narrower than 1 m/s x 0.05; the crash-rate window never starts above 0 by more than the margin."""
    xs = np.concatenate([models["mean_speed"].to_numpy(float), stats["mean_speed_lo"].to_numpy(float),
                         stats["mean_speed_hi"].to_numpy(float)])
    lo_c, hi_c = clip_interval("crash_rate", stats["crash_rate_lo"].to_numpy(float),
                               stats["crash_rate_hi"].to_numpy(float))
    ys = np.concatenate([models["crash_rate"].to_numpy(float), lo_c, hi_c])
    lo_x, hi_x = float(np.nanmin(xs)), float(np.nanmax(xs))
    lo_y, hi_y = min(float(np.nanmin(ys)), 0.0), float(np.nanmax(ys))
    span_x, span_y = max(hi_x - lo_x, 1.0), max(hi_y - lo_y, 0.05)
    mid_x = (lo_x + hi_x) / 2
    return (mid_x - 0.62 * span_x, mid_x + 0.62 * span_x), (lo_y - 0.12 * span_y, lo_y + 1.12 * span_y)


def _baseline_rows(data: ResultsData, condition: str) -> list[tuple[str, pd.Series]]:
    out = []
    for policy in BASELINE_ORDER:
        b = data.baseline(policy, condition)
        if b is not None:
            out.append((policy, b))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# F1: trade-off map
# ---------------------------------------------------------------------------------------------------------------------
def fig_tradeoff(data: ResultsData, condition: str = "main") -> list[Figure]:
    """Mean speed vs crash rate on the test condition: every trained model, the mean over seeds with its 95% interval in
    both directions, the scripted baselines and the regions of the ``TARGET_PERFORMANCE`` levels."""
    pm = data.models(condition=condition)
    pm = pm[(pm["role"] == "main") | ((pm["role"] == "supplementary") & pm["train_reward"].map(is_supplementary_reward))]
    if pm.empty:
        log.info("F1: no test results on %r, skipped", condition)
        return []
    stats = seed_stats(pm)
    algos = [a for a in ALGORITHMS if a in set(stats["algorithm"])]
    _note_algorithms("F1", algos)
    baselines = _baseline_rows(data, condition)

    # (a) overview of every policy; then one zoom per algorithm on its main-grid models (the four rewards of one
    # algorithm differ by far less than the two algorithms, so a common zoom merges them into one cluster)
    zoom_algos = [a for a in algos if ((stats["algorithm"] == a) & (stats["role"] == "main")).any()]
    n_zoom = len(zoom_algos)
    fig, axes = plt.subplots(1, 1 + n_zoom, figsize=(FULL_WIDTH, 2.55), squeeze=False,
                             gridspec_kw={"wspace": 0.3, "width_ratios": [1.25] + [1.0] * n_zoom})
    ax_all, zoom_axes = axes[0, 0], list(axes[0, 1:])
    model_x = pm["mean_speed"].to_numpy(float)
    xs = np.concatenate([model_x, [b["mean_speed"] for _, b in baselines]])
    for ax in [ax_all] + zoom_axes:
        zoomed = ax is not ax_all
        _shade_targets(ax, label=not zoomed)
        for policy, b in baselines:
            color, marker = BASELINE_STYLE[policy]
            ax.plot(b["mean_speed"], b["crash_rate"], marker=marker, color=color, ms=6.5, ls="none", zorder=3)
        for _, s in stats.iterrows():
            supp = s["role"] == "supplementary"
            color, marker = reward_color(s["train_reward"]), algo_marker(s["algorithm"])
            seeds = pm[(pm["algorithm"] == s["algorithm"]) & (pm["train_reward"] == s["train_reward"])
                       & (pm["variant"] == s["variant"])]
            ax.plot(seeds["mean_speed"], seeds["crash_rate"], marker, color=color, ms=3, alpha=SEED_ALPHA, ls="none",
                    mfc="white" if supp else color, zorder=2)
            _dot_ci(ax, s["mean_speed"], s["crash_rate"], _ci_err(s, "mean_speed"), _ci_err(s, "crash_rate"),
                    color, marker, supplementary=supp, size=6.5 if zoomed else 5)

    ax_all.set_xlim(math.floor(np.nanmin(xs)) - 0.5, math.ceil(np.nanmax(xs)) + 0.5)
    ax_all.set_ylim(-0.04, 1.04)
    zoom_boxes = []
    for k, (algo, ax) in enumerate(zip(zoom_algos, zoom_axes)):
        letter = "bcdefg"[k]
        zoom_x, zoom_y = _zoom_window(pm[(pm["algorithm"] == algo) & (pm["role"] == "main")],
                                      stats[(stats["algorithm"] == algo) & (stats["role"] == "main")])
        ax.set_xlim(*zoom_x)
        ax.set_ylim(*zoom_y)
        zoom_boxes.append((zoom_x, zoom_y))
        ax.set_title(f"{algo_label(algo)} (zoom)", fontsize=8.5, pad=4)
        ax_all.add_patch(Rectangle((zoom_x[0], zoom_y[0]), zoom_x[1] - zoom_x[0], zoom_y[1] - zoom_y[0], fill=False,
                                   ec="#555555", lw=0.8, ls=(0, (2, 1.5)), zorder=5))
        ax_all.annotate(f"({letter})", (zoom_x[1], zoom_y[1]), xytext=(0, 2), textcoords="offset points",
                        fontsize=7, color=MUTED_TEXT, ha="right", va="bottom", zorder=6)
        panel_letter(ax, letter)

    for ax in [ax_all] + zoom_axes:
        ax.set_xlabel("mean speed [m/s]")
    ax_all.set_ylabel("crash rate")
    panel_letter(ax_all, "a")

    avoid_all = np.array([[b["mean_speed"], b["crash_rate"]] for _, b in baselines]
                         + list(zip(stats["mean_speed"], stats["crash_rate"])))
    free = []
    for policy, b in baselines:
        x, y = float(b["mean_speed"]), float(b["crash_rate"])
        box = next((z for z in zoom_boxes if z[0][0] <= x <= z[0][1] and z[1][0] <= y <= z[1][1]), None)
        if box is None:
            free.append(PointLabel(x, y, policy, MUTED_TEXT))
        else:  # inside a zoom window: label above the dashed box, left-aligned (the window letter is on the right)
            ax_all.annotate(policy, (box[0][0], box[1][1]), xytext=(0, 2), textcoords="offset points", fontsize=7,
                            color=MUTED_TEXT, ha="left", va="bottom", zorder=6)
    place_labels(ax_all, free, avoid=avoid_all)
    # The trained models sit too close together for direct labels (and the layout changes when DDQN arrives): a key
    # above the panels names the rewards (colour) and algorithms (marker); the baselines are labelled directly in (a).
    rewards = _sorted_rewards(stats["train_reward"])
    handles = [Line2D([], [], marker="o", color=reward_color(r), ls="none", ms=5.5,
                      mfc="white" if is_supplementary_reward(r) else reward_color(r),
                      label=r + (" (supp.)" if is_supplementary_reward(r) else "")) for r in rewards]
    for algo in algos:
        n = int(stats.loc[(stats["algorithm"] == algo) & (stats["role"] == "main"), "mean_speed_n"].max())
        handles.append(Line2D([], [], marker=algo_marker(algo), color="#333333", ls="none", ms=5.5,
                              label=f"{algo_label(algo)} mean, 95% CI ({n} seeds)"))
    handles.append(Line2D([], [], marker="o", color="#333333", alpha=SEED_ALPHA, ls="none", ms=3, label="one seed"))
    handles.append(Patch(facecolor=TARGET_FILL, alpha=0.8, label="target levels"))
    top_legend(fig, handles, ncol=min(len(handles), 5))

    zooms = "; ".join(f"({'bcdefg'[k]}) zoom on the {algo_label(a)} main-grid models"
                      for k, a in enumerate(zoom_algos))
    caption = (f"Speed--safety trade-off on the test condition \\code{{{condition}}} "
               f"({int(pm['n_episodes'].iloc[0])} test episodes per model). (a) all policies, dashed boxes: the "
               f"zoomed windows; {zooms} (axis ranges differ between the panels). Colour = training reward, marker = "
               "algorithm; small points are single "
               "training seeds, large points the mean over seeds with 95\\% Student-$t$ intervals in both directions; "
               "open markers are the supplementary \\code{speed} preset. Grey markers are the scripted baselines. "
               "Shaded: regions of the pre-registered target levels (crash rate and mean speed bounds; the targets "
               "themselves are evaluated on the validation seeds). " + CLIP_NOTE)
    return [Figure("f1_tradeoff", fig, caption)]


# ---------------------------------------------------------------------------------------------------------------------
# F2: learning curves
# ---------------------------------------------------------------------------------------------------------------------
CURVE_PANELS = [
    ("return_own", "return gain over\nslower baseline"),
    ("mean_speed", "mean speed [m/s]"),
    ("crash_rate", "crash rate"),
    ("lane_changes", "lane changes per episode"),
]
GAIN_REFERENCE = "slower"  # F2(a): return minus this baseline's return under the same preset, on the same seeds


def _val_baseline_rows(data: ResultsData) -> list[tuple[str, pd.Series]]:
    """Scripted baselines on VAL_SEEDS (the seeds of the validation curves), in ``BASELINE_ORDER``."""
    return [(p, b) for p in BASELINE_ORDER if (b := data.val_baseline(p)) is not None]


def _baseline_lines(ax, rows: list[tuple[str, pd.Series]], metric: str, labels: bool = True,
                    in_view_only: bool = False) -> None:
    """Scripted baselines as dashed horizontal lines, labelled at the right edge (labels spread apart). With
    ``in_view_only`` only the baselines inside the current y range are drawn and the range is kept (a panel scaled to
    its own data is not stretched to a far-away baseline)."""
    rows = [(p, float(b[metric])) for p, b in rows if finite(b.get(metric))]
    lo, hi = ax.get_ylim()
    if in_view_only:
        rows = [(p, v) for p, v in rows if lo <= v <= hi]
    if not rows:
        return
    for policy, value in rows:
        ax.axhline(value, color=BASELINE_STYLE[policy][0], lw=0.8, ls=(0, (3, 2)), zorder=1)
    if in_view_only:
        ax.set_ylim(lo, hi)
    if not labels:
        return
    lo, hi = ax.get_ylim()
    ys = spread_1d([v for _, v in rows], 0.075 * (hi - lo))
    for (policy, _), y in zip(rows, ys):
        ax.text(1.01, y, policy, transform=ax.get_yaxis_transform(), fontsize=6.8, color=MUTED_TEXT, va="center",
                ha="left")


SHARED_CURVE_AXES = {"crash_rate", "lane_changes"}  # F2 rows with one y axis for both algorithms (same scale anyway)


def fig_learning_curves(data: ResultsData) -> list[Figure]:
    """Validation curves of the main grid: mean and 95% interval over seeds per validation point. One row per metric,
    one column per algorithm (four reward curves per panel: with both algorithms in one panel their bands cover each
    other). Crash rate and lane changes share the y axis across columns; return and speed are scaled per column."""
    algos = data.algorithms("main")
    series = [(a, r) for a in algos for r in _sorted_rewards(data.rewards(a)) if data.val_logs(a, r)]
    if not series:
        log.info("F2: no validation logs of the main grid, skipped")
        return []
    _note_algorithms("F2", algos)
    algos = [a for a in algos if any(sa == a for sa, _ in series)]
    baselines = _val_baseline_rows(data)
    reference = dict(baselines).get(GAIN_REFERENCE)
    if reference is None:
        log.info("F2: no %s baseline on the validation seeds, skipped", GAIN_REFERENCE)
        return []
    n_rows, n_cols = len(CURVE_PANELS), len(algos)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(FULL_WIDTH, 1.62 * n_rows + 0.3), sharex=True, squeeze=False,
                             gridspec_kw={"hspace": 0.3, "wspace": 0.5})
    for i, (metric, _) in enumerate(CURVE_PANELS):
        if metric in SHARED_CURVE_AXES:
            for ax in axes[i, 1:]:
                ax.sharey(axes[i, 0])
    n_seeds, plateau_seen = set(), False
    for algo, reward in series:
        j = algos.index(algo)
        color = reward_color(reward)
        for i, (metric, _) in enumerate(CURVE_PANELS):
            ax = axes[i, j]
            c = data.curve(algo, reward, metric)
            # row 1: gain over the reference baseline under the SAME preset and the same (validation) seeds
            shift = float(reference[return_column(reward)]) if metric == "return_own" else 0.0
            x = c["env_step_mean"].to_numpy(float) / 1e3
            y = c["mean"].to_numpy(float) - shift
            ax.plot(x, y, color=color, lw=1.3, zorder=3)
            _band(ax, x, c, metric, color, shift)
            n_seeds.add(int(c["n_seeds"].max()))
            if metric == "return_own":
                plateau = data.plateaus(algo, reward)["env_step"]
                if plateau.notna().any():
                    xp = plateau.mean() / 1e3
                    ax.plot(xp, np.interp(xp, x, y), marker="v", color=color, mec="white", mew=0.6, ms=6.5,
                            ls="none", zorder=5)
                    plateau_seen = True
    letters = iter("abcdefghijklmnop")
    for i, (metric, label) in enumerate(CURVE_PANELS):
        for j, algo in enumerate(algos):
            ax = axes[i, j]
            panel_letter(ax, next(letters))
            if i == 0:
                ax.set_title(algo_label(algo), fontsize=9, pad=8)
            if j == 0 or metric not in SHARED_CURVE_AXES:
                ax.set_ylabel(label)
            if metric in SHARED_CURVE_AXES and j > 0:
                ax.tick_params(labelleft=False)
            if metric == "crash_rate":
                ax.set_ylim(-0.03, 1.03)
            if metric == "mean_speed":  # scaled per algorithm: only the baselines inside the range of its curves
                _baseline_lines(ax, baselines, metric, in_view_only=True)
            elif metric == "crash_rate":
                _baseline_lines(ax, baselines, metric, labels=j == n_cols - 1)
            elif metric == "return_own":
                ax.axhline(0.0, color=BASELINE_STYLE[GAIN_REFERENCE][0], lw=0.8, ls=(0, (3, 2)), zorder=1)
                ax.text(1.01, 0.0, GAIN_REFERENCE, transform=ax.get_yaxis_transform(), fontsize=6.8,
                        color=MUTED_TEXT, va="center", ha="left")
    for ax in axes[-1]:
        ax.set_xlabel(STEP_LABEL)
    axes[0, 0].set_xlim(left=0)

    handles = [Line2D([], [], color=reward_color(r), lw=2, label=r) for r in _sorted_rewards({r for _, r in series})]
    if plateau_seen:
        handles.append(Line2D([], [], marker="v", color="#333333", ls="none", ms=6, label="plateau (mean over seeds)"))
    handles.append(Line2D([], [], color="#7f7f7f", lw=0.8, ls=(0, (3, 2)), label="baseline"))
    top_legend(fig, handles, gap_in=0.42)
    n_val = int(reference["n_episodes"])
    cols = " and ".join(f"{algo_label(a)} ({'left' if k == 0 else 'right'})" for k, a in enumerate(algos)) \
        if n_cols == 2 else ", ".join(algo_label(a) for a in algos)
    rows_txt = "; ".join(f"row {k + 1}: {name}" for k, name in enumerate([
        f"return gain over the \\code{{{GAIN_REFERENCE}}} baseline (the return under the reward the model was trained "
        f"with minus the return of \\code{{{GAIN_REFERENCE}}} under the same reward on the same seeds, so all presets "
        "share one scale; 0 = as good as always braking)", "mean speed", "crash rate", "lane changes per episode"]))
    caption = (f"Learning curves of the main grid, {cols}; curves and baselines are on the validation seeds ({n_val} "
               "episodes per point, every 12{,}000 env steps). Mean over "
               f"{', '.join(str(n) for n in sorted(n_seeds))} training seeds with 95\\% Student-$t$ band. {rows_txt}. "
               "Crash rate and lane changes share the y axis across the columns; return and speed are scaled per "
               "column. Triangles: mean step of the pre-registered plateau of the return (\\code{steps\\_to\\_plateau}). "
               "Dashed grey lines: scripted baselines (in the speed row only those inside the range of the curves). "
               + CLIP_NOTE)
    return [Figure("f2_learning_curves", fig, caption)]


# ---------------------------------------------------------------------------------------------------------------------
# F3: action distribution
# ---------------------------------------------------------------------------------------------------------------------
def _luminance(hex_color: str) -> float:
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def fig_actions(data: ResultsData, condition: str = "main") -> list[Figure]:
    """Share of each meta-action per model group (mean over seeds of the per-model shares) and per baseline."""
    pm = data.models(condition=condition)
    pm = pm[(pm["role"] == "main") | ((pm["role"] == "supplementary") & pm["train_reward"].map(is_supplementary_reward))]
    if pm.empty:
        log.info("F3: no test results on %r, skipped", condition)
        return []
    stats = seed_stats(pm)
    algos = [a for a in ALGORITHMS if a in set(stats["algorithm"])]
    _note_algorithms("F3", algos)
    rows = []  # (label, shares, colour of the reward swatch or None, group)
    for algo in algos:
        sub = stats[stats["algorithm"] == algo]
        for role in ("main", "supplementary"):
            for reward in _sorted_rewards(sub.loc[sub["role"] == role, "train_reward"]):
                s = sub[(sub["role"] == role) & (sub["train_reward"] == reward)].iloc[0]
                label = f"{algo_label(algo)} {reward}" + (" (supp.)" if role == "supplementary" else "")
                rows.append((label, {a: s[f"share_{a}"] for a in ACTION_ORDER}, reward_color(reward), algo))
    for policy, b in _baseline_rows(data, condition):
        rows.append((f"baseline {policy}", {a: b[f"share_{a}"] for a in ACTION_ORDER}, None, "baselines"))

    y, ys, prev = 0.0, [], None
    for _, _, _, group in rows:
        if prev is not None and group != prev:
            y += 0.45  # gap between groups
        ys.append(y)
        y += 1.0
        prev = group
    fig, ax = plt.subplots(figsize=(FULL_WIDTH, 0.22 * len(rows) + 0.75))
    for (label, shares, swatch, _), yy in zip(rows, ys):
        left = 0.0
        for action in ACTION_ORDER:
            w = float(shares[action]) if finite(shares[action]) else 0.0
            color = ACTION_COLORS[action]
            ax.barh(yy, w, left=left, height=0.78, color=color, edgecolor="white", linewidth=0.8)
            if w >= 0.06:
                ax.text(left + w / 2, yy, f"{100 * w:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if _luminance(color) < 0.55 else "#222222")
            left += w
        if swatch:
            ax.plot(-0.012, yy, "s", color=swatch, ms=5, clip_on=False, transform=ax.get_yaxis_transform())
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0, pad=10)
    ax.set_ylim(ys[-1] + 0.6, -0.6)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}"))
    ax.set_xlabel("share of actions [%]")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    handles = [Patch(facecolor=ACTION_COLORS[a], label=ACTION_LABELS[a]) for a in ACTION_ORDER]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles), fontsize=7.5,
              handlelength=1.2, columnspacing=1.2)
    caption = (f"Share of the five meta-actions on the test condition \\code{{{condition}}}: mean over training seeds of "
               "each model's action shares (numbers in \\%, shown for shares of at least 6\\%), the supplementary "
               "\\code{speed} preset and the scripted baselines.")
    return [Figure("f3_actions", fig, caption)]


# ---------------------------------------------------------------------------------------------------------------------
# F4: traffic density
# ---------------------------------------------------------------------------------------------------------------------
DENSITY_CONDITIONS = ["low", "main", "high"]


def fig_density(data: ResultsData) -> list[Figure]:
    """Mean speed and crash rate of the main grid on the low / medium / high density test conditions."""
    pm = data.models(role="main")
    pm = pm[pm["condition"].isin(DENSITY_CONDITIONS)]
    if pm.empty:
        log.info("F4: no main-grid test results, skipped")
        return []
    stats = seed_stats(pm)
    algos = [a for a in ALGORITHMS if a in set(stats["algorithm"])]
    _note_algorithms("F4", algos)
    xpos = {c: i for i, c in enumerate(DENSITY_CONDITIONS)}
    metrics = (("mean_speed", "mean speed [m/s]"), ("crash_rate", "crash rate"))
    # one row per metric, one column per algorithm; the y axis is shared within a row, so the columns compare directly
    fig, axes = plt.subplots(len(metrics), len(algos), figsize=(FULL_WIDTH, 4.3), squeeze=False, sharex=True,
                             sharey="row", gridspec_kw={"hspace": 0.16, "wspace": 0.1})
    baselines = _baseline_rows(data, "main")
    letters = iter("abcdefgh")
    for i, (metric, label) in enumerate(metrics):
        for j, algo in enumerate(algos):
            ax = axes[i, j]
            rewards = _sorted_rewards(stats.loc[stats["algorithm"] == algo, "train_reward"])
            offsets = np.linspace(-0.15, 0.15, len(rewards)) if len(rewards) > 1 else np.zeros(1)
            for reward, off in zip(rewards, offsets):
                s = stats[(stats["algorithm"] == algo) & (stats["train_reward"] == reward)]
                s = s.set_index("condition").reindex([c for c in DENSITY_CONDITIONS if c in set(s["condition"])])
                x = np.array([xpos[c] for c in s.index]) + off
                color = reward_color(reward)
                ax.plot(x, s[metric], color=color, lw=0.9, alpha=0.7, zorder=2)
                for xi, (_, row) in zip(x, s.iterrows()):
                    _dot_ci(ax, xi, row[metric], None, _ci_err(row, metric), color, algo_marker(algo), size=5,
                            zorder=4)
            ends = []
            for policy, _ in baselines:
                vals = [data.baseline(policy, c) for c in DENSITY_CONDITIONS]
                xs = [xpos[c] for c, v in zip(DENSITY_CONDITIONS, vals) if v is not None]
                yv = [float(v[metric]) for v in vals if v is not None]
                color, marker = BASELINE_STYLE[policy]
                ax.plot(xs, yv, color=color, lw=0.7, ls=(0, (3, 2)), marker=marker, ms=3.5, alpha=0.55, zorder=1)
                ends.append((policy, yv[-1]))
            if metric == "crash_rate":
                ax.set_ylim(-0.03, 1.03)
            ax.set_xticks(range(len(DENSITY_CONDITIONS)), [CONDITION_LABELS[c] for c in DENSITY_CONDITIONS])
            ax.set_xlim(-0.5, len(DENSITY_CONDITIONS) - 0.5)
            ax.grid(axis="x", visible=False)
            if i == 0:
                ax.set_title(algo_label(algo), fontsize=9, pad=8)
            if j == 0:
                ax.set_ylabel(label)
            if i == len(metrics) - 1:
                ax.set_xlabel("traffic density (test)")
            panel_letter(ax, next(letters))
            if j == len(algos) - 1:  # baseline names once per row, at the right edge
                lo, hi = ax.get_ylim()
                for (policy, _), yy in zip(ends, spread_1d([v for _, v in ends], 0.07 * (hi - lo))):
                    ax.text(1.01, yy, policy, transform=ax.get_yaxis_transform(), fontsize=6.8, color=MUTED_TEXT,
                            va="center")
    handles = [Line2D([], [], color=reward_color(r), marker="o", lw=0.9, ms=4, label=r)
               for r in _sorted_rewards(stats["train_reward"])]
    handles += [Line2D([], [], color=BASELINE_STYLE[p][0], marker=BASELINE_STYLE[p][1], lw=0.7, ls=(0, (3, 2)), ms=4,
                       alpha=0.55, label=p) for p, _ in baselines]
    top_legend(fig, handles, gap_in=0.4)
    n = int(stats["mean_speed_n"].max())
    cols = (f" ({algo_label(algos[0])} left, {algo_label(algos[1])} right)" if len(algos) == 2 else "")
    caption = ("Generalisation to unseen traffic densities: mean speed (top) and crash rate (bottom) of the main-grid "
               f"models{cols}, trained on the medium density and tested on the low, medium and high density "
               f"conditions; mean over {n} training seeds with 95\\% Student-$t$ intervals, the y axis shared within "
               "a row. Grey dashed lines: scripted baselines (100 test episodes each). " + CLIP_NOTE)
    return [Figure("f4_density", fig, caption)]


# ---------------------------------------------------------------------------------------------------------------------
# F5: hyper-parameter sensitivity
# ---------------------------------------------------------------------------------------------------------------------
PARAM_LABELS = {"lr": r"learning rate $\alpha$", "clip_range": r"clip range $\epsilon$",
                "eps_decay_fraction": r"$\varepsilon$-decay fraction"}
SENS_METRICS = [(f"return_{SENSITIVITY_REWARD}", f"return ({SENSITIVITY_REWARD})"), ("mean_speed", "mean speed [m/s]")]


def _compact(value: float) -> str:
    """Short tick text: ``1.7e-4`` instead of ``0.000167`` (three such values in one narrow panel overlap)."""
    if value == 0 or 1e-2 <= abs(value) < 1e4:
        return f"{value:.3g}"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}".replace("-", "−")  # real minus sign


def _grid_tick(mode: str, grid_value: float, value: float) -> str:
    if mode == "factor":
        if math.isclose(grid_value, 1.0):
            return f"{_compact(value)}\n(base)"
        frac = "1/3" if math.isclose(grid_value, 1 / 3) else f"{grid_value:g}"
        return f"{_compact(value)}\n($\\times${frac})"
    if math.isclose(grid_value, 0.0, abs_tol=1e-12):
        return f"{value:g}\n(base)"
    return f"{value:g}\n(${grid_value:+g}$)"  # mathtext: a real minus sign


def sensitivity_points(data: ResultsData) -> list[dict[str, Any]]:
    """One record per (algorithm, parameter, grid value): the per-model rows on the test condition ``main`` (the base
    value is the main-grid run of ``SENSITIVITY_REWARD`` on ``SENSITIVITY_SEEDS``, as in ``check_sensitivity_run``)."""
    runs = expand_sensitivity_grid()
    points = []
    for algo in ALGORITHMS:
        if data.models(role="sensitivity", algorithm=algo).empty:
            continue
        cfg = CONFIG_CLASSES[algo]()
        for param, spec in SENSITIVITY_GRID[algo].items():
            for grid_value in spec["values"]:
                match = [r for r in runs if r.algo == algo and r.param == param and math.isclose(r.grid_value, grid_value)]
                if match:
                    rows = data.models(role="sensitivity", condition="main", algorithm=algo, variant=match[0].variant)
                    value, variant = float(match[0].overrides[param]), match[0].variant
                else:  # the neutral grid value: the base point
                    rows = data.models(role="main", condition="main", algorithm=algo, train_reward=SENSITIVITY_REWARD,
                                       train_seed=list(SENSITIVITY_SEEDS))
                    value, variant = float(getattr(cfg, param)), MAIN_VARIANT
                points.append({"algo": algo, "param": param, "mode": spec["mode"], "grid_value": float(grid_value),
                               "value": value, "variant": variant, "base": variant == MAIN_VARIANT, "rows": rows})
    return points


def fig_sensitivity(data: ResultsData) -> list[Figure]:
    """Two one-row figures: the return under ``SENSITIVITY_REWARD`` (results chapter, ``f5_sensitivity``) and the mean
    speed (appendix, ``f5b_sensitivity_speed``); one panel per (algorithm, varied parameter), side by side."""
    points = sensitivity_points(data)
    if not points:
        log.info("F5: no sensitivity runs, skipped")
        return []
    columns = list(dict.fromkeys((p["algo"], p["param"]) for p in points))
    _note_algorithms("F5", list(dict.fromkeys(a for a, _ in columns)))
    out = []
    for (metric, ylabel), name in zip(SENS_METRICS, ("f5_sensitivity", "f5b_sensitivity_speed")):
        fig, n_seeds = _sensitivity_row(points, columns, metric, ylabel)
        what = (f"return under the \\code{{{SENSITIVITY_REWARD}}} preset" if metric.startswith("return_")
                else "mean speed")
        caption = (f"Hyper-parameter sensitivity, {what} (reward \\code{{{SENSITIVITY_REWARD}}}, test condition "
                   f"\\code{{main}}, seeds {SENSITIVITY_SEEDS[0]}--{SENSITIVITY_SEEDS[-1]}), one parameter varied at a "
                   f"time. Large points: mean over {', '.join(str(n) for n in sorted(n_seeds))} seeds with 95\\% "
                   "Student-$t$ interval; small points: single seeds. The shaded band and dashed line are the base value "
                   "(the main-grid runs with the same seeds), which is not re-run.")
        out.append(Figure(name, fig, caption))
    return out


def _sensitivity_row(points, columns, metric: str, ylabel: str):
    fig, axes = plt.subplots(1, len(columns), figsize=(FULL_WIDTH, 1.95), sharey=True, squeeze=False,
                             gridspec_kw={"wspace": 0.12})
    color = reward_color(SENSITIVITY_REWARD)
    n_seeds = set()
    for j, (algo, param) in enumerate(columns):
        ax = axes[0, j]
        pts = sorted([p for p in points if (p["algo"], p["param"]) == (algo, param)], key=lambda p: p["grid_value"])
        for k, p in enumerate(pts):
            rows = p["rows"]
            if rows.empty:
                continue
            s = seed_stats(rows).iloc[0]
            n_seeds.add(int(s[f"{metric}_n"]))
            if p["base"] and finite(s[f"{metric}_lo"]):
                lo, hi = clip_interval(metric, s[f"{metric}_lo"], s[f"{metric}_hi"])
                ax.axhspan(lo, hi, color=color, alpha=0.14, lw=0, zorder=0)
                ax.axhline(s[metric], color=color, lw=0.8, ls=(0, (3, 2)), zorder=1)
            jitter = np.linspace(-0.09, 0.09, len(rows)) if len(rows) > 1 else np.zeros(1)
            ax.plot(k + 0.22 + jitter, rows[metric], algo_marker(algo), color=color, alpha=SEED_ALPHA, ms=3,
                    ls="none", zorder=2)
            _dot_ci(ax, k, s[metric], None, _ci_err(s, metric), color, algo_marker(algo), size=6, zorder=4)
        ax.set_xticks(range(len(pts)), [_grid_tick(p["mode"], p["grid_value"], p["value"]) for p in pts])
        ax.set_xlim(-0.5, len(pts) - 0.5)
        ax.grid(axis="x", visible=False)
        # Two lines: with four panels in one row, "Double DQN: <parameter>" on one line overlaps the next panel's label
        ax.set_xlabel(f"{algo_label(algo)}:\n{PARAM_LABELS.get(param, param)}")
        if j == 0:
            ax.set_ylabel(ylabel)
        panel_letter(ax, "abcdefgh"[j])
    return fig, n_seeds


# ---------------------------------------------------------------------------------------------------------------------
# F6: supplementary experiments
# ---------------------------------------------------------------------------------------------------------------------
SUPP_LABELS = {
    "ppo-kl": "PPO-KL",
    "a2c-std": "A2C (standard)",
    "a2c": "A2C-like, 1 step / rollout",
    "ent01": "entropy coef. 0.1",  # plain text: a mathtext label loses the font fallback (en dash)
    "speed": "speed reward",
}
UNDERTRAINED = {"a2c"}  # documented negative result (common.train_config.SUPPLEMENTARY_RUNS): 150 gradient steps per run


def supplementary_rows(data: ResultsData, condition: str = "main") -> list[dict[str, Any]]:
    """Rows of the supplementary comparison, grouped by their base point (registry ``SUPPLEMENTARY_RUNS``): first the
    main-grid run of the same algorithm, reward (``SUPPLEMENTARY_BASE_REWARD`` for a supplementary preset) and seeds,
    then every supplementary variant with that base. Only rows with test results are kept."""
    groups: dict[tuple, list[tuple[str, str, str]]] = {}
    for name, spec in SUPPLEMENTARY_RUNS.items():
        for reward in spec.rewards:
            base_reward = SUPPLEMENTARY_BASE_REWARD if is_supplementary_reward(reward) else reward
            groups.setdefault((spec.algo, base_reward, tuple(spec.seeds)), []).append((name, reward,
                                                                                      supplementary_variant(name)))
    out = []
    for gi, ((algo, base_reward, seeds), members) in enumerate(groups.items()):
        candidates = [(None, base_reward, MAIN_VARIANT)] + members
        for name, reward, variant in candidates:
            role = "main" if variant == MAIN_VARIANT else "supplementary"
            rows = data.models(role=role, condition=condition, algorithm=algo, train_reward=reward, variant=variant,
                               train_seed=list(seeds))
            if rows.empty:
                continue
            if name is None:
                label = f"{algo_label(algo)}-Clip {reward} (main)" if algo == "ppo" else f"{algo_label(algo)} {reward} (main)"
            else:
                label = SUPP_LABELS.get(name, variant)
                if name not in ("ppo-kl", "a2c", "a2c-std"):
                    label = f"{reward}: {label}" if not is_supplementary_reward(reward) else label
            out.append({"group": gi, "algo": algo, "reward": reward, "variant": variant, "name": name,
                        "label": label, "seeds": seeds, "rows": rows, "undertrained": name in UNDERTRAINED,
                        "supplementary": name is not None})
    # drop groups that hold only their base row (no supplementary run present); undertrained variants last in a group
    keep = {r["group"] for r in out if r["supplementary"]}
    out = [r for r in out if r["group"] in keep]
    return sorted(out, key=lambda r: (r["group"], r["supplementary"], r["undertrained"]))


def _seed_span(seeds: tuple[int, ...]) -> str:
    return f"{seeds[0]}--{seeds[-1]}" if list(seeds) == list(range(seeds[0], seeds[-1] + 1)) else ",".join(map(str, seeds))


def fig_supplementary(data: ResultsData) -> list[Figure]:
    rows = supplementary_rows(data)
    if not rows:
        log.info("F6: no supplementary runs, skipped")
        return []
    metrics = [(f"return_{SUPPLEMENTARY_BASE_REWARD}", f"return ({SUPPLEMENTARY_BASE_REWARD} preset)"),
               ("mean_speed", "mean speed [m/s]")]
    y, ys, prev = 0.0, [], None
    for r in rows:
        if prev is not None and r["group"] != prev:
            y += 0.6
        if r["undertrained"]:
            y += 0.7  # room for the printed mean and interval above the row
        ys.append(y)
        y += 1.0
        prev = r["group"]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 0.25 * len(rows) + 1.05), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    for ax, (metric, xlabel) in zip(axes, metrics):
        # x range from every row except the undertrained ones (their interval would compress the others)
        shown = []
        for r in rows:
            if not r["undertrained"]:
                s = seed_stats(r["rows"]).iloc[0]
                shown += list(r["rows"][metric]) + [s[metric]]
                if finite(s[f"{metric}_lo"]):
                    shown += list(clip_interval(metric, s[f"{metric}_lo"], s[f"{metric}_hi"]))
        lo_x, hi_x = float(np.nanmin(shown)), float(np.nanmax(shown))
        pad = 0.08 * max(hi_x - lo_x, 1e-9)
        ax.set_xlim(lo_x - pad, hi_x + pad)
        for r, yy in zip(rows, ys):
            s = seed_stats(r["rows"]).iloc[0]
            color = reward_color(r["reward"])
            jitter = np.linspace(-0.15, 0.15, len(r["rows"])) if len(r["rows"]) > 1 else np.zeros(1)
            ax.plot(r["rows"][metric], yy + 0.28 + jitter * 0.6, algo_marker(r["algo"]), color=color, ms=2.6,
                    alpha=SEED_ALPHA, ls="none", mfc="white" if r["supplementary"] else color, zorder=2)
            if r["undertrained"]:
                _clipped_interval_row(ax, s, metric, yy, color, algo_marker(r["algo"]))
            else:
                _dot_ci(ax, s[metric], yy, _ci_err(s, metric), None, color, algo_marker(r["algo"]),
                        supplementary=r["supplementary"], size=5.5)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
    labels = []
    for r in rows:
        tail = f" (n = {len(r['rows'])}, seeds {dash_span(r['seeds'])})"  # no mathtext: see SUPP_LABELS
        labels.append(r["label"] + (" [undertrained]" if r["undertrained"] else "") + tail)
    axes[0].set_yticks(ys, labels)
    axes[0].tick_params(axis="y", length=0)
    axes[0].set_ylim(ys[-1] + 0.7, -0.7)
    for yy, r in zip(ys, rows):
        if r["undertrained"]:
            for ax in axes:
                ax.axhspan(yy - 1.0, yy + 0.5, color="#f2f2f2", zorder=0, lw=0)
    panel_letter(axes[0], "a")
    panel_letter(axes[1], "b")
    top_legend(fig, [Line2D([], [], marker="o", color="#333333", ls="none", ms=5, label="main grid (reference)"),
                     Line2D([], [], marker="o", color="#333333", mfc="white", ls="none", ms=5,
                            label="supplementary variant"),
                     Line2D([], [], marker="o", color="#333333", alpha=SEED_ALPHA, ls="none", ms=3, label="one seed")])
    caption = ("Supplementary experiments on the test condition \\code{main} (outside the \\ddqn{} vs \\ppo{} "
               "comparison): (a) return under the \\code{balanced} preset (recomputed from the episode components for "
               "every model) and (b) mean speed; filled markers: main-grid runs with the same seeds (reference), open "
               "markers: supplementary variants; mean over seeds with 95\\% Student-$t$ interval, small points: single "
               "seeds. The A2C-like variant makes only one full-batch gradient step per 2{,}000-step rollout and is "
               "undertrained (grey row): the axes show the range of the other rows, its interval runs past the edges "
               "(arrows) and its mean and interval are printed. " + CLIP_NOTE)
    return [Figure("f6_supplementary", fig, caption)]


def _fmt_signed(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace("-", "−")  # real minus sign (font fallback, see style.apply_style)


def _clipped_interval_row(ax, s: pd.Series, metric: str, y: float, color: str, marker: str) -> None:
    """A row whose interval may leave the axis range: the visible part dashed, an arrow at every edge it crosses, the
    mean (at the edge if outside) and ``mean [low, high]`` printed under it."""
    a, b = ax.get_xlim()
    m = float(s[metric])
    lo, hi = (clip_interval(metric, float(s[f"{metric}_lo"]), float(s[f"{metric}_hi"]))
              if finite(s[f"{metric}_lo"]) else (m, m))
    ax.plot([max(lo, a), min(hi, b)], [y, y], color=color, lw=1.1, ls=(0, (2, 1.5)), zorder=3)
    span = b - a
    for edge, inside, crosses in ((a, a + 0.06 * span, lo < a), (b, b - 0.06 * span, hi > b)):
        if crosses:
            ax.annotate("", xy=(edge, y), xytext=(inside, y), annotation_clip=False, zorder=4,
                        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.1, "mutation_scale": 7})
    ax.plot(min(max(m, a), b), y, marker=marker, color=color, mfc="white", mew=1.2, ms=5.5, ls="none", zorder=4,
            clip_on=False)
    # right-aligned before the arrow head: the centre of the row above can hold a marker (A2C standard in F6)
    ax.annotate(f"{_fmt_signed(m)} [{_fmt_signed(lo)}, {_fmt_signed(hi)}]", (b - 0.08 * span, y), xytext=(0, 2.5),
                textcoords="offset points", ha="right", va="bottom", fontsize=6.3, color=MUTED_TEXT, zorder=5)


# ---------------------------------------------------------------------------------------------------------------------
# F7: training diagnostics
# ---------------------------------------------------------------------------------------------------------------------
DIAGNOSTICS = {
    "ppo": [("entropy", "policy entropy [nats]"), ("kl_after_update", r"KL$(\pi_{\mathrm{old}}\,\|\,\pi_{\mathrm{new}})$"),
            ("clip_fraction", "clip fraction"), ("explained_variance", "explained variance")],
    "ddqn": [("td_loss", "mean squared TD error"), ("q_mean", r"mean $Q(s,a)$"), ("epsilon", r"$\varepsilon$"),
             ("grad_norm", "gradient norm")],
}
DIAG_BIN = 6_000  # env steps per bin: 3 PPO rollouts, 60 DDQN log rows; same x resolution for both algorithms


def binned_curve(logs: dict[int, pd.DataFrame], metric: str, bin_steps: int = DIAG_BIN) -> pd.DataFrame:
    """Per seed, the mean of ``metric`` over update-log rows in consecutive bins of ``bin_steps`` env steps; then the
    mean and 95% t-interval over seeds per bin (``common.aggregate.learning_curve_table`` with the bin as index)."""
    from common.aggregate import learning_curve_table

    per_seed = []
    for df in logs.values():
        if metric not in df or df[metric].isna().all():
            continue
        b = ((df["env_step"] - 1) // bin_steps).astype(int)
        g = df.assign(val_idx=b).groupby("val_idx", as_index=False).agg(env_step=("env_step", "max"),
                                                                       value=(metric, "mean"))
        per_seed.append(g.rename(columns={"value": metric}))
    return learning_curve_table(per_seed, metric) if per_seed else pd.DataFrame()


def fig_diagnostics(data: ResultsData) -> list[Figure]:
    out = []
    for algo in data.algorithms("main"):
        panels = DIAGNOSTICS.get(algo)
        rewards = [r for r in _sorted_rewards(data.rewards(algo)) if data.update_logs(algo, r)]
        if not panels or not rewards:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(FULL_WIDTH, 3.9), sharex=True,
                                 gridspec_kw={"hspace": 0.18, "wspace": 0.3})
        axes = axes.ravel()
        n_seeds = set()
        for reward in rewards:
            logs = data.update_logs(algo, reward)
            for ax, (metric, _) in zip(axes, panels):
                c = binned_curve(logs, metric)
                if c.empty:
                    continue
                x = c["env_step_mean"].to_numpy(float) / 1e3
                color = reward_color(reward)
                # one algorithm per figure, so the line style carries no information: solid, like the legend
                ax.plot(x, c["mean"], color=color, ls="-", lw=1.1, zorder=3)
                _band(ax, x, c, metric, color)
                n_seeds.add(int(c["n_seeds"].max()))
        for i, (ax, (metric, label)) in enumerate(zip(axes, panels)):
            ax.set_ylabel(label)
            panel_letter(ax, "abcd"[i])
            if metric == "entropy":
                ref = math.log(N_ACTIONS)
                ax.axhline(ref, color="#7f7f7f", lw=0.8, ls=(0, (3, 2)))
                ax.annotate(f"uniform policy, ln {N_ACTIONS}", (0.99, ref), xycoords=ax.get_yaxis_transform(),
                            xytext=(0, 2.5), textcoords="offset points", ha="right", va="bottom", fontsize=6.8,
                            color=MUTED_TEXT)
                ax.set_ylim(top=ref * 1.12)
        for ax in axes[2:]:
            ax.set_xlabel(STEP_LABEL)
        axes[0].set_xlim(left=0)
        handles = [Line2D([], [], color=reward_color(r), lw=2, label=r) for r in rewards]
        top_legend(fig, handles)
        bin_tex = f"{DIAG_BIN:,}".replace(",", "{,}")
        caption = (f"{algo_label(algo)} training diagnostics of the main grid from \\code{{update\\_log.csv}}, "
                   f"averaged per seed over bins of {bin_tex} env steps, then mean over "
                   f"{', '.join(str(n) for n in sorted(n_seeds))} seeds with 95\\% Student-$t$ band.")
        if algo == "ppo":
            caption += (" (a) policy entropy (dashed: uniform policy over the five actions); (b) exact mean KL "
                        "divergence between the policies before and after each update; (c) fraction of clipped "
                        "probability ratios; (d) explained variance of the critic.")
        caption += " " + CLIP_NOTE
        out.append(Figure(f"f7_diagnostics_{algo}", fig, caption))
    if not out:
        log.info("F7: no update logs, skipped")
    return out


FIGURES = {
    "F1": fig_tradeoff,
    "F2": fig_learning_curves,
    "F3": fig_actions,
    "F4": fig_density,
    "F5": fig_sensitivity,
    "F6": fig_supplementary,
    "F7": fig_diagnostics,
}

# Values used in captions / tables that come from the frozen config, exported for the tables module.
TARGET_K = TARGET_CONSECUTIVE
MAIN_REWARDS = list(REWARDS)
