"""The visual system shared by every figure: sizes, fonts, colours, markers and the save helper.

Encoding (fixed across all figures):
    colour        = reward preset (``REWARD_COLORS``; colour-blind safe on all pairs, checked with the dataviz validator)
    marker / line = algorithm (``ALGO_STYLE``: PPO solid line + circle, Double DQN dashed line + square)
    open marker   = supplementary run (outside the DDQN vs PPO comparison)
    greys         = scripted baselines (``BASELINE_STYLE``), labelled directly
    actions       = their own palette (``ACTION_COLORS``), used only in the action-share figure
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")  # files only, never a window (also in tests)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from common.config import REWARDS, SUPPLEMENTARY_REWARDS  # noqa: E402
from common.paths import ROOT  # noqa: E402

log = logging.getLogger("make_figures")

# Single-column A4 report with 2.5 cm margins: text width 16 cm = 6.3 in.
FULL_WIDTH = 6.3
HALF_WIDTH = 3.1

FIGURE_DIR = ROOT / "report" / "figures"  # vector PDFs for LaTeX (committed)
PREVIEW_DIR = ROOT / "results" / "_analysis" / "figures_preview"  # PNG previews (git-ignored)
GENERATED_DIR = ROOT / "report" / "generated"  # LaTeX table snippets and captions (committed)

# Reward presets: main grid first, then the supplementary presets, in the order of common.config.
REWARD_ORDER = [*REWARDS, *SUPPLEMENTARY_REWARDS]
REWARD_COLORS = {
    "default": "#0072B2",  # blue
    "efficiency": "#E69F00",  # orange
    "balanced": "#009E73",  # bluish green
    "safety": "#882255",  # wine
    "speed": "#56B4E9",  # sky blue (supplementary)
}
FALLBACK_COLOR = "#444444"  # a preset added later without a colour: visible, never confused with a baseline grey

ALGO_STYLE = {
    "ppo": {"marker": "o", "linestyle": "-", "label": "PPO"},
    "ddqn": {"marker": "s", "linestyle": "--", "label": "Double DQN"},
}
ALGO_TEX = {"ppo": r"\ppo{}", "ddqn": r"\ddqn{}"}  # report macros (report/preamble.tex)

BASELINE_ORDER = ["random", "idle", "slower", "faster"]
BASELINE_STYLE = {  # (colour, marker): neutral greys, distinct markers
    "random": ("#7f7f7f", "X"),
    "idle": ("#5a5a5a", "D"),
    "slower": ("#3a3a3a", "v"),
    "faster": ("#9a9a9a", "^"),
}

# Action shares: slow -> fast, then the lane changes.
ACTION_ORDER = ["SLOWER", "IDLE", "FASTER", "LANE_LEFT", "LANE_RIGHT"]
ACTION_COLORS = {
    "SLOWER": "#ec4647",
    "IDLE": "#c9a400",
    "FASTER": "#6a4ce2",
    "LANE_LEFT": "#ee7fac",
    "LANE_RIGHT": "#a0620a",
}

# Display names (Computer Modern has no underscore glyph: no "_" in any figure text).
ACTION_LABELS = {"SLOWER": "slower", "IDLE": "idle", "FASTER": "faster", "LANE_LEFT": "lane left",
                 "LANE_RIGHT": "lane right"}

TEXT_COLOR = "#222222"
MUTED_TEXT = "#666666"
GRID_COLOR = "#e3e3e3"
TARGET_FILL = "#d9d9d9"  # target regions of TARGET_PERFORMANCE (light, behind everything)

CONDITION_LABELS = {"low": "low", "main": "medium\n(training)", "high": "high"}


def reward_color(reward: str) -> str:
    return REWARD_COLORS.get(reward, FALLBACK_COLOR)


def algo_label(algo: str) -> str:
    return ALGO_STYLE.get(algo, {}).get("label", algo.upper())


def algo_marker(algo: str) -> str:
    return ALGO_STYLE.get(algo, {}).get("marker", "P")


def algo_linestyle(algo: str) -> str:
    return ALGO_STYLE.get(algo, {}).get("linestyle", ":")


def _serif_font() -> list[str]:
    """Computer Modern (the report uses Latin Modern) if matplotlib ships it, else a clean sans serif."""
    names = {f.name for f in font_manager.fontManager.ttflist}
    if "cmr10" in names:
        return ["cmr10"]
    return []


def apply_style() -> None:
    """rcParams of the visual system: 8-9 pt text, light grid, no top / right spines, embedded TrueType fonts."""
    serif = _serif_font()
    plt.rcParams.update({
        # cmr10 is OT1-encoded: it lacks the en dash, minus and multiplication sign, and draws "_", "<", ">" and "|" as
        # other glyphs. A family LIST makes matplotlib fall back per glyph to DejaVu Serif for the missing ones; figure
        # text never uses "_", "<", ">" or "|" (see ``tests/test_make_figures.py``).
        "font.family": serif + ["DejaVu Serif"] if serif else ["DejaVu Sans"],
        "font.serif": serif + ["DejaVu Serif"],
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,  # cmr10 has no minus glyph: draw minus signs with mathtext
        "axes.unicode_minus": False,
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.edgecolor": "#888888",
        "axes.labelcolor": TEXT_COLOR,
        "xtick.color": "#555555",
        "ytick.color": "#555555",
        "text.color": TEXT_COLOR,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID_COLOR,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "lines.linewidth": 1.4,
        "lines.markersize": 5,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "figure.dpi": 100,
    })


def panel_letter(ax, letter: str) -> None:
    """Panel tag ``(a)`` in the top-left corner, outside the plotting area (the caption refers to it)."""
    ax.text(-0.02, 1.02, f"({letter})", transform=ax.transAxes, ha="right", va="bottom", fontsize=9)


def save(fig, name: str, formats: Iterable[str], figure_dir: Path = FIGURE_DIR, preview_dir: Path = PREVIEW_DIR) -> list[Path]:
    """Write ``name.pdf`` to ``figure_dir`` (for LaTeX) and ``name.png`` to ``preview_dir`` (review only)."""
    paths = []
    for fmt in formats:
        out_dir = Path(figure_dir if fmt == "pdf" else preview_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{name}.{fmt}"
        fig.savefig(path, dpi=220 if fmt == "png" else None, metadata={"CreationDate": None} if fmt == "pdf" else None)
        paths.append(path)
    plt.close(fig)
    return paths
