"""Direct labels without overlaps: a greedy 2-D placer for point labels and a 1-D spreader for line-end labels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

# Candidate offsets in points (dx, dy, ha, va), tried in order: right, upper right, lower right, left, above, below.
_OFFSETS = [
    (7, 0, "left", "center"), (6, 7, "left", "bottom"), (6, -7, "left", "top"),
    (-7, 0, "right", "center"), (0, 8, "center", "bottom"), (0, -8, "center", "top"),
    (-6, 7, "right", "bottom"), (-6, -7, "right", "top"),
    (14, 12, "left", "bottom"), (14, -12, "left", "top"), (-14, 12, "right", "bottom"), (-14, -12, "right", "top"),
]


@dataclass
class PointLabel:
    x: float
    y: float
    text: str
    color: str = "#222222"
    fontsize: float = 7.5
    style: str = "normal"


def _overlaps(a, b, pad: float = 1.5) -> bool:
    return not (a.x1 + pad < b.x0 or b.x1 + pad < a.x0 or a.y1 + pad < b.y0 or b.y1 + pad < a.y0)


def place_labels(ax, labels: Sequence[PointLabel], avoid: Optional[np.ndarray] = None, marker_radius: float = 5.0) -> None:
    """Annotate every point with the first candidate offset whose text box overlaps neither an earlier label, a point
    in ``avoid`` (data coordinates, shape (n, 2)) nor leaves the axes; falls back to the first offset."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_box = ax.get_window_extent(renderer)
    placed = []
    pts = ax.transData.transform(avoid) if avoid is not None and len(avoid) else np.empty((0, 2))
    r = marker_radius * fig.dpi / 72.0
    for lab in sorted(labels, key=lambda l: (-l.y, l.x)):
        chosen = None
        for dx, dy, ha, va in _OFFSETS:
            ann = ax.annotate(lab.text, (lab.x, lab.y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                              fontsize=lab.fontsize, color=lab.color, fontstyle=lab.style, annotation_clip=False)
            box = ann.get_window_extent(renderer)
            inside = (box.x0 >= axes_box.x0 and box.x1 <= axes_box.x1 and box.y0 >= axes_box.y0 and box.y1 <= axes_box.y1)
            hits_point = any(box.x0 - r < px < box.x1 + r and box.y0 - r < py < box.y1 + r for px, py in pts)
            if inside and not hits_point and not any(_overlaps(box, p) for p in placed):
                chosen = ann
                placed.append(box)
                break
            ann.remove()
        if chosen is None:  # nothing free: first offset, so the label is at least present
            dx, dy, ha, va = _OFFSETS[0]
            ann = ax.annotate(lab.text, (lab.x, lab.y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                              fontsize=lab.fontsize, color=lab.color, fontstyle=lab.style, annotation_clip=False)
            placed.append(ann.get_window_extent(renderer))


def spread_1d(values: Sequence[float], min_gap: float, low: Optional[float] = None, high: Optional[float] = None) -> np.ndarray:
    """Positions as close as possible to ``values`` with neighbours at least ``min_gap`` apart (order preserved),
    kept inside [low, high] when given. Used for labels at the end of horizontal lines."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return v
    order = np.argsort(v)
    pos = v[order].copy()
    for _ in range(200):  # pairwise relaxation; converges in a few passes for a handful of labels
        moved = False
        for i in range(1, len(pos)):
            gap = pos[i] - pos[i - 1]
            if gap < min_gap - 1e-12:
                shift = (min_gap - gap) / 2
                pos[i - 1] -= shift
                pos[i] += shift
                moved = True
        if low is not None and pos[0] < low:
            pos += low - pos[0]
        if high is not None and pos[-1] > high:
            pos -= pos[-1] - high
        if not moved:
            break
    out = np.empty_like(pos)
    out[order] = pos
    return out
