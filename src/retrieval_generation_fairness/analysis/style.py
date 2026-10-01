"""Shared typography, colors, and render-layout checks for experiment figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Annotation, Text

PAPER_DPI = 320

FONTS = {
    "axis": 8.0,
    "tick": 7.0,
}

STROKES = {
    "spine": 0.65,
}

COLORS = {
    "blue": "#2678B2",
    "red": "#D94B4B",
    "orange": "#F28E2B",
    "green": "#3A9D4A",
    "gray": "#8B8B8B",
    "ink": "#171717",
    "muted": "#565656",
    "grid": "#D8D8D8",
    "reference": "#4A4A4A",
}

_RENDER_AUDITS: dict[str, dict[str, Any]] = {}


def configure_matplotlib() -> None:
    """Apply shared typography, colors, and background settings."""

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": COLORS["ink"],
            "axes.labelcolor": COLORS["ink"],
            "xtick.color": COLORS["ink"],
            "ytick.color": COLORS["ink"],
            "text.color": COLORS["ink"],
            "font.family": ["DejaVu Sans", "Arial", "sans-serif"],
            "font.size": FONTS["tick"],
            "axes.titleweight": "normal",
            "axes.unicode_minus": True,
        }
    )


def _display_text(text: str) -> str:
    """Shorten labels shown in layout-check results."""

    compact = " ".join(text.split())
    return compact[:80]


def _text_only_window_extent(text: Text, renderer: Any) -> Any:
    """Return the rendered glyph box without an Annotation's leader line."""

    if isinstance(text, Annotation):
        text.update_positions(renderer)
    return Text.get_window_extent(text, renderer=renderer)


def record_render_audit(path: Path, fig: Figure) -> None:
    """Check rendered glyph boxes for clipping and overlap.

    Annotation boxes cover text only. Intersections at most 1.5 pixels wide
    or high, or smaller than nine square pixels, are ignored.
    """

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas_width, canvas_height = fig.canvas.get_width_height()
    entries: list[tuple[str, Any]] = []
    outside: list[dict[str, Any]] = []
    for text in fig.findobj(match=Text):
        value = text.get_text().strip()
        if not value or not text.get_visible() or text.get_alpha() == 0:
            continue
        bbox = _text_only_window_extent(text, renderer)
        if bbox.width <= 0 or bbox.height <= 0:
            continue
        label = _display_text(value)
        entries.append((label, bbox))
        if bbox.x0 < 1 or bbox.y0 < 1 or bbox.x1 > canvas_width - 1 or bbox.y1 > canvas_height - 1:
            outside.append(
                {
                    "label": label,
                    "bbox_px": [
                        round(float(bbox.x0), 2),
                        round(float(bbox.y0), 2),
                        round(float(bbox.x1), 2),
                        round(float(bbox.y1), 2),
                    ],
                    "canvas_px": [canvas_width, canvas_height],
                }
            )

    overlaps: list[dict[str, Any]] = []
    for left_index, (left_label, left_box) in enumerate(entries):
        for right_label, right_box in entries[left_index + 1 :]:
            x_overlap = min(left_box.x1, right_box.x1) - max(left_box.x0, right_box.x0)
            y_overlap = min(left_box.y1, right_box.y1) - max(left_box.y0, right_box.y0)
            if x_overlap <= 1.5 or y_overlap <= 1.5:
                continue
            area = x_overlap * y_overlap
            if area < 9.0:
                continue
            overlaps.append(
                {
                    "left": left_label,
                    "right": right_label,
                    "area_px2": round(float(area), 2),
                }
            )

    _RENDER_AUDITS[str(path.resolve())] = {
        "text_artist_count": len(entries),
        "text_overlap_count": len(overlaps),
        "text_overlap_examples": json.dumps(overlaps[:8], ensure_ascii=False),
        "text_outside_canvas_count": len(outside),
        "text_outside_canvas_examples": json.dumps(outside[:8], ensure_ascii=False),
    }


def render_audit(path: Path) -> dict[str, Any] | None:
    """Return the render-time text audit previously recorded for ``path``."""

    return _RENDER_AUDITS.get(str(path.resolve()))


def style_spines(ax: Axes) -> None:
    """Apply the shared color and width to every visible axes spine."""

    for spine in ax.spines.values():
        spine.set_linewidth(STROKES["spine"])
        spine.set_color(COLORS["ink"])
