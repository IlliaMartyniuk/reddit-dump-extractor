"""Publication-grade editorial visualization pipeline modeled on CSS-2026 showcase standards.

Provides a unified design system (`PALETTE`, `THEME`, `set_editorial_style`,
`create_editorial_figure`, `finalize_editorial_card`) and 15 reusable chart
constructors covering every visual idiom in the CSS-2026 showcase:

1.  `plot_dual_lenses_metaphor`       - Eyeglass dual-lens comparison + polarization spectrum
2.  `plot_isotype_personification`    - 10-person vector silhouette row isotype
3.  `plot_battery_gauge_metaphor`     - Rounded battery shell with segmented callouts
4.  `plot_peak_normalized_heatmap`    - Chronologically sorted peak-normalized (100%) heatmap
5.  `plot_diverging_log2_bars`        - Diverging log2 prevalence ratio horizontal bars
6.  `plot_paradox_paired_bars`        - Paired horizontal bars comparing contrasting shares
7.  `plot_editorial_streamgraph`      - Spline-smoothed streamgraph with pill event markers
8.  `plot_synced_event_panels`        - Two-panel synchronized macro vs Reddit timeline
9.  `plot_shaded_event_multiples`     - Small multiples with shaded crisis/event windows
10. `plot_alluvial_sankey`            - Pure-matplotlib cubic Bezier alluvial flow diagram
11. `plot_community_network`          - Cluster-colored shared-author network with edge pills
12. `plot_calibration_dumbbell_ci`    - Raw vs bias-corrected dumbbell with 95% CI bars
13. `plot_event_study_heatmap`        - Event-study diverging heatmap centered at 1.0
14. `plot_bootstrap_forest`           - Two-panel 95% thread-bootstrap CI forest plot
15. `plot_forensic_bot_investigation` - Two-panel first-responder bars + log latency distribution
"""

from __future__ import annotations

import argparse
import math
import textwrap
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

if matplotlib.get_backend().lower() != "agg":
    # Keep non-interactive safe default when imported in headless scripts
    pass

import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.patches import (
    Arc,
    Circle,
    FancyBboxPatch,
    PathPatch,
    Polygon,
    Rectangle,
)
from matplotlib.path import Path as MplPath
from scipy.interpolate import PchipInterpolator
from scipy.stats import gaussian_kde

# ---------------------------------------------------------------------------
# Paths & Design Tokens
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FIGURES_DIR = PROJECT_ROOT / "figures" / "hw3"

PALETTE: dict[str, str] = {
    "economic": "#E11D48",     # crimson rose
    "social": "#2563EB",       # royal blue
    "everyday": "#0D9488",     # deep teal
    "existential": "#7C3AED",  # vivid violet
    "optimism": "#10B981",     # emerald
    "skepticism": "#F59E0B",   # amber
    "practical": "#3B82F6",    # sky blue
    "neutral": "#94A3B8",      # slate grey
}

THEME: dict[str, str] = {
    "canvas": "#F8FAFC",
    "card": "#FFFFFF",
    "border": "#E2E8F0",
    "spine": "#CBD5E1",
    "grid": "#E2E8F0",
    "ink": "#0F172A",
    "ink_secondary": "#334155",
    "subtitle": "#475569",
    "muted": "#64748B",
    "soft_fill": "#F1F5F9",
}

DEFAULT_CLUSTER_COLORS: list[str] = [
    PALETTE["social"],
    PALETTE["economic"],
    PALETTE["everyday"],
    PALETTE["existential"],
    PALETTE["skepticism"],
    PALETTE["optimism"],
    PALETTE["practical"],
]


# ---------------------------------------------------------------------------
# Core Style & Card Layout System
# ---------------------------------------------------------------------------

def set_editorial_style() -> None:
    """Apply consistent CSS-2026 publication typography, spines, and grid defaults."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Segoe UI"],
            "font.size": 9.5,
            "axes.facecolor": THEME["card"],
            "figure.facecolor": THEME["canvas"],
            "axes.edgecolor": THEME["spine"],
            "axes.linewidth": 0.85,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": THEME["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.8,
            "axes.axisbelow": True,
            "axes.labelcolor": THEME["ink_secondary"],
            "axes.labelsize": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": THEME["ink"],
            "xtick.color": THEME["subtitle"],
            "ytick.color": THEME["subtitle"],
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "legend.frameon": False,
            "legend.fontsize": 8.8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def _wrap_text(text: str | None, width_chars: int) -> list[str]:
    """Wrap multi-paragraph text cleanly to a character budget."""
    if not text:
        return []
    lines: list[str] = []
    for raw_line in str(text).splitlines():
        raw_line = raw_line.strip()
        if not raw_line:
            lines.append("")
        else:
            lines.extend(textwrap.wrap(raw_line, width=max(24, width_chars)))
    return lines


def _resolve_output_path(filename: str | Path, output_dir: str | Path | None = None) -> Path:
    """Resolve destination path under `figures/` (or `output_dir`) with `.png` suffix."""
    base_dir = Path(output_dir) if output_dir is not None else FIGURES_DIR
    base_dir.mkdir(parents=True, exist_ok=True)
    name_path = Path(filename)
    if name_path.is_absolute():
        name_path.parent.mkdir(parents=True, exist_ok=True)
        return name_path if name_path.suffix else name_path.with_suffix(".png")
    if not name_path.suffix:
        name_path = name_path.with_suffix(".png")
    return base_dir / name_path


def _add_card_patch(fig: Figure) -> None:
    """Attach a crisp white rounded-rectangle card background inside the figure."""
    if getattr(fig, "_editorial_card_added", False):
        return
    fig.patch.set_facecolor(THEME["canvas"])
    fig_w, fig_h = fig.get_size_inches()
    aspect = fig_w / max(fig_h, 1e-6)
    card = FancyBboxPatch(
        (0.0, 0.0),
        1.0,
        1.0,
        boxstyle="round,pad=0.0,rounding_size=0.016",
        mutation_aspect=aspect,
        facecolor=THEME["card"],
        edgecolor=THEME["border"],
        linewidth=1.25,
        transform=fig.transFigure,
        zorder=-100,
        clip_on=False,
    )
    fig.patches.append(card)
    fig._editorial_card_added = True  # type: ignore[attr-defined]


def _compute_layout_metrics(
    figsize: tuple[float, float],
    kicker: str | None,
    title: str | None,
    subtitle: str | None,
    footer: str | None,
    left_in: float,
    right_in: float,
    top_extra_in: float,
    bottom_extra_in: float,
) -> dict[str, Any]:
    """Compute exact inch-based margins and wrapped header/footer strings."""
    fig_w, fig_h = figsize
    pad_x_in = 0.38
    usable_w_in = max(fig_w - 2 * pad_x_in, 3.0)

    # Approximate character budgets per font size
    title_lines = _wrap_text(title, int(usable_w_in * 8.4))
    subtitle_lines = _wrap_text(subtitle, int(usable_w_in * 11.8))
    footer_lines = _wrap_text(footer, int(usable_w_in * 14.0))

    # Top header height in inches (kicker chrome intentionally omitted for clean showcase style)
    top_in = 0.26  # outer card top padding
    title_y_in = top_in
    if title_lines:
        top_in += len(title_lines) * 0.245 + 0.06
    subtitle_y_in = top_in
    if subtitle_lines:
        top_in += len(subtitle_lines) * 0.185 + 0.10
    top_in += top_extra_in

    # Bottom footer height in inches
    bot_in = 0.20  # outer card bottom padding
    footer_y_in = bot_in
    sep_y_in = bot_in
    if footer_lines:
        footer_h = len(footer_lines) * 0.155
        footer_y_in = bot_in + footer_h
        sep_y_in = footer_y_in + 0.08
        bot_in = sep_y_in + 0.08
    bot_in += bottom_extra_in

    # Convert to figure fractions safely
    top_frac = max(0.35, min(0.95, 1.0 - top_in / fig_h))
    bottom_frac = max(0.05, min(top_frac - 0.15, bot_in / fig_h))
    left_frac = max(0.03, min(0.45, left_in / fig_w))
    right_frac = max(left_frac + 0.25, min(0.975, 1.0 - right_in / fig_w))

    return {
        "x_text_frac": pad_x_in / fig_w,
        "x_right_frac": 1.0 - pad_x_in / fig_w,
        "title_y": 1.0 - title_y_in / fig_h,
        "subtitle_y": 1.0 - subtitle_y_in / fig_h,
        "sep_y": sep_y_in / fig_h,
        "footer_y": footer_y_in / fig_h,
        "title_text": "\n".join(title_lines),
        "subtitle_text": "\n".join(subtitle_lines),
        "footer_text": "\n".join(footer_lines),
        "margins": {
            "left": left_frac,
            "right": right_frac,
            "top": top_frac,
            "bottom": bottom_frac,
        },
    }


def _render_editorial_chrome(
    fig: Figure,
    kicker: str | None,
    title: str | None,
    subtitle: str | None,
    footer: str | None,
    layout: dict[str, Any],
) -> None:
    """Render the kicker, action title, subtitle, and footer rule/caption."""
    if getattr(fig, "_editorial_chrome_rendered", False):
        return
    _add_card_patch(fig)

    x0 = layout["x_text_frac"]
    x1 = layout["x_right_frac"]

    if layout["title_text"]:
        fig.text(
            x0,
            layout["title_y"],
            layout["title_text"],
            fontsize=14.0,
            fontweight="bold",
            color=THEME["ink"],
            va="top",
            ha="left",
            linespacing=1.22,
        )

    if layout["subtitle_text"]:
        fig.text(
            x0,
            layout["subtitle_y"],
            layout["subtitle_text"],
            fontsize=10.0,
            fontweight="normal",
            color=THEME["subtitle"],
            va="top",
            ha="left",
            linespacing=1.28,
        )

    if layout["footer_text"]:
        sep_line = plt.Line2D(
            [x0, x1],
            [layout["sep_y"], layout["sep_y"]],
            transform=fig.transFigure,
            color=THEME["border"],
            linewidth=0.9,
            clip_on=False,
        )
        fig.lines.append(sep_line)
        fig.text(
            x0,
            layout["footer_y"],
            layout["footer_text"],
            fontsize=8.5,
            color=THEME["muted"],
            va="top",
            ha="left",
            linespacing=1.28,
        )

    fig._editorial_chrome_rendered = True  # type: ignore[attr-defined]


def create_editorial_figure(
    kicker: str | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    footer: str | None = None,
    *,
    figsize: tuple[float, float] = (11.5, 6.8),
    left_in: float = 0.75,
    right_in: float = 0.45,
    top_extra_in: float = 0.22,
    bottom_extra_in: float = 0.50,
) -> tuple[Figure, dict[str, Any]]:
    """Create a styled editorial figure with card background, header, footer, and safe margins."""
    set_editorial_style()
    fig = plt.figure(figsize=figsize, facecolor=THEME["canvas"])
    layout = _compute_layout_metrics(
        figsize=figsize,
        kicker=kicker,
        title=title,
        subtitle=subtitle,
        footer=footer,
        left_in=left_in,
        right_in=right_in,
        top_extra_in=top_extra_in,
        bottom_extra_in=bottom_extra_in,
    )
    _render_editorial_chrome(fig, kicker, title, subtitle, footer, layout)
    fig._editorial_layout = layout  # type: ignore[attr-defined]
    return fig, layout["margins"]


def finalize_editorial_card(
    fig: Figure,
    filename: str | Path,
    *,
    kicker: str | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    footer: str | None = None,
    output_dir: str | Path | None = None,
    dpi: int = 300,
    close: bool = False,
) -> Path:
    """Apply editorial card chrome (if not yet applied), save 300-dpi PNG, and return path."""
    if not getattr(fig, "_editorial_chrome_rendered", False):
        fig_w, fig_h = fig.get_size_inches()
        layout = _compute_layout_metrics(
            figsize=(float(fig_w), float(fig_h)),
            kicker=kicker,
            title=title,
            subtitle=subtitle,
            footer=footer,
            left_in=0.75,
            right_in=0.45,
            top_extra_in=0.22,
            bottom_extra_in=0.50,
        )
        if any([kicker, title, subtitle, footer]):
            fig.subplots_adjust(**layout["margins"])
        _render_editorial_chrome(fig, kicker, title, subtitle, footer, layout)
    else:
        _add_card_patch(fig)

    out_path = _resolve_output_path(filename, output_dir=output_dir)
    fig.savefig(
        out_path,
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.25,
        facecolor=fig.get_facecolor(),
    )
    if close:
        plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------

def _contrast_text_color(hex_color: str) -> str:
    """Return crisp white or dark slate depending on WCAG relative luminance."""
    r, g, b = mcolors.to_rgb(hex_color)
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#FFFFFF" if luminance < 0.54 else THEME["ink"]


def _format_num(val: float, decimals: int = 1) -> str:
    """Format compact numbers cleanly."""
    if abs(val) >= 1000 and float(val).is_integer():
        return f"{int(val):,}"
    return f"{val:.{decimals}f}"


def _despine_all(ax: Axes) -> None:
    """Hide all spines, ticks, and grid for infographic/diagram axes."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


# ---------------------------------------------------------------------------
# 1. Dual Lenses Metaphor (TrueSlay "Ted Bundy Effect" style)
# ---------------------------------------------------------------------------

def plot_dual_lenses_metaphor(
    left_lens: Mapping[str, Any],
    right_lens: Mapping[str, Any],
    spectrum: Mapping[str, Any] | None = None,
    *,
    kicker: str = "FIGURE 1 · FRAMING LENSES",
    title: str = "Two opposing lenses divide community discourse",
    subtitle: str = "Share of framing mentions across opposing ideological or experiential lenses",
    footer: str | None = None,
    filename: str | Path = "dual_lenses_metaphor.png",
    figsize: tuple[float, float] = (11.5, 6.8),
    output_dir: str | Path | None = None,
) -> Figure:
    """Render two eyeglass lenses with prevalence indices and a bottom polarization spectrum."""
    fig, margins = create_editorial_figure(
        kicker=kicker,
        title=title,
        subtitle=subtitle,
        footer=footer,
        figsize=figsize,
        left_in=0.35,
        right_in=0.35,
        top_extra_in=0.10,
        bottom_extra_in=0.12,
    )
    ax = fig.add_axes(
        [
            margins["left"],
            margins["bottom"],
            margins["right"] - margins["left"],
            margins["top"] - margins["bottom"],
        ]
    )
    _despine_all(ax)
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-2.15, 1.55)
    ax.set_aspect("equal")

    l_color = left_lens.get("color", PALETTE["economic"])
    r_color = right_lens.get("color", PALETTE["social"])
    l_cx, r_cx, cy, radius = -1.28, 1.28, 0.25, 0.86

    # Temple arms extending out from outer lens edges
    frame_ink = THEME["ink_secondary"]
    ax.plot([-2.14, -2.88], [cy + 0.16, cy + 0.36], color=frame_ink, lw=4.0, solid_capstyle="round", zorder=1)
    ax.plot([-2.88, -3.02], [cy + 0.36, cy + 0.18], color=frame_ink, lw=4.0, solid_capstyle="round", zorder=1)
    ax.plot([2.14, 2.88], [cy + 0.16, cy + 0.36], color=frame_ink, lw=4.0, solid_capstyle="round", zorder=1)
    ax.plot([2.88, 3.02], [cy + 0.36, cy + 0.18], color=frame_ink, lw=4.0, solid_capstyle="round", zorder=1)

    # Bridge arc connecting inner lens edges
    bridge = Arc(
        (0.0, cy + 0.08),
        width=0.86,
        height=0.52,
        angle=0,
        theta1=18,
        theta2=162,
        color=frame_ink,
        lw=4.2,
        zorder=2,
    )
    ax.add_patch(bridge)

    for cx, spec, color in [(l_cx, left_lens, l_color), (r_cx, right_lens, r_color)]:
        # Translucent tinted lens fill + crisp outer frame
        tint = (*mcolors.to_rgb(color), 0.10)
        outer = Circle((cx, cy), radius, facecolor=tint, edgecolor=color, linewidth=4.2, zorder=3)
        inner = Circle(
            (cx, cy),
            radius * 0.84,
            facecolor="none",
            edgecolor=color,
            linewidth=1.3,
            linestyle=(0, (3, 3)),
            alpha=0.85,
            zorder=4,
        )
        ax.add_patch(outer)
        ax.add_patch(inner)

        # Label above lens
        ax.text(
            cx,
            cy + radius + 0.22,
            str(spec.get("label", "")).upper(),
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color=color,
        )

        # Giant percentage inside lens
        pct_val = float(spec.get("pct", 0.0))
        has_sub = bool(spec.get("sublabel"))
        ax.text(
            cx,
            cy + (0.08 if has_sub else 0.0),
            f"{pct_val:.1f}%",
            ha="center",
            va="center",
            fontsize=27,
            fontweight="bold",
            color=THEME["ink"],
            zorder=5,
        )
        if has_sub:
            ax.text(
                cx,
                cy - 0.28,
                str(spec["sublabel"]),
                ha="center",
                va="center",
                fontsize=8.8,
                color=THEME["subtitle"],
                zorder=5,
            )

        # Prevalence index pill below lens
        idx_text = str(spec.get("index_text", ""))
        if idx_text:
            ax.text(
                cx,
                cy - radius - 0.22,
                idx_text,
                ha="center",
                va="top",
                fontsize=9.3,
                fontweight="bold",
                color=THEME["ink_secondary"],
                bbox=dict(
                    boxstyle="round,pad=0.35",
                    facecolor=THEME["soft_fill"],
                    edgecolor=THEME["border"],
                    linewidth=0.9,
                ),
            )

    # Bottom polarization spectrum bar
    if spectrum is not None:
        bar_x0, bar_w = -2.35, 4.70
        bar_y, bar_h = -1.62, 0.22
        pos = float(np.clip(spectrum.get("position", 0.5), 0.0, 1.0))
        sp_left_c = spectrum.get("left_color", l_color)
        sp_right_c = spectrum.get("right_color", r_color)
        sp_title = str(spectrum.get("title", "DISCOURSE POLARIZATION SPECTRUM")).upper()

        ax.text(
            0.0,
            bar_y + bar_h + 0.22,
            sp_title,
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=THEME["muted"],
        )

        # Two-tone spectrum segments clipped inside a rounded outer frame
        split_x = bar_x0 + bar_w * 0.5
        clip_bar = FancyBboxPatch(
            (bar_x0, bar_y),
            bar_w,
            bar_h,
            boxstyle="round,pad=0.0,rounding_size=0.06",
            transform=ax.transData,
        )
        left_rect = Rectangle(
            (bar_x0, bar_y),
            bar_w * 0.5,
            bar_h,
            facecolor=(*mcolors.to_rgb(sp_left_c), 0.84),
            edgecolor="none",
            zorder=2,
        )
        right_rect = Rectangle(
            (split_x, bar_y),
            bar_w * 0.5,
            bar_h,
            facecolor=(*mcolors.to_rgb(sp_right_c), 0.84),
            edgecolor="none",
            zorder=2,
        )
        left_rect.set_clip_path(clip_bar)
        right_rect.set_clip_path(clip_bar)
        ax.add_patch(left_rect)
        ax.add_patch(right_rect)
        ax.plot([split_x, split_x], [bar_y - 0.03, bar_y + bar_h + 0.03], color="#FFFFFF", lw=1.6, zorder=3)

        # Diamond marker at position
        mx = bar_x0 + pos * bar_w
        my = bar_y + bar_h * 0.5
        ax.scatter([mx], [my], marker="D", s=160, facecolor="#FFFFFF", edgecolor=THEME["ink"], linewidth=2.2, zorder=5)
        if spectrum.get("marker_label"):
            ax.text(
                mx,
                bar_y + bar_h + 0.06,
                str(spectrum["marker_label"]),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color=THEME["ink"],
            )

        ax.text(bar_x0, bar_y - 0.10, str(spectrum.get("left_label", left_lens.get("label", ""))), ha="left", va="top", fontsize=8.8, fontweight="bold", color=sp_left_c)
        ax.text(bar_x0 + bar_w, bar_y - 0.10, str(spectrum.get("right_label", right_lens.get("label", ""))), ha="right", va="top", fontsize=8.8, fontweight="bold", color=sp_right_c)

    finalize_editorial_card(fig, filename, output_dir=output_dir)
    return fig


# ---------------------------------------------------------------------------
# 2. Isotype Personification (TrueSlay "Personification Index per 10 Mentions")
# ---------------------------------------------------------------------------

def _draw_human_icon(
    ax: Axes,
    cx: float,
    cy: float,
    color: str,
    scale: float = 1.0,
    clip_frac: float | None = None,
) -> None:
    """Draw a clean vector human silhouette icon centered at (cx, cy)."""
    head_r = 0.105 * scale
    head = Circle((cx, cy + 0.22 * scale), head_r, facecolor=color, edgecolor="none", zorder=4)

    # Rounded torso & shoulders polygon
    w_top = 0.16 * scale
    w_bot = 0.12 * scale
    y_neck = cy + 0.09 * scale
    y_bot = cy - 0.25 * scale
    verts = [
        (cx - w_bot, y_bot),
        (cx - w_top, y_neck - 0.05 * scale),
        (cx - w_top * 0.72, y_neck),
        (cx + w_top * 0.72, y_neck),
        (cx + w_top, y_neck - 0.05 * scale),
        (cx + w_bot, y_bot),
        (cx - w_bot, y_bot),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.LINETO,
        MplPath.CLOSEPOLY,
    ]
    # Use clean rounded shoulder path with CURVE3 control points
    verts = [
        (cx - w_bot, y_bot),
        (cx - w_top, y_neck - 0.06 * scale),
        (cx - w_top, y_neck + 0.01 * scale),
        (cx, y_neck + 0.01 * scale),
        (cx + w_top, y_neck + 0.01 * scale),
        (cx + w_top, y_neck - 0.06 * scale),
        (cx + w_bot, y_bot),
        (cx - w_bot, y_bot),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CLOSEPOLY,
    ]
    torso = PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none", zorder=4)

    ax.add_patch(head)
    ax.add_patch(torso)

    if clip_frac is not None:
        clip_w = 0.32 * scale * float(np.clip(clip_frac, 0.0, 1.0))
        clip_rect = Rectangle(
            (cx - 0.16 * scale, cy - 0.30 * scale),
            clip_w,
            0.70 * scale,
        )
        clip_rect.set_transform(ax.transData)
        head.set_clip_path(clip_rect)
        torso.set_clip_path(clip_rect)


def plot_isotype_personification(
    data: pd.DataFrame | Mapping[str, float] | Sequence[Mapping[str, Any]],
    *,
    group_col: str = "group",
    count_col: str = "count",
    total: int = 10,
    primary_label: str = "Personal Direct Experience",
    secondary_label: str = "Societal Abstract Threat",
    primary_color: str = PALETTE["economic"],
    secondary_color: str = "#334155",
    kicker: str = "FIGURE 2 · PERSONIFICATION INDEX",
    title: str = "Personal framing dominates everyday community discourse",
    subtitle: str = "Mentions framed through direct personal experience per 10 discourse references",
    footer: str | None = None,
    filename: str | Path = "isotype_personification.png",
    figsize: tuple[float, float] = (11.5, 6.2),
    output_dir: str | Path | None = None,
) -> Figure:
    """Draw rows of 10 vector human silhouettes split into two contrasting tones."""
    if isinstance(data, Mapping):
        df = pd.DataFrame({group_col: list(data.keys()), count_col: list(data.values())})
    elif not isinstance(data, pd.DataFrame):
        df = pd.DataFrame(list(data))
    else:
        df = data.copy()

    n_rows = len(df)
    fig, margins = create_editorial_figure(
        kicker=kicker,
        title=title,
        subtitle=subtitle,
        footer=footer,
        figsize=figsize,
        left_in=0.40,
        right_in=0.40,
        top_extra_in=0.32,
        bottom_extra_in=0.15,
    )
    ax = fig.add_axes(
        [
            margins["left"],
            margins["bottom"],
            margins["right"] - margins["left"],
            margins["top"] - margins["bottom"],
        ]
    )
    _despine_all(ax)

    # Coordinate frame with equal aspect so icon heads remain true circles
    row_step = 0.96
    ax.set_xlim(-3.4, 12.6)
    ax.set_ylim(-0.65, n_rows * row_step + 0.45)
    ax.set_aspect("equal")

    # Top inline legend
    leg_y = n_rows * row_step + 0.10
    _draw_human_icon(ax, 0.45, leg_y, primary_color, scale=0.55)
    ax.text(0.85, leg_y, primary_label, ha="left", va="center", fontsize=9.2, fontweight="bold", color=primary_color)
    _draw_human_icon(ax, 5.40, leg_y, secondary_color, scale=0.55)
    ax.text(5.80, leg_y, secondary_label, ha="left", va="center", fontsize=9.2, fontweight="bold", color=secondary_color)

    for idx, (_, row) in enumerate(df.iloc[::-1].iterrows()):
        y = float(idx) * row_step
        group_name = str(row[group_col])
        val = float(np.clip(row[count_col], 0.0, float(total)))

        # Subtle row divider
        if idx > 0:
            ax.axhline(y - 0.45, xmin=0.02, xmax=0.98, color=THEME["border"], lw=0.75, zorder=1)

        # Group label on the left
        ax.text(
            -0.25,
            y,
            group_name,
            ha="right",
            va="center",
            fontsize=10.2,
            fontweight="bold",
            color=THEME["ink"],
        )

        # 10 silhouette icons
        for slot in range(total):
            cx = 0.55 + slot * 0.92
            if slot + 1 <= math.floor(val):
                _draw_human_icon(ax, cx, y, primary_color, scale=0.82)
            elif slot < val < slot + 1:
                _draw_human_icon(ax, cx, y, secondary_color, scale=0.82)
                _draw_human_icon(ax, cx, y, primary_color, scale=0.82, clip_frac=val - slot)
            else:
                _draw_human_icon(ax, cx, y, secondary_color, scale=0.82)

        # Right-side readout ("8 out of 10" or "7.4 out of 10")
        val_str = f"{int(round(val))}" if abs(val - round(val)) < 1e-6 else f"{val:.1f}"
        ax.text(
            10.05,
            y,
            f"{val_str} out of {total}",
            ha="left",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=primary_color,
        )

    finalize_editorial_card(fig, filename, output_dir=output_dir)
    return fig


# ---------------------------------------------------------------------------
# 3. Battery Gauge Metaphor (FightClub "WISH TO SCROLL LESS 87.2%" style)
# ---------------------------------------------------------------------------

def plot_battery_gauge_metaphor(
    segments: pd.DataFrame | Sequence[Mapping[str, Any]],
    headline_pct: float | str,
    headline_callout: str,
    *,
    shell_label: str | None = None,
    kicker: str = "FIGURE 3 · BEHAVIORAL STRAIN GAUGE",
    title: str = "Nearly nine in ten users express fatigue with algorithmic feeds",
    subtitle: str = "Decomposition of self-reported behavioral intent across active thread participants",
    footer: str | None = None,
    filename: str | Path = "battery_gauge_metaphor.png",
    figsize: tuple[float, float] = (11.5, 6.6),
    output_dir: str | Path | None = None,
) -> Figure:
    """Draw a rounded battery gauge filled with 4 proportional segments and bottom captions."""
    seg_df = pd.DataFrame(segments) if not isinstance(segments, pd.DataFrame) else segments.copy()
    default_colors = [PALETTE["economic"], PALETTE["skepticism"], PALETTE["social"], PALETTE["neutral"]]

    fig, margins = create_editorial_figure(
        kicker=kicker,
        title=title,
        subtitle=subtitle,
        footer=footer,
        figsize=figsize,
        left_in=0.40,
        right_in=0.40,
        top_extra_in=0.10,
        bottom_extra_in=0.15,
    )
    ax = fig.add_axes(
        [
            margins["left"],
            margins["bottom"],
            margins["right"] - margins["left"],
            margins["top"] - margins["bottom"],
        ]
    )
    _despine_all(ax)
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(-1.55, 2.35)

    # Huge headline percentage + two-line callout
    pct_str = f"{float(headline_pct):.1f}%" if isinstance(headline_pct, (int, float)) else str(headline_pct)
    ax.text(2.0, 1.72, pct_str, ha="left", va="center", fontsize=38, fontweight="bold", color=PALETTE["economic"])
    ax.text(
        23.5,
        1.72,
        str(headline_callout),
        ha="left",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color=THEME["ink"],
        linespacing=1.35,
    )
    if shell_label:
        ax.text(94.5, 1.25, str(shell_label).upper(), ha="right", va="bottom", fontsize=8.5, fontweight="bold", color=THEME["muted"])

    # Outer battery shell (x: 2..94, y: 0.25..1.15) + right terminal nub
    bx, by, bw, bh = 2.0, 0.25, 92.0, 0.90
    shell_bg = FancyBboxPatch(
        (bx, by),
        bw,
        bh,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor=THEME["soft_fill"],
        edgecolor="none",
        zorder=1,
    )
    shell = FancyBboxPatch(
        (bx, by),
        bw,
        bh,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor="none",
        edgecolor=THEME["ink_secondary"],
        linewidth=2.6,
        zorder=5,
    )
    nub = FancyBboxPatch(
        (bx + bw + 0.5, by + bh * 0.28),
        2.6,
        bh * 0.44,
        boxstyle="round,pad=0.0,rounding_size=0.08",
        facecolor=THEME["ink_secondary"],
        edgecolor="none",
        zorder=4,
    )
    ax.add_patch(shell_bg)
    ax.add_patch(nub)
    ax.add_patch(shell)

    # Proportional inner segments clipped cleanly inside shell
    pad_in = 0.7
    inner_x0 = bx + pad_in
    inner_w = bw - 2 * pad_in
    inner_y = by + 0.05
    inner_h = bh - 0.10

    clip_inner = FancyBboxPatch(
        (inner_x0, inner_y),
        inner_w,
        inner_h,
        boxstyle="round,pad=0.0,rounding_size=0.10",
        transform=ax.transData,
    )

    pcts = seg_df["pct"].astype(float).to_numpy()
    pct_sum = pcts.sum() if pcts.sum() > 0 else 100.0
    widths = (pcts / pct_sum) * inner_w

    cursor = inner_x0
    for idx, (_, row) in enumerate(seg_df.iterrows()):
        seg_w = float(widths[idx])
        seg_pct = float(row["pct"])
        seg_color = str(row.get("color") or default_colors[idx % len(default_colors)])
        seg_rect = Rectangle(
            (cursor, inner_y),
            max(seg_w - 0.28, 0.2),
            inner_h,
            facecolor=seg_color,
            edgecolor="#FFFFFF",
            linewidth=1.5,
            zorder=3,
        )
        seg_rect.set_clip_path(clip_inner)
        ax.add_patch(seg_rect)

        cx = cursor + seg_w * 0.5
        if seg_w >= 6.5:
            ax.text(
                cx,
                inner_y + inner_h * 0.5,
                f"{seg_pct:.1f}%",
                ha="center",
                va="center",
                fontsize=11.0,
                fontweight="bold",
                color=_contrast_text_color(seg_color),
                zorder=6,
            )

        # Pointer tick & caption below segment
        tick_bot = -0.18 if idx % 2 == 0 else -0.32
        ax.plot([cx, cx], [by - 0.02, tick_bot], color=seg_color, lw=1.6, zorder=4)
        ax.scatter([cx], [tick_bot], s=34, color=seg_color, zorder=5)

        seg_label = str(row.get("label", ""))
        seg_caption = str(row.get("caption", ""))
        ax.text(
            cx,
            tick_bot - 0.10,
            seg_label,
            ha="center",
            va="top",
            fontsize=9.4,
            fontweight="bold",
            color=THEME["ink"],
        )
        if seg_caption:
            ax.text(
                cx,
                tick_bot - 0.34,
                seg_caption,
                ha="center",
                va="top",
                fontsize=8.3,
                color=THEME["subtitle"],
                linespacing=1.25,
            )

        cursor += seg_w

    finalize_editorial_card(fig, filename, output_dir=output_dir)
    return fig


# ---------------------------------------------------------------------------
# 4. Peak-Normalized Heatmap (Team 12 "weapons conversation" style)
# ---------------------------------------------------------------------------

def plot_peak_normalized_heatmap(
    df: pd.DataFrame,
    *,
    row_col: str | None = None,
    date_cols: Sequence[str] | None = None,
    rolling_window: int | None = None,
    peak_rate_col: str | None = None,
    rate_unit: str = "",
    sort_by_peak: bool = True,
    cmap_colors: Sequence[str] | None = None,
    kicker: str = "FIGURE 4 · TEMPORAL ATTENTION WAVES",
    title: str = "Attention cycles peak sequentially across distinct topic waves",
    subtitle: str = "Monthly intensity normalized to each series' own peak (= 100%), sorted chronologically by peak month",
    footer: str | None = None,
    filename: str | Path = "peak_normalized_heatmap.png",
    figsize: tuple[float, float] = (12.5, 7.6),
    output_dir: str | Path | None = None,
) -> Figure:
    """Render a chronologically sorted heatmap where each row is normalized to 100% at its peak."""
    work = df.copy()
    if row_col is not None:
        work = work.set_index(row_col)

    provided_peak_rate = work.pop(peak_rate_col) if (peak_rate_col and peak_rate_col in work.columns) else None
    if date_cols is not None:
        work = work[list(date_cols)]

    raw_vals = work.astype(float)
    if rolling_window and rolling_window > 1:
        smoothed = raw_vals.T.rolling(rolling_window, min_periods=1).mean().T
    else:
        smoothed = raw_vals

    # Identify peak index and raw peak value
    peak_idx = np.argmax(smoothed.to_numpy(), axis=1)
    peak_rates = (
        provided_peak_rate.to_numpy(dtype=float)
        if provided_peak_rate is not None
        else np.nanmax(smoothed.to_numpy(), axis=1)
    )

    if sort_by_peak:
        order = np.argsort(peak_idx, kind="stable")
        smoothed = smoothed.iloc[order]
        peak_idx = peak_idx[order]
        peak_rates = peak_rates[order]

    row_max = np.where(np.nanmax(smoothed.to_numpy(), axis=1) > 0, np.nanmax(smoothed.to_numpy(), axis=1), 1.0)
    norm_mat = (smoothed.to_numpy() / row_max[:, None]) * 100.0

    # Format column dates for x-ticks and peak labels
    col_labels_raw = list(smoothed.columns)
    try:
        parsed_dates = pd.to_datetime([str(c) for c in col_labels_raw])
        col_pretty = [d.strftime("%b %Y") for d in parsed_dates]
    except Exception:
        col_pretty = [str(c) for c in col_labels_raw]

    longest_row = max((len(str(idx)) for idx in smoothed.index), default=10)
    left_in = min(4.3, max(1.25, 0.35 + longest_row * 0.078))

    fig, margins = create_editorial_figure(
        kicker=kicker,
        title=title,
        subtitle=subtitle,
        footer=footer,
        figsize=figsize,
        left_in=left_in,
        right_in=2.15,
        top_extra_in=0.28,
        bottom_extra_in=1.02,
    )
    ax = fig.add_axes(
        [
            margins["left"],
            margins["bottom"],
            margins["right"] - margins["left"],
            margins["top"] - margins["bottom"],
        ]
    )

    colors = list(
        cmap_colors
        or ["#FDF2F8", "#FBCFE8", "#F472B6", "#DB2777", "#9D174D", "#500724"]
    )
    cmap = mcolors.LinearSegmentedColormap.from_list("editorial_burgundy", colors, N=256)

    im = ax.imshow(norm_mat, aspect="auto", cmap=cmap, vmin=0, vmax=100, interpolation="nearest")
    ax.grid(False)

    # Crisp white cell separators
    n_rows, n_cols = norm_mat.shape
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.1)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Major X ticks every 3 or 6 months
    step = max(1, n_cols // 8)
    tick_pos = list(range(0, n_cols, step))
    ax.set_xticks(tick_pos)
    ax.set_xticklabels([col_pretty[i] for i in tick_pos], rotation=0, fontsize=8.5)

    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels([str(idx) for idx in smoothed.index], fontsize=9.2, fontweight="bold", color=THEME["ink"])

    for spine in ax.spines.values():
        spine.set_visible(False)

    # Right margin Peak Month · Peak Rate annotations
    ax.text(
        n_cols - 0.1,
        -0.75,
        "PEAK MONTH · PEAK RATE",
        ha="left",
        va="bottom",
        fontsize=7.8,
        fontweight="bold",
        color=THEME["muted"],
        clip_on=False,
    )
    for r in range(n_rows):
        p_month = col_pretty[int(peak_idx[r])]
        p_rate = peak_rates[r]
        unit_suffix = f" {rate_unit}" if rate_unit else ""
        if p_rate >= 100.0 and abs(p_rate - round(p_rate)) < 0.05:
            rate_str = f"{int(round(p_rate)):,}"
        elif p_rate >= 10.0:
            rate_str = f"{p_rate:.1f}"
        else:
            rate_str = f"{p_rate:.2f}" if p_rate < 1.0 else f"{p_rate:.1f}"
        ax.text(
            n_cols - 0.1,
            r,
            f"{p_month} · {rate_str}{unit_suffix}",
            ha="left",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=THEME["ink_secondary"],
            clip_on=False,
        )

    # Compact horizontal colorbar below plot (inch-scaled so tall figures never collide with footer)
    fig_h = float(fig.get_size_inches()[1])
    cax_y = max(0.02, margins["bottom"] - 0.56 / fig_h)
    cax_h = min(0.022, 0.12 / fig_h)
    cax = fig.add_axes([margins["left"], cax_y, 0.24, cax_h])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.outline.set_edgecolor(THEME["border"])
    cbar.set_ticks([0, 50, 100])
    cbar.set_ticklabels(["0%", "50%", "100% (Peak)"])
    cbar.ax.tick_params(labelsize=8.0, colors=THEME["muted"], length=2)

    finalize_editorial_card(fig, filename, output_dir=output_dir)
    return fig


# ---------------------------------------------------------------------------
# 5. Diverging Log2 Bars (Team 3 & Team 16 style)
# ---------------------------------------------------------------------------

def plot_diverging_log2_bars(
    df: pd.DataFrame,
    *,
    label_col: str = "term",
    value_col: str = "log2_ratio",
    ci_low_col: str | None = "ci_low",
    ci_high_col: str | None = "ci_high",
    sig_col: str | None = None,
    show_ci_text: bool = True,
    left_label: str = "More in Baseline (< 0)",
    right_label: str = "More in Target (> 0)",
    left_color: str = "#DB2777",
    right_color: str = PALETTE["existential"],
    sort_values: bool = True,
    kicker: str = "FIGURE 5 · LOG2 PREVALENCE SHIFT",
    title: str = "Distinctive vocabulary shifted sharply across regimes",
    subtitle: str = "Log2 prevalence ratio comparing target vs. baseline corpora (0 = parity)",
    footer: str | None = None,
    filename: str | Path = "diverging_log2_bars.png",
    figsize: tuple[float, float] = (11.2, 7.2),
    output_dir: str | Path | None = None,
) -> Figure:
    """Horizontal diverging bar chart of log2 prevalence ratios with optional 95% CI whiskers and direct end labels."""
    work = df.copy()
    if sort_values:
        work = work.sort_values(value_col, ascending=True)

    has_ci = bool(ci_low_col and ci_high_col and ci_low_col in work.columns and ci_high_col in work.columns)
    has_sig = bool(sig_col and sig_col in work.columns)

    longest_lbl = max((len(str(v)) for v in work[label_col]), default=10)
    left_in = min(3.95, max(1.15, 0.35 + longest_lbl * 0.070))

    fig, margins = create_editorial_figure(
        kicker=kicker,
        title=title,
        subtitle=subtitle,
        footer=footer,
        figsize=figsize,
        left_in=left_in,
        right_in=0.62 if (has_ci and show_ci_text) else 0.55,
        top_extra_in=0.38,
        bottom_extra_in=0.52,
    )
    ax = fig.add_axes(
        [
            margins["left"],
            margins["bottom"],
            margins["right"] - margins["left"],
            margins["top"] - margins["bottom"],
        ]
    )

    vals = work[value_col].astype(float).to_numpy()
    labels = [str(x) for x in work[label_col]]
    y_pos = np.arange(len(labels))
    bar_colors = [left_color if v < 0 else right_color for v in vals]

    ax.barh(y_pos, vals, height=0.62, color=bar_colors, edgecolor="none", alpha=0.90, zorder=3)
    ax.axvline(0.0, color=THEME["ink_secondary"], linewidth=1.25, zorder=4)

    if has_ci:
        ci_lo = work[ci_low_col].astype(float).to_numpy()
        ci_hi = work[ci_high_col].astype(float).to_numpy()
        err_lo = np.maximum(0.0, vals - ci_lo)
        err_hi = np.maximum(0.0, ci_hi - vals)
        ax.errorbar(
            vals,
            y_pos,
            xerr=[err_lo, err_hi],
            fmt="none",
            ecolor=THEME["ink"],
            elinewidth=1.45,
            capsize=3.4,
            capthick=1.3,
            alpha=0.85,
            zorder=5,
        )
        max_abs = max(
            float(np.max(np.abs(vals))) if len(vals) else 1.0,
            float(np.max(np.abs(ci_lo))) if len(ci_lo) else 1.0,
            float(np.max(np.abs(ci_hi))) if len(ci_hi) else 1.0,
            0.25,
        )
    else:
        ci_lo = vals
        ci_hi = vals
        max_abs = max(float(np.max(np.abs(vals))) if len(vals) else 1.0, 0.25)

    pad = max_abs * (0.58 if (has_ci and show_ci_text) else (0.30 if has_ci else 0.24))
    ax.set_xlim(-(max_abs + pad), max_abs + pad)
    ax.set_ylim(-0.65, len(labels) + 0.35)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.2, fontweight="bold", color=THEME["ink"])
    ax.set_xlabel("Log₂ Prevalence Ratio", fontsize=9.5, fontweight="bold")
    ax.grid(axis="x", linestyle="--", color=THEME["grid"], alpha=0.8)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    def _sig_star(raw_sig: Any) -> str:
        if isinstance(raw_sig, (bool, np.bool_)):
            return "*" if bool(raw_sig) else ""
        if isinstance(raw_sig, (int, float, np.floating, np.integer)):
            p = float(raw_sig)
            if not np.isfinite(p):
                return ""
            if p < 0.001:
                return "***"
            if p < 0.01:
                return "**"
            if p < 0.05:
                return "*"
            return ""
        s = str(raw_sig).strip()
        return "" if s.lower() in {"", "nan", "none", "ns"} else s

    sig_vals = list(work[sig_col]) if has_sig else [""] * len(vals)

    # Direct numeric labels placed neatly outside the bar or CI whisker tip
    offset = max_abs * 0.028
    label_fs = 8.1 if (has_ci and show_ci_text) else 8.8
    for y, v, lo, hi, c, raw_s in zip(y_pos, vals, ci_lo, ci_hi, bar_colors, sig_vals):
        star = _sig_star(raw_s)
        if has_ci and show_ci_text:
            lbl_str = f"{v:+.2f}{star} [{lo:+.2f}, {hi:+.2f}]"
        else:
            lbl_str = f"{v:+.2f}{star}"
        if v < 0:
            anchor = min(v, lo) if has_ci else v
            tx = anchor - offset
            ha = "right"
        else:
            anchor = max(v, hi) if has_ci else v
            tx = anchor + offset
            ha = "left"
        ax.text(tx, y, lbl_str, ha=ha, va="center", fontsize=label_fs, fontweight="bold", color=c)

    # Directional headers above the two halves
    ax.text(-(max_abs * 0.06), len(labels) - 0.10, f"← {left_label}", ha="right", va="bottom", fontsize=9.0, fontweight="bold", color=left_color)
    ax.text(max_abs * 0.06, len(labels) - 0.10, f"{right_label} →", ha="left", va="bottom", fontsize=9.0, fontweight="bold", color=right_color)

    finalize_editorial_card(fig, filename, output_dir=output_dir)
    return fig


# ---------------------------------------------------------------------------
# 6. Paradox Paired Horizontal Bars (Team 4 "lifespan paradox" style)
# ---------------------------------------------------------------------------

def plot_paradox_paired_bars(
    df: pd.DataFrame,
    *,
    group_col: str = "group",
    metric1_col: str = "share_total",
    metric2_col: str = "share_fear",
    metric1_label: str = "Share of total AI volume (%)",
    metric2_label: str = "Share of explicit fear posts (%)",
    color1: str = PALETTE["neutral"],
    color2: str = PALETTE["economic"],
    sort_by: str | None = None,
    kicker: str = "FIGURE 6 · THE VOLUME–FEAR PARADOX",
    title: str = "High-volume domains do not generate proportional fear",
    subtitle: str = "Paired comparison of overall topic volume share vs. explicit anxiety share (%)",
    footer: str | None = None,
    filename: str | Path = "paradox_paired_bars.png",
    figsize: tuple[float, float] = (11.5, 6.8),
    output_dir: str | Path | None = None,
) -> Figure:
    """Paired horizontal bar chart comparing two contrasting shares per group with direct labels."""
    work = df.copy()
    if sort_by and sort_by in work.columns:
        work = work.sort_values(sort_by, ascending=True)
    else:
        work = work.iloc[::-1]  # keep caller top-to-bottom order

    longest_lbl = max((len(str(v)) for v in work[group_col]), default=10)
    left_in = min(2.4, max(1.15, 0.35 + longest_lbl * 0.072))

    fig, margins = create_editorial_figure(
        kicker=kicker,
        title=title,
        subtitle=subtitle,
        footer=footer,
        figsize=figsize,
        left_in=left_in,
        right_in=0.65,
        top_extra_in=0.38,
        bottom_extra_in=0.52,
    )
    ax = fig.add_axes(
        [
            margins["left"],
            margins["bottom"],
            margins["right"] - margins["left"],
            margins["top"] - margins["bottom"],
        ]
    )

    y_pos = np.arange(len(work))
    h = 0.34
    v1 = work[metric1_col].astype(float).to_numpy()
    v2 = work[metric2_col].astype(float).to_numpy()

    ax.barh(y_pos + h / 2, v1, height=h, color=color1, label=metric1_label, zorder=3)
    ax.barh(y_pos - h / 2, v2, height=h, color=color2, label=metric2_label, zorder=3)

    max_v = max(float(np.max(v1)) if len(v1) else 10.0, float(np.max(v2)) if len(v2) else 10.0)
    ax.set_xlim(0.0, max_v * 1.18)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([str(x) for x in work[group_col]], fontsize=9.4, fontweight="bold", color=THEME["ink"])
    ax.set_xlabel("Share (%)", fontsize=9.5, fontweight="bold")
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.grid(axis="x", linestyle="--", color=THEME["grid"], alpha=0.8)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)

    offset = max_v * 0.015
    for y, a, b in zip(y_pos, v1, v2):
        ax.text(a + offset, y + h / 2, f"{a:.1f}%", ha="left", va="center", fontsize=8.6, fontweight="bold", color=THEME["ink_secondary"])
        ax.text(b + offset, y - h / 2, f"{b:.1f}%", ha="left", va="center", fontsize=8.6, fontweight="bold", color=color2)

    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, frameon=False, handlelength=1.4, columnspacing=1.8)

    finalize_editorial_card(fig, filename, output_dir=output_dir)
    return fig


# ---------------------------------------------------------------------------
# 7. Editorial Streamgraph (FightClub "BRAINROT WORDS" style)
# ---------------------------------------------------------------------------

def plot_editorial_streamgraph(
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    categories: Sequence[str] | None = None,
    colors: Mapping[str, str] | Sequence[str] | None = None,
    events: Sequence[Mapping[str, Any]] | None = None,
    baseline: str = "sym",
    smooth_points: int = 320,
    kicker: str = "FIGURE 7 · NARRATIVE STREAMGRAPH",
    title: str = "Discourse volume surged around major model and policy milestones",
    subtitle: str = "Smoothed monthly volume stacked symmetrically; inline labels mark peak narrative thickness",
    footer: str | None = None,
    filename: str | Path = "editorial_streamgraph.png",
    figsize: tuple[float, float] = (13.0, 7.2),
    output_dir: str | Path | None = None,
) -> Figure:
    """Smooth spline-interpolated streamgraph with inline labels and pill event markers."""
    work = df.copy()
    if date_col in work.columns:
        dates = pd.to_datetime(work[date_col])
        work = work.drop(columns=[date_col])
    else:
        dates = pd.to_datetime(work.index)

    cats = list(categories) if categories is not None else list(work.columns)
    vals = work[cats].astype(float).to_numpy().T  # shape (n_cats, n_t)

    x_num = mdates.date2num(dates.to_numpy())
    x_dense = np.linspace(x_num[0], x_num[-1], smooth_points)
    y_dense = np.zeros((len(cats), smooth_points), dtype=float)

    for i in range(len(cats)):
        interp = PchipInterpolator(x_num, vals[i])
        y_dense[i] = np.clip(interp(x_dense), 0.0, None)

    total = np.sum(y_dense, axis=0)
    if baseline == "sym":
        y0 = -0.5 * total
    elif baseline == "wiggle":
        # Classic Byron & Wattenberg wiggle baseline approximation
        n = len(cats)
        weighted = np.zeros_like(total)
        for i in range(n):
            weighted += (n - i - 0.5) * y_dense[i]
        y0 = -weighted / (n + 1e-9)
    else:
        y0 = np.zeros_like(total)

    cum = np.vstack([y0, y0 + np.cumsum(y_dense, axis=0)])
    y_min = float(np.min(cum))
    y_max = float(np.max(cum))
    span = max(y_max - y_min, 1.0)

    if isinstance(colors, Mapping):
        cat_colors = [colors.get(c, DEFAULT_CLUSTER_COLORS[i % len(DEFAULT_CLUSTER_COLORS)]) for i, c in enumerate(cats)]
    elif colors is not None:
        cat_colors = list(colors)
    else:
        cat_colors = [DEFAULT_CLUSTER_COLORS[i % len(DEFAULT_CLUSTER_COLORS)] for i in range(len(cats))]

    fig, margins = create_editorial_figure(
        kicker=kicker,
        title=title,
        subtitle=subtitle,
        footer=footer,
        figsize=figsize,
        left_in=0.45,
        right_in=0.45,
        top_extra_in=0.52,
        bottom_extra_in=0.55,
    )
    ax = fig.add_axes(
        [
            margins["left"],
            margins["bottom"],
            margins["right"] - margins["left"],
            margins["top"] - margins["bottom"],
        ]
    )

    for i, cat in enumerate(cats):
        ax.fill_between(
            x_dense,
            cum[i],
            cum[i + 1],
            facecolor=cat_colors[i],
            edgecolor="#FFFFFF",
            linewidth=0.8,
            alpha=0.92,
            zorder=2,
        )
        # Place inline bold category label at the widest point of this stream
        thickness = cum[i + 1] - cum[i]
        best_idx = int(np.argmax(thickness[10:-10]) + 10) if smooth_points > 25 else int(np.argmax(thickness))
        if thickness[best_idx] > span * 0.095:
            mid_y = 0.5 * (cum[i, best_idx] + cum[i + 1, best_idx])
            ax.text(
                x_dense[best_idx],
                mid_y,
                str(cat),
                ha="center",
                va="center",
                fontsize=9.5,
                fontweight="bold",
                color=_contrast_text_color(cat_colors[i]),
                zorder=5,
            )

    # Vertical dashed event lines topped with staggered rounded pill boxes
    ax.set_ylim(y_min - span * 0.05, y_max + span * 0.28)
    if events:
        ev_sorted = sorted(events, key=lambda e: pd.to_datetime(e["date"]))
        last_x = -1e9
        tier = 0
        x_span = max(x_num[-1] - x_num[0], 1.0)
        for ev in ev_sorted:
            ev_x = float(mdates.date2num(pd.to_datetime(ev["date"])))
            if ev_x - last_x < x_span * 0.14:
                tier = (tier + 1) % 2
            else:
                tier = 0
            last_x = ev_x
            pill_y = y_max + span * (0.10 if tier == 0 else 0.21)
            ax.plot([ev_x, ev_x], [y_min, pill_y - span * 0.02], color=THEME["ink_secondary"], linestyle="--", linewidth=1.0, alpha=0.75, zorder=4)
            ax.text(
                ev_x,
                pill_y,
                str(ev["label"]),
                ha="center",
                va="center",
                fontsize=8.2,
                fontweight="bold",
                color=THEME["ink"],
                bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFFFFF", edgecolor=THEME["spine"], linewidth=0.9),
                zorder=6,
            )

    # Top-right mini color bar legend
    n_c = len(cats)
    leg_w = min(0.38, 0.075 * n_c)
    lax = fig.add_axes([margins["right"] - leg_w, margins["top"] + 0.02, leg_w, 0.032])
    _despine_all(lax)
    lax.set_xlim(0, n_c)
    lax.set_ylim(0, 1)
    for i, (cat, col) in enumerate(zip(cats, cat_colors)):
        lax.add_patch(Rectangle((i + 0.05, 0.55), 0.90, 0.40, facecolor=col, edgecolor="none"))
        lax.text(i + 0.5, 0.42, str(cat)[:11], ha="center", va="top", fontsize=7.2, fontweight="bold", color=THEME["subtitle"])

    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=10))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", linestyle="--", color=THEME["grid"], alpha=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(x_num[0], x_num[-1])

    finalize_editorial_card(fig, filename, output_dir=output_dir)
    return fig


# ---------------------------------------------------------------------------
# 8. Synchronized Two-Panel Event Timeline (Team 7 & Team 10 style)
# ---------------------------------------------------------------------------

def plot_synced_event_panels(
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    top_col: str = "macro_value",
    top_secondary_col: str | None = None,
    bottom_cols: str | Sequence[str] = "reddit_value",
    bottom_secondary_col: str | None = None,
    bottom_expected_col: str | None = None,
    top_label: str = "Macro Indicator",
    top_primary_label: str | None = None,
    top_secondary_label: str | None = None,
    bottom_label: str = "Reddit Discourse Share (%)",
    bottom_primary_label: str | None = None,
    bottom_secondary_label: str | None = None,
    bottom_expected_label: str = "Expected Baseline",
    top_color: str = "#334155",
    top_secondary_color: str = PALETTE["skepticism"],
    bottom_colors: Mapping[str, str] | Sequence[str] | None = None,
    bottom_secondary_color: str = PALETTE["social"],
    bottom_expected_color: str = THEME["muted"],
    peaks: Sequence[Mapping[str, Any]] | None = None,
    kicker: str = "FIGURE 8 · SYNCHRONIZED MACRO–REDDIT TIMELINE",
    title: str = "Reddit anxiety spikes track real-world shock events within days",
    subtitle: str = "Top: external macro series; Bottom: Reddit community signal with expected baseline",
    footer: str | None = None,
    filename: str | Path = "synced_event_panels.png",
    figsize: tuple[float, float] = (12.0, 7.5),
    output_dir: str | Path | None = None,
) -> Figure:
    """Two-panel shared-X timeline comparing a macro indicator with Reddit response and peak lines."""
    work = df.copy()
    dates = pd.to_datetime(work[date_col])
    x = mdates.date2num(dates.to_numpy())

    fig, margins = create_editorial_figure(
        kicker=kicker,
        title=title,
        subtitle=subtitle,
        footer=footer,
        figsize=figsize,
        left_in=0.80,
        right_in=0.75 if top_secondary_col else 0.45,
        top_extra_in=0.25,
        bottom_extra_in=0.55,
    )
    gs = GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[1.0, 1.15],
        hspace=0.28,
        left=margins["left"],
        right=margins["right"],
        top=margins["top"],
        bottom=margins["bottom"],
    )
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1], sharex=ax_top)

    # Top panel
    y_top = work[top_col].astype(float).to_numpy()
    l1, = ax_top.plot(x, y_top, color=top_color, lw=2.2, label=top_primary_label or top_col, zorder=3)
    ax_top.fill_between(x, 0, y_top, color=top_color, alpha=0.10, zorder=2)
    ax_top.set_ylabel(top_label, fontsize=9.2, fontweight="bold")
    ax_top.set_ylim(0, float(np.nanmax(y_top)) * 1.24)
    if top_secondary_col and top_secondary_col in work.columns:
        ax_top_r = ax_top.twinx()
        ax_top_r.spines["top"].set_visible(False)
        ax_top_r.spines["left"].set_visible(False)
        ax_top_r.spines["right"].set_visible(True)
        ax_top_r.spines["right"].set_color(THEME["spine"])
        ax_top_r.grid(False)
        y_top2 = work[top_secondary_col].astype(float).to_numpy()
        l2, = ax_top_r.plot(x, y_top2, color=top_secondary_color, lw=2.0, linestyle="-", label=top_secondary_label or top_secondary_col, zorder=4)
        ax_top_r.set_ylabel(top_secondary_label or top_secondary_col, fontsize=8.8, fontweight="bold", color=top_secondary_color)
        ax_top_r.tick_params(axis="y", colors=top_secondary_color)
        ax_top_r.set_ylim(0, float(np.nanmax(y_top2)) * 1.24)
        ax_top.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="lower left", bbox_to_anchor=(0.0, 1.01), frameon=False, ncol=2)
    elif top_primary_label:
        ax_top.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), frameon=False)
    plt.setp(ax_top.get_xticklabels(), visible=False)

    # Bottom panel (single line + optional baseline/comparison OR stacked breakdown)
    if isinstance(bottom_cols, str):
        y_bot = work[bottom_cols].astype(float).to_numpy()
        b_col = (
            bottom_colors[0]
            if isinstance(bottom_colors, (list, tuple)) and bottom_colors
            else PALETTE["economic"]
        )
        ax_bot.plot(x, y_bot, color=b_col, lw=2.4, label=bottom_primary_label or bottom_cols, zorder=4)
        ax_bot.fill_between(x, 0, y_bot, color=b_col, alpha=0.10, zorder=2)
        bot_max = float(np.nanmax(y_bot))
        n_leg_cols = 1
        if bottom_secondary_col and bottom_secondary_col in work.columns:
            y_bot2 = work[bottom_secondary_col].astype(float).to_numpy()
            ax_bot.plot(x, y_bot2, color=bottom_secondary_color, lw=2.3, linestyle="-", label=bottom_secondary_label or bottom_secondary_col, zorder=4)
            bot_max = max(bot_max, float(np.nanmax(y_bot2)))
            n_leg_cols += 1
        if bottom_expected_col and bottom_expected_col in work.columns:
            y_exp = work[bottom_expected_col].astype(float).to_numpy()
            ax_bot.plot(x, y_exp, color=bottom_expected_color, lw=1.8, linestyle="--", label=bottom_expected_label, zorder=3)
            bot_max = max(bot_max, float(np.nanmax(y_exp)))
            n_leg_cols += 1
        ax_bot.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), frameon=False, ncol=n_leg_cols, fontsize=8.4)
    else:
        b_cols = list(bottom_cols)
        if isinstance(bottom_colors, Mapping):
            b_palette = [bottom_colors.get(c, DEFAULT_CLUSTER_COLORS[i % len(DEFAULT_CLUSTER_COLORS)]) for i, c in enumerate(b_cols)]
        elif bottom_colors is not None:
            b_palette = list(bottom_colors)
        else:
            b_palette = [DEFAULT_CLUSTER_COLORS[i % len(DEFAULT_CLUSTER_COLORS)] for i in range(len(b_cols))]
        y_stack = [work[c].astype(float).to_numpy() for c in b_cols]
        ax_bot.stackplot(x, *y_stack, labels=b_cols, colors=b_palette, alpha=0.85, zorder=3)
        ax_bot.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=min(len(b_cols), 4), frameon=False)
        bot_max = float(np.nanmax(np.sum(y_stack, axis=0)))

    ax_bot.set_ylabel(bottom_label, fontsize=9.2, fontweight="bold")
    ax_bot.set_ylim(0, bot_max * 1.24)

    # Auto-detect peak only when peaks is None (passing peaks=[] suppresses floating callout boxes)
    if peaks is None:
        top_p_idx = int(np.nanargmax(y_top))
        peak_list = [
            {
                "date": dates.iloc[top_p_idx],
                "panel": "top",
                "label": f"peak {dates.iloc[top_p_idx].strftime('%b %Y')}: {_format_num(y_top[top_p_idx])}",
                "color": top_color,
            }
        ]
    else:
        peak_list = list(peaks)

    for pk in peak_list:
        px = float(mdates.date2num(pd.to_datetime(pk["date"])))
        p_col = pk.get("color", PALETTE["economic"])
        for a in (ax_top, ax_bot):
            a.axvline(px, color=p_col, linestyle="--", lw=1.2, alpha=0.75, zorder=5)
        target_ax = ax_top if pk.get("panel", "top") == "top" else ax_bot
        y_frac = float(pk.get("y_frac", 0.93))
        ty = target_ax.get_ylim()[1] * y_frac
        target_ax.text(
            px,
            ty,
            str(pk.get("label", "")),
            ha=str(pk.get("ha", "center")),
            va="top",
            fontsize=8.2,
            fontweight="bold",
            color=THEME["ink"],
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor=p_col, linewidth=1.0),
            zorder=6,
        )

    ax_bot.xaxis_date()
    ax_bot.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=10))
    ax_bot.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax_bot.set_xlim(x[0], x[-1])

    finalize_editorial_card(fig, filename, output_dir=output_dir)
    return fig


# ---------------------------------------------------------------------------
# 9. Shaded Event Small Multiples (Team 9 style)
# ---------------------------------------------------------------------------

def plot_shaded_event_multiples(
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    series_cols: Sequence[str] | None = None,
    event_windows: Sequence[Mapping[str, Any]] | None = None,
    ncols: int = 3,
    color: str = PALETTE["social"],
    shade_color: str = "#FDE047",
    shade_alpha: float = 0.35,
    sharey: bool = False,
    y_label: str = "Rate",
    kicker: str = "FIGURE 9 · MULTI-SERIES CRISIS WINDOWS",
    title: str = "Real-world crisis windows trigger synchronized surges across communities",
    subtitle: str = "Yellow bands denote verified external shock windows across individual time series",
    footer: str | None = None,
    filename: str | Path = "shaded_event_multiples.png",
    figsize: tuple[float, float] = (13.0, 7.6),
    output_dir: str | Path | None = None,
) -> Figure:
    """Grid of 6–8 small-multiple time series with shaded event windows."""
    work = df.copy()
    dates = pd.to_datetime(work[date_col])
    x = mdates.date2num(dates.to_numpy())
    cols = list(series_cols) if series_cols is not None else [c for c in work.columns if c != date_col]
    n_panels = len(cols)
    nrows = math.ceil(n_panels / ncols)

    fig, margins = create_editorial_figure(
        kicker=kicker,
        title=title,
        subtitle=subtitle,
        footer=footer,
        figsize=figsize,
        left_in=0.72,
        right_in=0.40,
        top_extra_in=0.42,
        bottom_extra_in=0.55,
    )
    gs = GridSpec(
        nrows,
        ncols,
        figure=fig,
        hspace=0.38,
        wspace=0.22,
        left=margins["left"],
        right=margins["right"],
        top=margins["top"],
        bottom=margins["bottom"],
    )

    axes: list[Axes] = []
    global_max = max(float(work[cols].max().max()), 1e-6) if sharey else None

    for idx, col in enumerate(cols):
        r, c = divmod(idx, ncols)
        ax = fig.add_subplot(gs[r, c])
        axes.append(ax)

        if event_windows:
            for w_idx, win in enumerate(event_windows):
                ws = mdates.date2num(pd.to_datetime(win["start"]))
                we = mdates.date2num(pd.to_datetime(win["end"]))
                lbl = str(win.get("label", "Event Window")) if (idx == 0 and w_idx == 0) else None
                ax.axvspan(ws, we, color=shade_color, alpha=shade_alpha, zorder=1, label=lbl)

        y = work[col].astype(float).to_numpy()
        ax.plot(x, y, color=color, lw=1.9, zorder=3)
        ax.fill_between(x, 0, y, color=color, alpha=0.10, zorder=2)
        ax.set_title(str(col), fontsize=9.8, fontweight="bold", loc="left", pad=6)
        ax.set_ylim(0, (global_max * 1.15) if global_max else max(float(np.nanmax(y)) * 1.18, 1e-3))
        ax.set_xlim(x[0], x[-1])
        ax.xaxis_date()
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

        if c == 0:
            ax.set_ylabel(y_label, fontsize=8.5)
        if r < nrows - 1:
            plt.setp(ax.get_xticklabels(), visible=False)

    # Hide unused grid slots if n_panels doesn't fill rectangle
    for extra in range(n_panels, nrows * ncols):
        r, c = divmod(extra, ncols)
        ax_empty = fig.add_subplot(gs[r, c])
        ax_empty.axis("off")

    if event_windows and axes:
        window_names = " · ".join(str(w.get("label", "")) for w in event_windows if w.get("label"))
        legend_lbl = f"Shaded Crisis Windows ({window_names})" if window_names else "Shaded Crisis Windows"
        patch = Rectangle((0, 0), 1, 1, facecolor=shade_color, alpha=min(0.65, shade_alpha + 0.15))
        axes[0].legend([patch], [legend_lbl], loc="lower left", bbox_to_anchor=(0.0, 1.12), frameon=False, fontsize=8.8)

    finalize_editorial_card(fig, filename, output_dir=output_dir)
    return fig


# ---------------------------------------------------------------------------
# 10. Alluvial / Sankey Flow Diagram (Team 5 & Team 15 style)
# ---------------------------------------------------------------------------

def plot_alluvial_sankey(
    flows: pd.DataFrame | Sequence[Mapping[str, Any]],
    *,
    source_col: str = "source",
    target_col: str = "target",
    value_col: str = "value",
    source_colors: Mapping[str, str] | None = None,
    target_colors: Mapping[str, str] | None = None,
    highlight_flow: tuple[str, str] | None = None,
    callout_text: str | None = None,
    show_pct: bool = True,
    kicker: str = "FIGURE 10 · DISCOURSE TRANSITION FLOW",
    title: str = "Most baseline skepticism transitions into pragmatic adaptation",
    subtitle: str = "Alluvial flow connecting initial framing categories (left) to downstream outcomes (right)",
    footer: str | None = None,
    filename: str | Path = "alluvial_sankey.png",
    figsize: tuple[float, float] = (12.0, 7.2),
    output_dir: str | Path | None = None,
) -> Figure:
    """Pure-matplotlib cubic Bezier (CURVE4) alluvial ribbon diagram with exact counts/percentages."""
    fdf = pd.DataFrame(flows) if not isinstance(flows, pd.DataFrame) else flows.copy()
    fdf[value_col] = fdf[value_col].astype(float)
    total_flow = max(float(fdf[value_col].sum()), 1e-9)

    sources = list(fdf.groupby(source_col, sort=False)[value_col].sum().sort_values(ascending=False).index)
    targets = list(fdf.groupby(target_col, sort=False)[value_col].sum().sort_values(ascending=False).index)

    src_totals = fdf.groupby(source_col)[value_col].sum().to_dict()
    dst_totals = fdf.groupby(target_col)[value_col].sum().to_dict()

    s_cmap = dict(source_colors or {})
    t_cmap = dict(target_colors or {})
    for i, s in enumerate(sources):
        s_cmap.setdefault(s, DEFAULT_CLUSTER_COLORS[i % len(DEFAULT_CLUSTER_COLORS)])
    for i, t in enumerate(targets):
        t_cmap.setdefault(t, DEFAULT_CLUSTER_COLORS[(i + 2) % len(DEFAULT_CLUSTER_COLORS)])

    fig, margins = create_editorial_figure(
        kicker=kicker,
        title=title,
        subtitle=subtitle,
        footer=footer,
        figsize=figsize,
        left_in=0.45,
        right_in=0.45,
        top_extra_in=0.18,
        bottom_extra_in=0.15,
    )
    ax = fig.add_axes(
        [
            margins["left"],
            margins["bottom"],
            margins["right"] - margins["left"],
            margins["top"] - margins["bottom"],
        ]
    )
    _despine_all(ax)

    gap_src = total_flow * 0.035
    gap_dst = total_flow * 0.035
    max_span = max(
        total_flow + gap_src * max(len(sources) - 1, 0),
        total_flow + gap_dst * max(len(targets) - 1, 0),
    )

    # Compute node y-intervals top-to-bottom
    def _layout_nodes(nodes: list[str], totals: dict[str, float], gap: float) -> dict[str, tuple[float, float]]:
        used = sum(totals[n] for n in nodes) + gap * max(len(nodes) - 1, 0)
        cursor = max_span - (max_span - used) * 0.5
        bounds: dict[str, tuple[float, float]] = {}
        for n in nodes:
            h = totals[n]
            bounds[n] = (cursor - h, cursor)
            cursor -= h + gap
        return bounds

    src_bounds = _layout_nodes(sources, src_totals, gap_src)
    dst_bounds = _layout_nodes(targets, dst_totals, gap_dst)

    src_cursors = {s: src_bounds[s][1] for s in sources}
    dst_cursors = {t: dst_bounds[t][1] for t in targets}

    x_left, x_right = 0.24, 0.76
    bar_w = 0.028
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-max_span * 0.04, max_span * 1.04)

    # Sort flows consistently by source then target
    fdf_sorted = fdf.copy()
    fdf_sorted["_s_ord"] = fdf_sorted[source_col].map({s: i for i, s in enumerate(sources)})
    fdf_sorted["_t_ord"] = fdf_sorted[target_col].map({t: i for i, t in enumerate(targets)})
    fdf_sorted = fdf_sorted.sort_values(["_s_ord", "_t_ord"])

    callout_pos: tuple[float, float] | None = None
    callout_color = PALETTE["economic"]

    for _, row in fdf_sorted.iterrows():
        s = row[source_col]
        t = row[target_col]
        val = float(row[value_col])
        if val <= 0:
            continue

        sy1 = src_cursors[s]
        sy0 = sy1 - val
        src_cursors[s] = sy0

        dy1 = dst_cursors[t]
        dy0 = dy1 - val
        dst_cursors[t] = dy0

        is_hi = highlight_flow is not None and (s, t) == highlight_flow
        cx = 0.5 * (x_left + x_right)
        verts = [
            (x_left + bar_w, sy1),
            (cx, sy1),
            (cx, dy1),
            (x_right - bar_w, dy1),
            (x_right - bar_w, dy0),
            (cx, dy0),
            (cx, sy0),
            (x_left + bar_w, sy0),
            (x_left + bar_w, sy1),
        ]
        codes = [
            MplPath.MOVETO,
            MplPath.CURVE4,
            MplPath.CURVE4,
            MplPath.CURVE4,
            MplPath.LINETO,
            MplPath.CURVE4,
            MplPath.CURVE4,
            MplPath.CURVE4,
            MplPath.CLOSEPOLY,
        ]
        col = s_cmap[s]
        patch = PathPatch(
            MplPath(verts, codes),
            facecolor=col,
            edgecolor=THEME["ink"] if is_hi else "#FFFFFF",
            linewidth=1.4 if is_hi else 0.4,
            alpha=0.72 if is_hi else (0.28 if highlight_flow else 0.45),
            zorder=4 if is_hi else 2,
        )
        ax.add_patch(patch)

        if is_hi:
            callout_pos = (0.5, 0.25 * (sy0 + sy1 + dy0 + dy1))
            callout_color = col

    # Draw node bars & labels
    for s in sources:
        y0, y1 = src_bounds[s]
        ax.add_patch(Rectangle((x_left, y0), bar_w, y1 - y0, facecolor=s_cmap[s], edgecolor="#FFFFFF", lw=1.0, zorder=5))
        pct = src_totals[s] / total_flow * 100.0
        meta = f"{_format_num(src_totals[s], 0)} ({pct:.1f}%)" if show_pct else _format_num(src_totals[s], 0)
        ax.text(x_left - 0.015, 0.5 * (y0 + y1), f"{s}\n{meta}", ha="right", va="center", fontsize=9.0, fontweight="bold", color=THEME["ink"], linespacing=1.25)

    for t in targets:
        y0, y1 = dst_bounds[t]
        ax.add_patch(Rectangle((x_right - bar_w, y0), bar_w, y1 - y0, facecolor=t_cmap[t], edgecolor="#FFFFFF", lw=1.0, zorder=5))
        pct = dst_totals[t] / total_flow * 100.0
        meta = f"{_format_num(dst_totals[t], 0)} ({pct:.1f}%)" if show_pct else _format_num(dst_totals[t], 0)
        ax.text(x_right + 0.015, 0.5 * (y0 + y1), f"{t}\n{meta}", ha="left", va="center", fontsize=9.0, fontweight="bold", color=THEME["ink"], linespacing=1.25)

    if callout_text and callout_pos is not None:
        ax.text(
            callout_pos[0],
            callout_pos[1],
            callout_text,
            ha="center",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color=THEME["ink"],
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#FFFFFF", edgecolor=callout_color, linewidth=1.6),
            zorder=8,
        )

    finalize_editorial_card(fig, filename, output_dir=output_dir)
    return fig


# ---------------------------------------------------------------------------
# 11. Shared-Author Community Network (Team 15 & Team 16 style)
# ---------------------------------------------------------------------------

def plot_community_network(
    nodes: pd.DataFrame | Sequence[Mapping[str, Any]],
    edges: pd.DataFrame | Sequence[Mapping[str, Any]],
    *,
    node_id_col: str = "id",
    size_col: str = "active_authors",
    cluster_col: str = "cluster",
    label_col: str | None = None,
    src_col: str = "source",
    dst_col: str = "target",
    weight_col: str = "shared_users",
    cluster_colors: Mapping[str, str] | None = None,
    top_edge_labels: int = 8,
    pos: Mapping[Any, tuple[float, float]] | None = None,
    seed: int = 42,
    kicker: str = "FIGURE 11 · SHARED-AUTHOR COMMUNITY NETWORK",
    title: str = "A dense core of cross-posting users bridges adjacent subreddits",
    subtitle: str = "Node area proportional to active users; edge width & pill labels show shared active authors",
    footer: str | None = None,
    filename: str | Path = "community_network.png",
    figsize: tuple[float, float] = (12.0, 7.8),
    output_dir: str | Path | None = None,
) -> Figure:
    """Cluster-colored network with size-scaled nodes, edge-weight pills, and peripheral isolates."""
    ndf = pd.DataFrame(nodes) if not isinstance(nodes, pd.DataFrame) else nodes.copy()
    edf = pd.DataFrame(edges) if not isinstance(edges, pd.DataFrame) else edges.copy()

    node_ids = list(ndf[node_id_col])
    idx_map = {nid: i for i, nid in enumerate(node_ids)}
    n_nodes = len(node_ids)

    if size_col not in ndf.columns:
        raise ValueError(
            f"Empirical size column '{size_col}' missing from nodes DataFrame (no synthetic fallback allowed)."
        )
    sizes = pd.to_numeric(ndf[size_col], errors="coerce").to_numpy(dtype=float)
    if np.any(~np.isfinite(sizes)) or np.any(sizes <= 0):
        raise ValueError(f"Empirical size column '{size_col}' must contain strictly positive finite values.")
    clusters = [str(c) for c in ndf[cluster_col]] if cluster_col in ndf.columns else ["Core"] * n_nodes
    labels = [str(x) for x in ndf[label_col]] if (label_col and label_col in ndf.columns) else [str(x) for x in node_ids]

    unique_clusters = list(dict.fromkeys(clusters))
    c_map = dict(cluster_colors or {})
    for i, cl in enumerate(unique_clusters):
        c_map.setdefault(cl, DEFAULT_CLUSTER_COLORS[i % len(DEFAULT_CLUSTER_COLORS)])

    # Adjacency & connected vs isolated nodes
    deg = np.zeros(n_nodes, dtype=int)
    valid_edges: list[tuple[int, int, float]] = []
    for _, row in edf.iterrows():
        u, v, w = row[src_col], row[dst_col], float(row[weight_col])
        if u in idx_map and v in idx_map and u != v and w > 0:
            iu, iv = idx_map[u], idx_map[v]
            valid_edges.append((iu, iv, w))
            deg[iu] += 1
            deg[iv] += 1

    # Deterministic cluster-aware force layout for connected core + outer ring for isolates
    coords = np.zeros((n_nodes, 2), dtype=float)
    if pos is not None:
        for i, nid in enumerate(node_ids):
            coords[i] = pos[nid]
    else:
        conn_idx = [i for i in range(n_nodes) if deg[i] > 0]
        iso_idx = [i for i in range(n_nodes) if deg[i] == 0]

        # Seed connected nodes deterministically near cluster centroids on a wide horizontal ellipse
        cl_angles = {cl: 2 * np.pi * k / max(len(unique_clusters), 1) for k, cl in enumerate(unique_clusters)}
        for pos_k, i in enumerate(conn_idx):
            det_offset = ((pos_k % 7) - 3) * 0.11
            ang = cl_angles[clusters[i]] + det_offset
            coords[i] = [1.05 * np.cos(ang), 0.70 * np.sin(ang)]

        if len(conn_idx) > 1:
            max_w = max((w for _, _, w in valid_edges), default=1.0)
            k_opt = 1.25 / math.sqrt(len(conn_idx))
            for step in range(280):
                temp = 0.16 * (1.0 - step / 280.0)
                disp = np.zeros((n_nodes, 2), dtype=float)
                # Strong inverse-distance repulsion among connected nodes
                for a_pos, ia in enumerate(conn_idx):
                    for ib in conn_idx[a_pos + 1 :]:
                        delta = coords[ia] - coords[ib]
                        dist = max(float(np.linalg.norm(delta)), 0.04)
                        force = (k_opt * k_opt) / dist
                        vec = (delta / dist) * force
                        disp[ia] += vec
                        disp[ib] -= vec
                # Balanced attraction along weighted edges
                for iu, iv, w in valid_edges:
                    delta = coords[iu] - coords[iv]
                    dist = max(float(np.linalg.norm(delta)), 0.04)
                    w_scale = 0.32 + 0.38 * (w / max_w)
                    force = (dist * dist) / k_opt * w_scale
                    vec = (delta / dist) * force
                    disp[iu] -= vec
                    disp[iv] += vec
                # Mild centering pull + step update
                for ia in conn_idx:
                    disp[ia] -= coords[ia] * 0.05
                    d_len = max(float(np.linalg.norm(disp[ia])), 1e-6)
                    coords[ia] += (disp[ia] / d_len) * min(d_len, temp)

            # Align principal axis horizontally via SVD so chains fill wide cards cleanly
            c_pts = coords[conn_idx] - coords[conn_idx].mean(axis=0)
            if len(conn_idx) >= 3:
                _, _, vt = np.linalg.svd(c_pts, full_matrices=False)
                c_pts = c_pts @ vt.T
            # Normalize each axis cleanly to fill wide canvas without collapsing
            x_span = max(float(np.ptp(c_pts[:, 0])), 1e-3)
            y_span = max(float(np.ptp(c_pts[:, 1])), 1e-3)
            scale_x = 2.95 if n_nodes >= 16 else 2.15
            scale_y = 1.70 if n_nodes >= 16 else 1.25
            c_pts[:, 0] = (c_pts[:, 0] / x_span) * scale_x
            c_pts[:, 1] = (c_pts[:, 1] / y_span) * scale_y

            # Pairwise minimum-distance separation pass to avoid overlapping labels/nodes
            min_sep = 0.50 if n_nodes >= 16 else 0.44
            for _ in range(50):
                moved = False
                for a_pos in range(len(conn_idx)):
                    for b_pos in range(a_pos + 1, len(conn_idx)):
                        delta = c_pts[a_pos] - c_pts[b_pos]
                        dist = float(np.linalg.norm(delta))
                        if dist < min_sep:
                            push_dir = delta / max(dist, 1e-4)
                            if dist < 1e-4:
                                push_dir = np.array([1.0, 0.35])
                            shift = push_dir * (min_sep - dist) * 0.52
                            c_pts[a_pos] += shift
                            c_pts[b_pos] -= shift
                            moved = True
                if not moved:
                    break
            c_pts -= c_pts.mean(axis=0)
            coords[conn_idx] = c_pts

        # Place isolated peripheral nodes cleanly outside connected hull without overlap
        if iso_idx:
            conn_pts = coords[conn_idx] if conn_idx else np.zeros((1, 2))
            max_x = float(np.max(conn_pts[:, 0])) + 0.55
            for k, i_node in enumerate(iso_idx):
                coords[i_node] = [max_x, (k - 0.5 * (len(iso_idx) - 1)) * 0.55]

    fig, margins = create_editorial_figure(
        kicker=kicker,
        title=title,
        subtitle=subtitle,
        footer=footer,
        figsize=figsize,
        left_in=0.35,
        right_in=0.35,
        top_extra_in=0.25,
        bottom_extra_in=0.25,
    )
    ax = fig.add_axes(
        [
            margins["left"],
            margins["bottom"],
            margins["right"] - margins["left"],
            margins["top"] - margins["bottom"],
        ]
    )
    _despine_all(ax)

    # Edges scaled by shared users
    max_w = max((w for _, _, w in valid_edges), default=1.0)
    edges_sorted = sorted(valid_edges, key=lambda e: e[2])
    for iu, iv, w in edges_sorted:
        frac = w / max_w
        lw = 0.8 + 5.2 * frac
        alpha = 0.22 + 0.55 * frac
        ax.plot(
            [coords[iu, 0], coords[iv, 0]],
            [coords[iu, 1], coords[iv, 1]],
            color=THEME["muted"],
            linewidth=lw,
            alpha=alpha,
            zorder=2,
        )

    # Precompute node label positions so edge pills never collide with nodes or node labels
    max_s = max(float(np.max(sizes)), 1.0)
    node_areas = 240.0 + 1450.0 * (sizes / max_s)
    node_colors = [c_map[c] for c in clusters]
    label_specs: list[tuple[float, float, str]] = []
    for i, lbl in enumerate(labels):
        r_offset = 0.065 + 0.055 * math.sqrt(sizes[i] / max_s)
        incident_vecs = []
        for iu, iv, _ in valid_edges:
            if iu == i:
                incident_vecs.append(coords[iv] - coords[i])
            elif iv == i:
                incident_vecs.append(coords[iu] - coords[i])
        place_below = False
        if incident_vecs:
            mean_dir = np.mean([v / max(float(np.linalg.norm(v)), 1e-6) for v in incident_vecs], axis=0)
            if mean_dir[1] > 0.25:
                place_below = True
        ly_above = float(coords[i, 1] + r_offset)
        ly_below = float(coords[i, 1] - r_offset)
        # Check clearance against all other node centers so long labels never graze neighbor circles
        def _min_node_dist(y_cand: float) -> float:
            dists = [
                math.hypot((coords[i, 0] - coords[k, 0]) * 0.65, y_cand - coords[k, 1])
                for k in range(n_nodes) if k != i
            ]
            return min(dists) if dists else 1.0
        if place_below and _min_node_dist(ly_below) < 0.24 and _min_node_dist(ly_above) > _min_node_dist(ly_below):
            place_below = False
        elif (not place_below) and _min_node_dist(ly_above) < 0.24 and _min_node_dist(ly_below) > _min_node_dist(ly_above):
            place_below = True
        ly = ly_below if place_below else ly_above
        va = "top" if place_below else "bottom"
        label_specs.append((float(coords[i, 0]), ly, va))

    # Top edge pills: select up to top_edge_labels strongest edges whose midpoint clears nodes & labels
    placed_pills: list[tuple[float, float]] = []
    if top_edge_labels > 0:
        for iu, iv, w in reversed(edges_sorted):
            if len(placed_pills) >= top_edge_labels:
                break
            mx = 0.5 * (coords[iu, 0] + coords[iv, 0])
            my = 0.5 * (coords[iu, 1] + coords[iv, 1])
            if any(math.hypot(mx - coords[k, 0], my - coords[k, 1]) < 0.22 for k in range(n_nodes)):
                continue
            if any(math.hypot(mx - lx, my - ly) < 0.24 for lx, ly, _ in label_specs):
                continue
            if any(math.hypot(mx - px, my - py) < 0.22 for px, py in placed_pills):
                continue
            placed_pills.append((mx, my))
            ax.text(
                mx,
                my,
                _format_num(w, 0),
                ha="center",
                va="center",
                fontsize=7.8,
                fontweight="bold",
                color=THEME["ink"],
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=THEME["spine"], linewidth=0.8),
                zorder=5,
            )

    # Nodes
    ax.scatter(
        coords[:, 0],
        coords[:, 1],
        s=node_areas,
        c=node_colors,
        edgecolors="#FFFFFF",
        linewidths=2.0,
        alpha=0.95,
        zorder=4,
    )

    # Node labels
    for i, lbl in enumerate(labels):
        lx, ly, va = label_specs[i]
        ax.text(
            lx,
            ly,
            lbl,
            ha="center",
            va=va,
            fontsize=8.6,
            fontweight="bold",
            color=THEME["ink"],
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.82),
            zorder=6,
        )

    x_pad = 0.28
    ax.set_xlim(float(coords[:, 0].min()) - x_pad, float(coords[:, 0].max()) + x_pad)
    ax.set_ylim(float(coords[:, 1].min()) - 0.22, float(coords[:, 1].max()) + 0.28)
    ax.set_aspect("equal")

    # Cluster legend
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=cl, markerfacecolor=c_map[cl], markersize=8.5)
        for cl in unique_clusters
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.00), ncol=min(len(handles), 5), frameon=False)

    finalize_editorial_card(fig, filename, output_dir=output_dir)
    return fig


# ---------------------------------------------------------------------------
# 12. Calibration Dumbbell + 95% CI (Team 8 style)
# ---------------------------------------------------------------------------

def plot_calibration_dumbbell_ci(
    df: pd.DataFrame,
    *,
    label_col: str = "category",
    raw_col: str = "raw_pct",
    corr_col: str = "corrected_pct",
    ci_low_col: str = "ci_low",
    ci_high_col: str = "ci_high",
    raw_label: str = "Raw Lexicon / Model Share",
    corr_label: str = "Bias-Corrected Share (95% CI)",
    raw_color: str = PALETTE["neutral"],
    corr_color: str = PALETTE["social"],
    sort_by_corrected: bool = True,
    kicker: str = "FIGURE 12 · HUMAN VALIDATION CALIBRATION",
    title: str = "Human calibration corrects systematic overcounting in automated labels",
    subtitle: str = "Comparison of raw classifier output vs. bias-corrected prevalence with 95% confidence intervals",
    footer: str | None = None,
    filename: str | Path = "calibration_dumbbell_ci.png",
    figsize: tuple[float, float] = (11.5, 6.8),
    output_dir: str | Path | None = None,
) -> Figure:
    """Horizontal dumbbell plot comparing raw estimates against bias-corrected 95% CIs."""
    work = df.copy()
    if sort_by_corrected:
        work = work.sort_values(corr_col, ascending=True)

    longest_lbl = max((len(str(v)) for v in work[label_col]), default=10)
    left_in = min(3.35, max(1.15, 0.35 + longest_lbl * 0.070))

    fig, margins = create_editorial_figure(
        kicker=kicker,
        title=title,
        subtitle=subtitle,
        footer=footer,
        figsize=figsize,
        left_in=left_in,
        right_in=0.65,
        top_extra_in=0.38,
        bottom_extra_in=0.52,
    )
    ax = fig.add_axes(
        [
            margins["left"],
            margins["bottom"],
            margins["right"] - margins["left"],
            margins["top"] - margins["bottom"],
        ]
    )

    y_pos = np.arange(len(work))
    raw_v = work[raw_col].astype(float).to_numpy()
    corr_v = work[corr_col].astype(float).to_numpy()
    ci_lo = work[ci_low_col].astype(float).to_numpy()
    ci_hi = work[ci_high_col].astype(float).to_numpy()
    row_labels = [str(x) for x in work[label_col]]

    for y, rlbl, rv, cv, lo, hi in zip(y_pos, row_labels, raw_v, corr_v, ci_lo, ci_hi):
        is_exp = "exploratory" in rlbl.lower()
        row_corr_col = THEME["muted"] if is_exp else corr_color
        row_ls = "--" if is_exp else "-"
        # Connecting dumbbell line
        ax.plot([rv, cv], [y, y], color=THEME["spine"], lw=2.2, zorder=2)
        # 95% CI horizontal bar
        ax.plot([lo, hi], [y, y], color=row_corr_col, lw=3.2, linestyle=row_ls, alpha=0.85, solid_capstyle="round", zorder=3)
        ax.plot([lo, lo], [y - 0.11, y + 0.11], color=row_corr_col, lw=1.5, zorder=3)
        ax.plot([hi, hi], [y - 0.11, y + 0.11], color=row_corr_col, lw=1.5, zorder=3)

        # Raw dot with % above
        ax.scatter([rv], [y], s=78, color=raw_color, edgecolors="#FFFFFF", linewidths=1.2, zorder=4)
        ax.text(rv, y + 0.18, f"{rv:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=THEME["muted"])

        # Corrected dot with bold % placed cleanly without colliding with raw dot
        ax.scatter([cv], [y], s=92, color=row_corr_col, edgecolors="#FFFFFF", linewidths=1.4, zorder=5)
        max_ref = max(float(np.max(ci_hi)), float(np.max(raw_v)), 10.0)
        lbl_pad = max_ref * 0.020
        if rv > hi and (rv - hi) < max_ref * 0.10:
            if lo > max_ref * 0.14:
                tx, ty, ha, va = lo - lbl_pad, y, "right", "center"
            else:
                tx, ty, ha, va = cv, y - 0.19, "center", "top"
        else:
            tx, ty, ha, va = hi + lbl_pad, y, "left", "center"
        ax.text(
            tx,
            ty,
            f"{cv:.1f}%",
            ha=ha,
            va=va,
            fontsize=9.2,
            fontweight="bold",
            color=row_corr_col,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.92),
            zorder=6,
        )

    max_x = max(float(np.max(raw_v)), float(np.max(ci_hi)), 10.0)
    ax.set_xlim(0.0, max_x * 1.18)
    ax.set_ylim(-0.6, len(work) - 0.35)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(row_labels, fontsize=9.2, fontweight="bold", color=THEME["ink"])
    for tick_lbl, rlbl in zip(ax.get_yticklabels(), row_labels):
        if "exploratory" in rlbl.lower():
            tick_lbl.set_color(THEME["muted"])
    ax.set_xlabel("Estimated Share (%)", fontsize=9.5, fontweight="bold")
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.grid(axis="x", linestyle="--", color=THEME["grid"], alpha=0.8)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)

    h1 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=raw_color, markersize=8.5, label=raw_label)
    h2 = plt.Line2D([0], [0], marker="o", color=corr_color, lw=2.5, markerfacecolor=corr_color, markersize=8.5, label=corr_label)
    ax.legend(handles=[h1, h2], loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, frameon=False)

    finalize_editorial_card(fig, filename, output_dir=output_dir)
    return fig


# ---------------------------------------------------------------------------
# 13a. Event Study Heatmap centered at 1.0 = no change (Team 6 style)
# ---------------------------------------------------------------------------

def plot_event_study_heatmap(
    df: pd.DataFrame,
    *,
    row_col: str | None = None,
    pval_matrix: pd.DataFrame | np.ndarray | None = None,
    cell_text_matrix: pd.DataFrame | np.ndarray | None = None,
    event_time_zero: str | int = 0,
    center_value: float = 1.0,
    vmin: float | None = None,
    vmax: float | None = None,
    fmt: str = ".2f",
    cbar_label: str = "Rate Ratio (1.0 = no change)",
    kicker: str = "FIGURE 13 · EVENT-STUDY DYNAMICS",
    title: str = "Post-shock activity surges immediately at t = 0 before decaying",
    subtitle: str = "Relative rate ratio across event-time windows normalized to pre-event baseline (1.0 = no change)",
    footer: str | None = None,
    filename: str | Path = "event_study_heatmap.png",
    figsize: tuple[float, float] = (12.0, 6.8),
    output_dir: str | Path | None = None,
) -> Figure:
    """Diverging heatmap centered at 1.0 = no change with optional placebo significance stars and t=0 marker."""
    work = df.copy()
    if row_col is not None:
        work = work.set_index(row_col)

    mat = work.astype(float).to_numpy()
    cols = list(work.columns)
    rows = [str(r) for r in work.index]

    def _align_matrix(extra: pd.DataFrame | np.ndarray | None) -> np.ndarray | None:
        if extra is None:
            return None
        if isinstance(extra, pd.DataFrame):
            if set(work.index).issubset(set(extra.index)) and set(work.columns).issubset(set(extra.columns)):
                return extra.loc[work.index, work.columns].to_numpy()
            return extra.to_numpy()
        arr = np.asarray(extra)
        if arr.shape != mat.shape:
            raise ValueError(f"Annotation matrix shape {arr.shape} does not match heatmap shape {mat.shape}.")
        return arr

    p_mat = _align_matrix(pval_matrix)
    ct_mat = _align_matrix(cell_text_matrix)

    lo = float(np.nanmin(mat)) if vmin is None else vmin
    hi = float(np.nanmax(mat)) if vmax is None else vmax
    lo = min(lo, center_value - 0.1)
    hi = max(hi, center_value + 0.1)

    longest_lbl = max((len(r) for r in rows), default=10)
    left_in = min(2.5, max(1.15, 0.35 + longest_lbl * 0.072))

    fig, margins = create_editorial_figure(
        kicker=kicker,
        title=title,
        subtitle=subtitle,
        footer=footer,
        figsize=figsize,
        left_in=left_in,
        right_in=0.85,
        top_extra_in=0.30,
        bottom_extra_in=0.65,
    )
    ax = fig.add_axes(
        [
            margins["left"],
            margins["bottom"],
            margins["right"] - margins["left"],
            margins["top"] - margins["bottom"],
        ]
    )

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "event_div",
        ["#1D4ED8", "#93C5FD", "#F8FAFC", "#FDA4AF", "#BE123C"],
        N=256,
    )
    norm = mcolors.TwoSlopeNorm(vmin=lo, vcenter=center_value, vmax=hi)
    im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm)
    ax.grid(False)

    n_rows, n_cols = mat.shape
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.4)
    ax.tick_params(which="minor", bottom=False, left=False)

    for r in range(n_rows):
        for c in range(n_cols):
            val = mat[r, c]
            rgba = cmap(norm(center_value if np.isnan(val) else val))
            hex_c = mcolors.to_hex(rgba)
            if ct_mat is not None:
                cell_str = str(ct_mat[r, c])
            elif np.isnan(val):
                cell_str = ""
            else:
                star = ""
                if p_mat is not None:
                    p_val = float(p_mat[r, c])
                    if np.isfinite(p_val):
                        if p_val < 0.001:
                            star = "***"
                        elif p_val < 0.01:
                            star = "**"
                        elif p_val < 0.05:
                            star = "*"
                cell_str = f"{format(val, fmt)}{star}"
            ax.text(
                c,
                r,
                cell_str,
                ha="center",
                va="center",
                fontsize=8.5 if (p_mat is not None or ct_mat is not None) else 8.8,
                fontweight="bold",
                color=_contrast_text_color(hex_c),
            )

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels([str(c) for c in cols], fontsize=9.0, fontweight="bold")
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(rows, fontsize=9.2, fontweight="bold", color=THEME["ink"])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Mark t=0 boundary if present
    zero_idx = None
    for idx, col in enumerate(cols):
        if col == event_time_zero or str(col) in {str(event_time_zero), "t=0", "t0", "0"}:
            zero_idx = idx
            break
    if zero_idx is not None:
        ax.axvline(zero_idx - 0.5, color=THEME["ink"], linestyle="--", linewidth=1.8, zorder=5)
        ax.text(zero_idx - 0.5, -0.62, "Event (t = 0)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=THEME["ink"])

    cax = fig.add_axes([margins["right"] + 0.015, margins["bottom"], 0.018, margins["top"] - margins["bottom"]])
    cbar = fig.colorbar(im, cax=cax)
    cbar.outline.set_edgecolor(THEME["border"])
    cbar.set_label(cbar_label, fontsize=8.8, fontweight="bold", color=THEME["subtitle"])

    finalize_editorial_card(fig, filename, output_dir=output_dir)
    return fig


# ---------------------------------------------------------------------------
# 13b. Two-Panel 95% Thread-Bootstrap CI Forest Plot (Team 5 style)
# ---------------------------------------------------------------------------

def plot_bootstrap_forest(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    *,
    label_col: str = "label",
    est_col: str = "estimate",
    low_col: str = "ci_low",
    high_col: str = "ci_high",
    left_title: str = "Panel A · Effect on Engagement",
    right_title: str = "Panel B · Effect on Framing Shift",
    ref_value: float = 0.0,
    left_color: str = PALETTE["social"],
    right_color: str = PALETTE["economic"],
    x_label: str = "Bootstrap Estimate (95% CI)",
    kicker: str = "FIGURE 14 · THREAD-BOOTSTRAP EFFECT ESTIMATES",
    title: str = "Thread-level bootstrap confirms robust positive shifts across subgroups",
    subtitle: str = "Point estimates and 95% thread-clustered bootstrap confidence intervals across two outcomes",
    footer: str | None = None,
    filename: str | Path = "bootstrap_forest.png",
    figsize: tuple[float, float] = (12.8, 6.8),
    output_dir: str | Path | None = None,
) -> Figure:
    """Two-panel forest plot with 95% thread-bootstrap CI bars and numeric CI columns."""
    longest_lbl = max(
        max((len(str(v)) for v in left_df[label_col]), default=8),
        max((len(str(v)) for v in right_df[label_col]), default=8),
    )
    left_in = min(2.3, max(1.15, 0.35 + longest_lbl * 0.070))

    fig, margins = create_editorial_figure(
        kicker=kicker,
        title=title,
        subtitle=subtitle,
        footer=footer,
        figsize=figsize,
        left_in=left_in,
        right_in=0.45,
        top_extra_in=0.30,
        bottom_extra_in=0.55,
    )
    gs = GridSpec(
        1,
        2,
        figure=fig,
        wspace=0.34,
        left=margins["left"],
        right=margins["right"],
        top=margins["top"],
        bottom=margins["bottom"],
    )

    panels = [
        (fig.add_subplot(gs[0, 0]), left_df.iloc[::-1].reset_index(drop=True), left_title, left_color, True),
        (fig.add_subplot(gs[0, 1]), right_df.iloc[::-1].reset_index(drop=True), right_title, right_color, False),
    ]

    for ax, pdf, p_title, p_col, show_ylabels in panels:
        y_pos = np.arange(len(pdf))
        est = pdf[est_col].astype(float).to_numpy()
        lo = pdf[low_col].astype(float).to_numpy()
        hi = pdf[high_col].astype(float).to_numpy()

        ax.axvline(ref_value, color=THEME["ink_secondary"], linestyle="--", lw=1.2, zorder=2)
        for y, e, l, h in zip(y_pos, est, lo, hi):
            ax.plot([l, h], [y, y], color=p_col, lw=2.6, solid_capstyle="round", zorder=3)
            ax.scatter([e], [y], s=76, color=p_col, edgecolors="#FFFFFF", linewidths=1.2, zorder=4)

        xmin = min(float(np.min(lo)), ref_value)
        xmax = max(float(np.max(hi)), ref_value)
        span = max(xmax - xmin, 0.2)
        ax.set_xlim(xmin - span * 0.10, xmax + span * 0.58)
        ax.set_ylim(-0.6, len(pdf) - 0.35)

        text_x = xmax + span * 0.08
        for y, e, l, h in zip(y_pos, est, lo, hi):
            ci_str = f"{e:+.2f} [{l:+.2f}, {h:+.2f}]" if ref_value == 0.0 else f"{e:.2f} [{l:.2f}, {h:.2f}]"
            ax.text(text_x, y, ci_str, ha="left", va="center", fontsize=8.4, fontweight="bold", color=THEME["ink_secondary"])

        ax.set_title(p_title, loc="left", fontsize=10.2, fontweight="bold", pad=8)
        ax.set_xlabel(x_label, fontsize=9.0, fontweight="bold")
        ax.set_yticks(y_pos)
        if show_ylabels:
            ax.set_yticklabels([str(v) for v in pdf[label_col]], fontsize=9.1, fontweight="bold", color=THEME["ink"])
        else:
            ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", linestyle="--", color=THEME["grid"], alpha=0.8)
        ax.grid(axis="y", visible=False)

    finalize_editorial_card(fig, filename, output_dir=output_dir)
    return fig


# ---------------------------------------------------------------------------
# 13c. Forensic Bot Investigation (Team 6 two-panel style)
# ---------------------------------------------------------------------------

def plot_forensic_bot_investigation(
    first_responder_df: pd.DataFrame,
    latency_data: Mapping[str, Mapping[str, Any]],
    *,
    responder_col: str = "group",
    pct_col: str = "pct",
    color_col: str = "color",
    latency_unit: str = "minutes",
    left_title: str = "Who answers first?",
    right_title: str = "Minutes until first comment: with vs. without bots",
    kicker: str = "FIGURE 15 · FORENSIC BOT INVESTIGATION",
    title: str = "Automated accounts capture early replies and compress response latency",
    subtitle: str = "Left: share of threads receiving first reply by account type; Right: log-scale response time distribution",
    footer: str | None = None,
    filename: str | Path = "forensic_bot_investigation.png",
    figsize: tuple[float, float] = (12.8, 6.5),
    output_dir: str | Path | None = None,
) -> Figure:
    """Two-panel forensic bot chart: first-responder share bars + empirical 50-bin log-scale step histograms."""
    if not latency_data:
        raise ValueError("latency_data must be a non-empty mapping of empirical pre-binned latency_log50 series.")

    fdf = first_responder_df.iloc[::-1].reset_index(drop=True)
    longest_lbl = max((len(str(v)) for v in fdf[responder_col]), default=10)
    left_in = min(2.2, max(1.10, 0.35 + longest_lbl * 0.070))

    fig, margins = create_editorial_figure(
        kicker=kicker,
        title=title,
        subtitle=subtitle,
        footer=footer,
        figsize=figsize,
        left_in=left_in,
        right_in=0.45,
        top_extra_in=0.30,
        bottom_extra_in=0.58,
    )
    gs = GridSpec(
        1,
        2,
        figure=fig,
        width_ratios=[0.92, 1.18],
        wspace=0.28,
        left=margins["left"],
        right=margins["right"],
        top=margins["top"],
        bottom=margins["bottom"],
    )
    ax_l = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[0, 1])

    # Left Panel: horizontal bar chart
    y_pos = np.arange(len(fdf))
    pcts = fdf[pct_col].astype(float).to_numpy()
    if color_col in fdf.columns:
        bar_cols = [str(c) for c in fdf[color_col]]
    else:
        bar_cols = [
            PALETTE["economic"] if "bot" in str(g).lower() else PALETTE["neutral"]
            for g in fdf[responder_col]
        ]

    ax_l.barh(y_pos, pcts, height=0.58, color=bar_cols, zorder=3)
    max_p = max(float(np.max(pcts)), 10.0)
    ax_l.set_xlim(0.0, max_p * 1.22)
    ax_l.set_yticks(y_pos)
    ax_l.set_yticklabels([str(g) for g in fdf[responder_col]], fontsize=9.2, fontweight="bold", color=THEME["ink"])
    ax_l.set_xlabel("Share of First Comments (%)", fontsize=9.2, fontweight="bold")
    ax_l.xaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax_l.set_title(left_title, loc="left", fontsize=10.5, fontweight="bold", pad=8)
    ax_l.grid(axis="x", linestyle="--", color=THEME["grid"], alpha=0.8)
    ax_l.grid(axis="y", visible=False)
    ax_l.tick_params(axis="y", length=0)

    for y, p, c in zip(y_pos, pcts, bar_cols):
        ax_l.text(p + max_p * 0.02, y, f"{p:.1f}%", ha="left", va="center", fontsize=9.2, fontweight="bold", color=c)

    # Right Panel: strict empirical 50-bin log-scale step-histogram (no synthetic sampling fallback)
    series_colors = [PALETTE["economic"], PALETTE["social"], PALETTE["everyday"], PALETTE["skepticism"]]
    series_styles = ["-", "--", "-.", ":"]

    parsed_series: list[tuple[str, np.ndarray, np.ndarray, float]] = []
    for name, spec in latency_data.items():
        if not isinstance(spec, Mapping) or "edges" not in spec or "shares" not in spec:
            raise ValueError(
                f"Latency series '{name}' must be an empirical pre-binned dict with 'edges', 'shares', and 'median' "
                "(synthetic sampling fallback removed)."
            )
        edges = np.asarray(spec["edges"], dtype=float)
        shares = np.asarray(spec["shares"], dtype=float)
        if edges.ndim != 1 or shares.ndim != 1 or len(edges) != len(shares) + 1 or len(shares) == 0:
            raise ValueError(
                f"Latency series '{name}' has invalid shapes: edges={edges.shape}, shares={shares.shape}."
            )
        if "median" not in spec or not np.isfinite(float(spec["median"])):
            raise ValueError(f"Latency series '{name}' must include a finite empirical 'median'.")
        parsed_series.append((name, edges, shares, float(spec["median"])))

    x_lo = min(float(np.min(edges)) for _, edges, _, _ in parsed_series)
    x_hi = max(float(np.max(edges)) for _, edges, _, _ in parsed_series)
    peak_share = 0.0
    for idx, (name, edges, shares, med) in enumerate(parsed_series):
        col = series_colors[idx % len(series_colors)]
        ls = series_styles[idx % len(series_styles)]
        med_str = f"{med:.3f}" if med < 0.1 else f"{med:.1f}"
        ax_r.stairs(
            shares,
            edges,
            color=col,
            linestyle=ls,
            linewidth=2.2,
            label=f"{name} (median {med_str} {latency_unit})",
            zorder=4,
        )
        ax_r.stairs(shares, edges, fill=True, color=col, alpha=0.08 if idx == 0 else 0.10, zorder=2)
        peak_share = max(peak_share, float(np.max(shares)))

    ax_r.set_xscale("log")
    ax_r.set_xlim(x_lo, x_hi)
    ax_r.set_ylim(0.0, max(peak_share * 1.24, 5.0))
    ax_r.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax_r.set_xlabel(f"Time until first comment ({latency_unit}, log scale)", fontsize=9.2, fontweight="bold")
    ax_r.set_ylabel("Share of threads (%)", fontsize=9.2, fontweight="bold")
    ax_r.set_title(right_title, loc="left", fontsize=10.5, fontweight="bold", pad=8)
    ax_r.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=THEME["border"], fontsize=8.5)
    ax_r.grid(True, which="major", linestyle="--", color=THEME["grid"], alpha=0.8)

    finalize_editorial_card(fig, filename, output_dir=output_dir)
    return fig

