"""Shared presentation-quality style for DataFest 2026 ASA slideshow figures.

Every plotting module should call ``apply_presentation_style()`` once at the
top of its ``main()`` and use the helpers here for titles, saving, and colour
palettes so that every figure looks cohesive on the projected slides.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import seaborn as sns


# ---------------------------------------------------------------------------
# Colour palettes
# ---------------------------------------------------------------------------

# Five-cluster palette – high contrast, colourblind-safe-ish, slide-friendly
CLUSTER_COLORS: dict[str, str] = {
    "C1": "#1B9E77",  # deep teal
    "C2": "#E07B39",  # warm coral
    "C3": "#5778A4",  # slate blue
    "C4": "#D4507A",  # rose
    "C5": "#8AB062",  # olive green
}

CLUSTER_ORDER: list[str] = ["C1", "C2", "C3", "C4", "C5"]

# Sequential palette for continuous hue variables
SEQ_PALETTE = "mako"

# Diverging palette for heatmaps
DIV_CMAP = "RdBu_r"

# Accent colour for bar charts / single-series
ACCENT_PRIMARY = "#2563EB"       # rich blue
ACCENT_SECONDARY = "#7C3AED"    # violet
ACCENT_TERTIARY = "#0F766E"     # dark teal

# Background
FIGURE_FACECOLOR = "#FAFBFC"
AXES_FACECOLOR = "#FAFBFC"

# ---------------------------------------------------------------------------
# Typography helpers
# ---------------------------------------------------------------------------

_PREFERRED_FONTS = ["Inter", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]


def _best_font() -> str:
    available = {f.name for f in fm.fontManager.ttflist}
    for candidate in _PREFERRED_FONTS:
        if candidate in available:
            return candidate
    return "DejaVu Sans"


# ---------------------------------------------------------------------------
# Master style applicator
# ---------------------------------------------------------------------------

def apply_presentation_style() -> None:
    """Apply a unified, slide-ready Seaborn / Matplotlib style."""
    font = _best_font()

    sns.set_theme(style="white", font=font)

    mpl.rcParams.update(
        {
            # Figure
            "figure.facecolor": FIGURE_FACECOLOR,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.25,
            "savefig.facecolor": FIGURE_FACECOLOR,
            # Axes
            "axes.facecolor": AXES_FACECOLOR,
            "axes.titlesize": 18,
            "axes.titleweight": "bold",
            "axes.titlepad": 18,
            "axes.labelsize": 13,
            "axes.labelweight": "medium",
            "axes.labelpad": 10,
            "axes.linewidth": 0.8,
            "axes.edgecolor": "#CBD5E1",
            "axes.spines.top": False,
            "axes.spines.right": False,
            # Ticks
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "xtick.color": "#64748B",
            "ytick.color": "#64748B",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            # Legend
            "legend.fontsize": 10.5,
            "legend.title_fontsize": 11,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#E2E8F0",
            "legend.fancybox": True,
            # Grid – off by default, add per-plot if needed
            "axes.grid": False,
            # Font
            "font.family": "sans-serif",
            "font.sans-serif": [font],
            "font.size": 11,
        }
    )


# ---------------------------------------------------------------------------
# Title / subtitle helper
# ---------------------------------------------------------------------------

def add_title_subtitle(
    ax: plt.Axes,
    title: str,
    subtitle: str | None = None,
    *,
    title_size: float = 17,
    subtitle_size: float = 11.5,
    subtitle_color: str = "#64748B",
    pad: float = 28,
) -> None:
    """Set a bold title and an optional muted subtitle on *ax*."""
    ax.set_title(title, fontsize=title_size, fontweight="bold", pad=pad, loc="center")
    if subtitle:
        ax.text(
            0.5,
            1.005,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=subtitle_size,
            color=subtitle_color,
            style="italic",
        )


def add_suptitle_subtitle(
    fig: plt.Figure,
    title: str,
    subtitle: str | None = None,
    *,
    title_size: float = 18,
    subtitle_size: float = 11.5,
    subtitle_color: str = "#64748B",
    y_title: float = 1.01,
    y_sub: float = 0.975,
) -> None:
    """Add a figure-level suptitle + subtitle (for multi-axes layouts)."""
    fig.suptitle(title, fontsize=title_size, fontweight="bold", y=y_title)
    if subtitle:
        fig.text(
            0.5,
            y_sub,
            subtitle,
            ha="center",
            fontsize=subtitle_size,
            color=subtitle_color,
            style="italic",
        )


# ---------------------------------------------------------------------------
# Save helper
# ---------------------------------------------------------------------------

def save_figure(fig: plt.Figure, path: Path | str, *, dpi: int = 300) -> None:
    """Save a figure with presentation-quality settings and close it."""
    fig.savefig(
        path,
        dpi=dpi,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
        edgecolor="none",
    )
    plt.close(fig)


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------

def cluster_palette(labels: Sequence[str] | None = None) -> dict[str, str] | list[str]:
    """Return the cluster colour palette as a dict or ordered list."""
    if labels is None:
        return CLUSTER_COLORS.copy()
    return [CLUSTER_COLORS.get(str(label), "#94A3B8") for label in labels]


def annotate_centroid(
    ax: plt.Axes,
    x: float,
    y: float,
    label: str,
    *,
    fontsize: float = 9,
    box_color: str = "white",
    text_color: str = "#1E293B",
) -> None:
    """Place a rounded-box label near a cluster centroid."""
    ax.annotate(
        label,
        xy=(x, y),
        xytext=(6, 5),
        textcoords="offset points",
        fontsize=fontsize,
        fontweight="bold",
        color=text_color,
        bbox=dict(
            boxstyle="round,pad=0.25",
            facecolor=box_color,
            edgecolor="#94A3B8",
            alpha=0.92,
            linewidth=0.6,
        ),
        zorder=10,
    )


def soft_grid(ax: plt.Axes, axis: str = "both", color: str = "#E2E8F0", lw: float = 0.6) -> None:
    """Add a subtle reference grid."""
    ax.grid(True, axis=axis, color=color, linewidth=lw, alpha=0.7)
    ax.set_axisbelow(True)
