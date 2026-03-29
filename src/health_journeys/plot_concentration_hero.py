"""
Hero concentration figure – "10% of patients drive 50% of encounters"

Produces a dramatic Lorenz-style area chart with gradient fill, bold callout
annotations, and a clean dark-on-light aesthetic optimised for projection.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import numpy as np

from health_journeys.plot_style import (
    FIGURE_FACECOLOR,
    apply_presentation_style,
    save_figure,
)


def main() -> None:
    apply_presentation_style()

    # ── Data (from datafest_utilization_cut_summary.csv) ──────────────
    pct_patients  = np.array([0, 1, 2, 5, 10, 20, 50, 100])
    pct_encounters = np.array([0, 11.46, 18.68, 33.72, 49.81, 68.95, 92.46, 100])

    # Smooth Lorenz curve via interpolation
    from scipy.interpolate import PchipInterpolator
    interp = PchipInterpolator(pct_patients, pct_encounters)
    xs = np.linspace(0, 100, 500)
    ys = interp(xs)

    # ── Figure ────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(13, 8.5))
    fig.patch.set_facecolor(FIGURE_FACECOLOR)
    ax.set_facecolor(FIGURE_FACECOLOR)

    # Diagonal equality line
    ax.plot([0, 100], [0, 100], ls="--", color="#CBD5E1", lw=1.2, zorder=1,
            label="Perfect equality")

    # ── Gradient-filled Lorenz area ───────────────────────────────────
    # Build vertical gradient by layering thin horizontal bands
    n_bands = 200
    for i in range(n_bands):
        y_lo = (i / n_bands) * 100
        y_hi = ((i + 1) / n_bands) * 100
        t = i / n_bands
        # Gradient from light teal → deep indigo
        r = 0.09 + (1 - t) * 0.80
        g = 0.45 + (1 - t) * 0.48
        b = 0.82 + (1 - t) * 0.15
        a = 0.28 + t * 0.42

        mask = (ys >= y_lo) & (ys <= y_hi)
        if mask.any():
            ax.fill_between(
                xs, np.maximum(ys, y_lo), np.minimum(ys, y_hi),
                where=(ys >= y_lo),
                color=(r, g, b, a),
                linewidth=0,
                zorder=2,
            )

    # Main Lorenz curve line
    ax.plot(xs, ys, color="#1E3A5F", lw=3.5, zorder=5, solid_capstyle="round")

    # ── Highlight the 10 → 50 region ─────────────────────────────────
    hero_x = xs[xs <= 10]
    hero_y = interp(hero_x)

    # Accent fill for 0-10% patient band
    ax.fill_between(hero_x, 0, hero_y, color="#E11D48", alpha=0.18, zorder=3)
    ax.fill_betweenx(
        np.linspace(0, interp(10), 200), 0, 10,
        color="#E11D48", alpha=0.10, zorder=3,
    )

    # Vertical + horizontal reference lines at 10/50
    ax.plot([10, 10], [0, interp(10)], color="#E11D48", lw=2.0, ls="-",
            zorder=6, alpha=0.85)
    ax.plot([0, 10], [interp(10), interp(10)], color="#E11D48", lw=2.0, ls="-",
            zorder=6, alpha=0.85)

    # Connecting dot at intersection
    ax.scatter([10], [interp(10)], s=120, color="#E11D48", zorder=8,
              edgecolor="white", linewidth=2.5)

    # ── Data-point dots along the curve ───────────────────────────────
    for px, py in zip(pct_patients[1:-1], pct_encounters[1:-1]):
        ax.scatter(px, py, s=60, color="#1E3A5F", zorder=7,
                  edgecolor="white", linewidth=1.5)

    # ── THE BIG CALLOUT ───────────────────────────────────────────────
    callout_text = "10% of patients\ngenerate ~50%\nof all encounters"
    ax.annotate(
        callout_text,
        xy=(10, interp(10)),
        xytext=(54, 22),
        fontsize=24,
        fontweight="bold",
        color="#1E293B",
        ha="center",
        va="center",
        linespacing=1.45,
        arrowprops=dict(
            arrowstyle="->,head_width=0.45,head_length=0.35",
            color="#E11D48",
            lw=2.5,
            connectionstyle="arc3,rad=0.2",
        ),
        bbox=dict(
            boxstyle="round,pad=0.7",
            facecolor="white",
            edgecolor="#E11D48",
            linewidth=2,
            alpha=0.95,
        ),
        path_effects=[pe.withStroke(linewidth=0, foreground="white")],
        zorder=12,
    )

    # ── Secondary callouts ────────────────────────────────────────────
    secondary_callouts = [
        (1, 11.46, "Top 1%  :  11% of encounters"),
        (5, 33.72, "Top 5%  :  34%"),
        (20, 68.95, "Top 20%  :  69%"),
        (50, 92.46, "Top 50%  :  92%"),
    ]
    for px, py, txt in secondary_callouts:
        ax.annotate(
            txt,
            xy=(px, py),
            xytext=(px + 12, py - 7),
            fontsize=13,
            fontweight="medium",
            color="#475569",
            ha="left",
            arrowprops=dict(
                arrowstyle="->,head_width=0.25",
                color="#94A3B8",
                lw=1.2,
                connectionstyle="arc3,rad=0.15",
            ),
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor="white",
                edgecolor="#CBD5E1",
                linewidth=0.8,
                alpha=0.9,
            ),
            zorder=11,
        )

    # ── Inequality gap annotation ─────────────────────────────────────
    gap_x = 76
    gap_y_curve = interp(gap_x)
    gap_y_diag = gap_x
    ax.annotate(
        "",
        xy=(gap_x, gap_y_curve),
        xytext=(gap_x, gap_y_diag),
        arrowprops=dict(
            arrowstyle="<->",
            color="#94A3B8",
            lw=1.5,
        ),
        zorder=6,
    )
    ax.text(
        gap_x + 2, (gap_y_curve + gap_y_diag) / 2,
        "Inequality\ngap",
        fontsize=13, color="#94A3B8", fontstyle="italic",
        ha="left", va="center",
    )

    # ── Axis styling ──────────────────────────────────────────────────
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Cumulative % of Patients  (ranked by encounter count)",
                  fontsize=17, fontweight="medium", labelpad=12)
    ax.set_ylabel("Cumulative % of All Encounters",
                  fontsize=17, fontweight="medium", labelpad=12)

    ax.set_xticks([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    ax.set_xticklabels(["0%", "10%", "20%", "30%", "40%", "50%",
                        "60%", "70%", "80%", "90%", "100%"])
    ax.set_yticks([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    ax.set_yticklabels(["0%", "10%", "20%", "30%", "40%", "50%",
                        "60%", "70%", "80%", "90%", "100%"])
    ax.tick_params(axis="both", labelsize=14)

    # Soft grid
    ax.grid(True, color="#E2E8F0", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)

    # Spines
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_color("#CBD5E1")
        ax.spines[spine].set_linewidth(0.8)

    # ── Title / subtitle ─────────────────────────────────────────────
    ax.set_title(
        "Healthcare Encounters Are Heavily Concentrated",
        fontsize=28, fontweight="bold", pad=28, loc="center",
    )
    ax.text(
        0.5, 1.005,
        "A small fraction of patients accounts for a disproportionate share of total encounter volume.",
        transform=ax.transAxes,
        ha="center", va="bottom",
        fontsize=15, color="#64748B", style="italic",
    )

    # ── Save ──────────────────────────────────────────────────────────
    out_dir = Path("outputs/figures/utilization")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Save perfectly crisp vector formats for Keynote/PowerPoint
    svg_path = out_dir / "encounter_concentration_hero.svg"
    pdf_path = out_dir / "encounter_concentration_hero.pdf"
    fig.savefig(svg_path, bbox_inches="tight", facecolor=fig.get_facecolor(), edgecolor="none")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor=fig.get_facecolor(), edgecolor="none")
    
    # Also save an ultra-high resolution (1200 dpi) PNG
    hires_png = out_dir / "encounter_concentration_hero_ultra.png"
    fig.savefig(hires_png, dpi=1200, bbox_inches="tight", facecolor=fig.get_facecolor(), edgecolor="none")
    
    out_path = out_dir / "encounter_concentration_hero.png"
    save_figure(fig, out_path, dpi=600)
    print(f"[concentration_hero] Saved Vector SVG → {svg_path}", flush=True)
    print(f"[concentration_hero] Saved Vector PDF → {pdf_path}", flush=True)
    print(f"[concentration_hero] Saved Ultra PNG → {hires_png}", flush=True)


if __name__ == "__main__":
    main()
