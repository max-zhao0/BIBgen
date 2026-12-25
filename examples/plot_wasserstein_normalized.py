"""Poster plot: per-variable 1D Wasserstein distance for one model, normalized to each variable's scale.

Each distance is divided by the width of that variable's physical range (the same ranges
plot_comparison.py hands to ComparisonAnalyzer), so the bar reads as "the generated distribution
is shifted by X% of the variable's span". This puts energy [GeV], angles, and lengths [mm] on one axis.

(The Pareto plots in analyze_ablation.py min-max normalize *across models*; that is undefined for a
single model, hence range normalization here.)

Usage:
    python examples/plot_wasserstein_normalized.py examples/plots/v9_medium_with_logtimes/wasserstein_distances.csv \
        --out examples/plots/v9_medium_with_logtimes/wasserstein_normalized
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

# Poster palette ("Custom 4") -- same as plot_diffusion_cartoon.py
GOLD = "#E3AA3B"
BLUE = "#2D69F6"
ORANGE = "#E27F52"

# Must match the ranges in plot_comparison.py (ComparisonAnalyzer(...))
RANGES = {
    "energy": (-0.0005, 0.005),
    "phi": (-1.0, 1.0),
    "eta": (-1.3, 1.3),
    "s": (1800, 2250),
    "z": (-2800, 2800),
    "time": (0, 15000),
}

LABELS = {
    "energy": "Energy",
    "phi": r"$\phi$",
    "eta": r"$\eta$",
    "s": r"$s$",
    "z": r"$z$",
    "time": "Time",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", help="wasserstein_distances.csv from plot_comparison.py")
    p.add_argument("--out", default=None, help="output path without extension (default: next to the CSV)")
    p.add_argument("--bg", default="black")
    p.add_argument("--ink", default=GOLD, help="colour for text and axes")
    p.add_argument("--bar", default=BLUE, help="bar colour")
    p.add_argument("--title", default=None, help="title (default: none -- poster caption usually covers it)")
    p.add_argument("--transparent", action="store_true")
    p.add_argument("--dpi", type=int, default=400)
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    if df["tag"].nunique() != 1:
        raise ValueError(f"expected one tag in {args.csv}, found {df['tag'].unique()}")
    missing = set(df["variable"]) - set(RANGES)
    if missing:
        raise ValueError(f"no range defined for {missing}")

    df["span"] = df["variable"].map(lambda v: RANGES[v][1] - RANGES[v][0])
    df["normalized"] = df["wasserstein_distance"] / df["span"]
    df = df.iloc[::-1]  # barh draws bottom-up; keep CSV order top-down

    ink = args.ink
    fig, ax = plt.subplots(figsize=(7, 4.2), facecolor=args.bg)
    ax.set_facecolor(args.bg)

    y = np.arange(len(df))
    ax.barh(y, df["normalized"], height=0.6, color=args.bar, zorder=3)
    for yi, v in zip(y, df["normalized"]):
        ax.text(v, yi, f"  {100 * v:.2f}%", va="center", ha="left", color=ink, fontsize=12)

    ax.set_yticks(y)
    ax.set_yticklabels([LABELS.get(v, v) for v in df["variable"]], fontsize=14)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    ax.set_xlim(0, df["normalized"].max() * 1.3)
    ax.set_xlabel("Wasserstein distance / variable range", fontsize=13)

    ax.tick_params(colors=ink, labelsize=12)
    ax.tick_params(axis="y", length=0, labelsize=14)
    ax.xaxis.label.set_color(ink)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(ink)
    ax.grid(axis="x", color=ink, alpha=0.2, lw=0.8, zorder=0)
    if args.title:
        ax.set_title(args.title, color=ink, fontsize=14)

    fig.tight_layout()
    out = args.out or os.path.join(os.path.dirname(args.csv), "wasserstein_normalized")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(f"{out}.{ext}", dpi=args.dpi, transparent=args.transparent, facecolor=args.bg)
    print(df[["variable", "wasserstein_distance", "span", "normalized"]].iloc[::-1].to_string(index=False))
    print(f"wrote {out}.{{pdf,svg,png}}")


if __name__ == "__main__":
    main()
