"""Poster cartoon: forward (noising) and reverse (denoising) diffusion on an eta-phi hit map.

Top row:    x_0 -> x_t1 -> x_t2 -> x_T        (add Gaussian noise, left to right)
Bottom row: x_0' <- x_t2 <- x_t1 <- x_T       (denoise, right to left, starting from the same x_T)

The bottom row ends on a *new* sample (different cluster layout) to make the point that
the reverse process generates, it does not reconstruct. Set --reconstruct to end on x_0 instead.

Usage:
    python examples/plot_diffusion_cartoon.py --out plots/diffusion_cartoon
    (writes .pdf, .svg, .png)
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch

# Poster palette ("Custom 4")
NAVY = "#112B68"
WHITE = "#FFFFFF"
GREEN = "#78A768"
ORANGE = "#E27F52"
GOLD = "#E3AA3B"
BLUE = "#2D69F6"
DKGREEN = "#658E58"
RUST = "#B1623F"

# Heat ramp built only from palette colours, monotone in lightness: white -> gold -> orange -> rust -> navy
HEAT = LinearSegmentedColormap.from_list(
    "poster_heat", [WHITE, GOLD, ORANGE, RUST, NAVY], N=256
)

NPIX = 28  # pixels per side in the eta-phi grid
ETA_RANGE = (-2.0, 2.0)
PHI_RANGE = (-np.pi / 4, np.pi / 4)


def gaussian_blob(eta, phi, mu, sigma, amp):
    return amp * np.exp(-((eta - mu[0]) ** 2 / (2 * sigma[0] ** 2) + (phi - mu[1]) ** 2 / (2 * sigma[1] ** 2)))


def make_hitmap(rng, n_blobs=3, n_sparse=25):
    """A cartoon BIB-like occupancy map: a few energy clusters plus scattered single hits."""
    eta_c = np.linspace(*ETA_RANGE, NPIX)
    phi_c = np.linspace(*PHI_RANGE, NPIX)
    eta, phi = np.meshgrid(eta_c, phi_c)
    img = np.zeros_like(eta)
    for _ in range(n_blobs):
        mu = (rng.uniform(-1.4, 1.4), rng.uniform(-0.55, 0.55))
        sigma = (rng.uniform(0.15, 0.35), rng.uniform(0.05, 0.12))
        img += gaussian_blob(eta, phi, mu, sigma, rng.uniform(0.7, 1.0))
    idx = rng.integers(0, NPIX, size=(n_sparse, 2))
    img[idx[:, 0], idx[:, 1]] += rng.uniform(0.3, 0.7, size=n_sparse)
    return np.clip(img, 0, 1.2)


def noised(x0, eps, alpha_bar):
    return np.sqrt(alpha_bar) * x0 + np.sqrt(1 - alpha_bar) * eps


INK = GOLD  # text, borders and connector; overridden by --ink


def draw_panel(ax, img, label, vmin, vmax, show_axes_labels):
    ax.imshow(img, cmap=HEAT, vmin=vmin, vmax=vmax, origin="lower", interpolation="nearest", aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(INK)
        s.set_linewidth(1.5)
    ax.set_title(label, color=INK, fontsize=15, pad=6)
    if show_axes_labels:
        ax.set_xlabel(r"$\eta$", color=INK, fontsize=13, labelpad=2)
        ax.set_ylabel(r"$\phi$", color=INK, fontsize=13, labelpad=2)


def arrow_between(fig, ax_from, ax_to, text, color, text_above=True):
    """Horizontal arrow in figure coords between two neighbouring panels."""
    b0, b1 = ax_from.get_position(), ax_to.get_position()
    y = 0.5 * (b0.y0 + b0.y1)
    if b0.x1 < b1.x0:  # left -> right
        x_start, x_end = b0.x1 + 0.008, b1.x0 - 0.008
    else:  # right -> left
        x_start, x_end = b0.x0 - 0.008, b1.x1 + 0.008
    fig.patches.append(
        FancyArrowPatch(
            (x_start, y), (x_end, y), transform=fig.transFigure,
            arrowstyle="-|>,head_length=8,head_width=5", lw=2.5, color=color,
        )
    )
    dy = 0.035 if text_above else -0.035
    fig.text(0.5 * (x_start + x_end), y + dy, text, ha="center", va="center", color=color, fontsize=13)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="plots/diffusion_cartoon", help="output path without extension")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--reconstruct", action="store_true", help="denoise back to x_0 instead of a new sample")
    p.add_argument("--transparent", action="store_true", help="transparent background (for coloured poster boxes)")
    p.add_argument("--dpi", type=int, default=400)
    p.add_argument("--bg", default="black", help="figure background colour (ignored with --transparent)")
    p.add_argument("--ink", default=GOLD, help="colour for labels, panel borders and connector")
    args = p.parse_args()
    global INK
    INK = args.ink

    rng = np.random.default_rng(args.seed)
    x0 = make_hitmap(rng)
    x0_new = x0 if args.reconstruct else make_hitmap(rng)
    eps = rng.standard_normal(x0.shape) * 0.45

    # alpha_bar at the four displayed steps (cartoon values, not the trained schedule)
    alpha_bars = [1.0, 0.85, 0.45, 0.0]
    t_labels = [r"$t=0$", r"$t_1$", r"$t_2$", r"$t=T$"]

    # Forward: x_t = sqrt(ab) x0 + sqrt(1-ab) eps.  Reverse: same eps at T, so both rows share x_T exactly,
    # then pulled toward the generated sample.
    fwd = [noised(x0, eps, ab) for ab in alpha_bars]
    rev = [noised(x0_new, eps, ab) for ab in alpha_bars]

    vmin, vmax = 0.0, 1.0  # empty pixels (and negative noise) render white

    fig, axes = plt.subplots(2, 4, figsize=(12, 6.4), facecolor=args.bg)
    fig.subplots_adjust(left=0.155, right=0.98, top=0.88, bottom=0.08, wspace=0.42, hspace=0.62)

    for i in range(4):
        draw_panel(axes[0, i], fwd[i], rf"$x_{{{['0', 't_1', 't_2', 'T'][i]}}}$", vmin, vmax, i == 0)
        draw_panel(axes[1, i], rev[i], rf"$\hat{{x}}_{{{['0', 't_1', 't_2', 'T'][i]}}}$" if i < 3 else r"$x_T$",
                   vmin, vmax, i == 0)

    fig.canvas.draw()  # finalise positions before placing figure-coord arrows

    for i in range(3):
        arrow_between(fig, axes[0, i], axes[0, i + 1], r"$+\,\epsilon$", ORANGE, text_above=True)
        arrow_between(fig, axes[1, i + 1], axes[1, i], r"$p_\theta$", BLUE, text_above=True)

    # Row labels
    for row, (title, sub, col) in enumerate([
        ("Noising", r"$q(x_t\,|\,x_{t-1})$", ORANGE),
        ("Denoising", r"$p_\theta(x_{t-1}\,|\,x_t)$", BLUE),
    ]):
        b = axes[row, 0].get_position()
        yc = 0.5 * (b.y0 + b.y1)
        fig.text(0.015, yc + 0.03, title, ha="left", va="center", color=INK, fontsize=16, fontweight="bold")
        fig.text(0.015, yc - 0.03, sub, ha="left", va="center", color=col, fontsize=13)

    # Curved connector on the right: x_T (top) feeds the reverse process (bottom)
    bt, bb = axes[0, 3].get_position(), axes[1, 3].get_position()
    xm = 0.5 * (bt.x0 + bt.x1)
    fig.patches.append(
        FancyArrowPatch(
            (xm, bt.y0 - 0.055), (xm, bb.y1 + 0.06), transform=fig.transFigure,
            arrowstyle="-|>,head_length=8,head_width=5", lw=2.5, color=INK, linestyle=(0, (2, 2)),
        )
    )
    fig.text(xm + 0.012, 0.5 * (bt.y0 + bb.y1) - 0.005, r"$\mathcal{N}(0, I)$", color=INK, fontsize=12, va="center")

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(f"{args.out}.{ext}", dpi=args.dpi, transparent=args.transparent, facecolor=args.bg)
    print(f"wrote {args.out}.{{pdf,svg,png}}")


if __name__ == "__main__":
    main()
