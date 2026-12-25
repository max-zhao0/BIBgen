from __future__ import annotations

import argparse
import os

import h5py
import numpy as np

from BIBgen.analysis import MaiaAxis

PHI_COLUMN = 1  # hit features are (E, phi, s, z[, t])
SPHERED_SPLITS = {"training", "validation"}  # test is stored in raw physical units


def phi_label(value):
    """Format an angle as a multiple of pi for tick labels."""
    frac = value / np.pi
    if np.isclose(frac, 0):
        return "0"
    if np.isclose(frac, round(frac)):
        n = int(round(frac))
        return {1: r"$\pi$", -1: r"$-\pi$"}.get(n, rf"${n}\pi$")
    return rf"${frac:.2g}\pi$"


def main(args):
    n_slices = int(round(2 * np.pi / args.phi))
    if n_slices < 2 or not np.isclose(n_slices * args.phi, 2 * np.pi):
        print(f"Slice width {args.phi} must divide 2*pi into at least 2 equal slices.")
        return 1
    edges = np.linspace(-np.pi, np.pi, n_slices + 1)

    multiplicities = []
    with h5py.File(args.data_file, "r") as f:
        mu = float(f["transformation/mu"][PHI_COLUMN])
        std = float(f["transformation/std"][PHI_COLUMN])

        for split in args.splits:
            if split not in f:
                print(f"Split '{split}' not in file, skipping.")
                continue
            for event_id in f[split]:
                # Read only the phi column; never load whole events/files.
                phi = f[split][event_id]["tau0"][:, PHI_COLUMN]
                if split in SPHERED_SPLITS:
                    phi = phi * std + mu
                counts, _ = np.histogram(phi, bins=edges)
                if counts.sum() != len(phi):
                    print(f"Warning: {split}/{event_id} has {len(phi) - counts.sum()} hits outside [-pi, pi]")
                multiplicities.append(counts)

    multiplicities = np.array(multiplicities)
    n_events = len(multiplicities)
    if n_events < 2:
        print("Need at least two events to compute correlations.")
        return 1

    corr = np.corrcoef(multiplicities, rowvar=False)

    print(f"Events: {n_events}, slices: {n_slices} of width {args.phi:.4f} rad")
    print("Mean multiplicity per slice:", np.round(multiplicities.mean(axis=0), 1))
    print("Correlation matrix:")
    print(np.array2string(corr, precision=3))

    outdir = os.path.dirname(args.outpath)
    if outdir:
        os.makedirs(outdir, exist_ok=True)

    if args.full_range:
        vmin, vmax, cmap = -0.0, 1.0, "RdBu_r"
    else:
        # Off-diagonal correlations are often all near 1 (event-level rate dominates),
        # so scale the colours to the data to make differences visible.
        off_diag = corr[~np.eye(n_slices, dtype=bool)]
        # The diagonal is identically 1 and is left to saturate.
        vmin, vmax, cmap = off_diag.min(), off_diag.max(), "viridis"

    with MaiaAxis(args.outpath, bbox_inches="tight") as ax:
        mesh = ax.pcolormesh(edges, edges, corr, cmap=cmap, vmin=vmin, vmax=vmax)
        cbar = ax.figure.colorbar(mesh, ax=ax)
        cbar.set_label("Multiplicity correlation")

        if n_slices <= 8:
            centers = 0.5 * (edges[:-1] + edges[1:])
            midpoint = 0.5 * (vmin + vmax)
            for i, yc in enumerate(centers):
                for j, xc in enumerate(centers):
                    ax.text(xc, yc, f"{corr[i, j]:.4f}", ha="center", va="center", fontsize="small",
                            color="black" if corr[i, j] > midpoint else "white")

        tick_step = int(np.ceil(n_slices / 4))
        ticks = edges[::tick_step]
        ax.set_xticks(ticks, [phi_label(t) for t in ticks])
        ax.set_yticks(ticks, [phi_label(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xlim(edges[0], edges[-1])
        # Leave headroom above the matrix for the experiment label.
        ax.set_ylim(edges[0], edges[-1] + 0.25 * (edges[-1] - edges[0]))
        ax.set_xlabel(r"$\phi$ slice")
        ax.set_ylabel(r"$\phi$ slice")

    print("Saved plot to", args.outpath)
    return 0


if __name__ == "__main__":
    # uv run phi_slice_correlations.py /scratch/rosep8/BIBgen-loss/BIBgen/data/raw_cyl_barrel_tof_logt_BXfilter_v9.hdf5 plots/phi_correlations.png
    parser = argparse.ArgumentParser(description="Correlation of hit multiplicity between phi slices across events")
    parser.add_argument("data_file", help="Raw cylindrical HDF5 file (raw_cyl_*.hdf5) covering the full azimuth")
    parser.add_argument("outpath", help="Output image path")
    parser.add_argument("-p", "--phi", type=float, default=np.pi / 2,
                        help="Width of each phi slice in radians; must divide 2*pi evenly (default: pi/2)")
    parser.add_argument("-s", "--splits", nargs="+", default=["training", "validation", "test"],
                        help="Which groups of events to include (default: all)")
    parser.add_argument("--full-range", action="store_true",
                        help="Fix the colour scale to [0, 1] instead of fitting it to the data")
    print("\nFinished with exit code:", main(parser.parse_args()))
