import argparse
import os

import h5py
import numpy as np

from BIBgen.analysis import MaiaAxis

def plot_grid(nhits, nclusters, values, outpath, label=""):
    # values[k-1, n-1]: rows are nclusters (y axis), columns are nhits (x axis)
    with MaiaAxis(outpath) as ax:
        mesh = ax.pcolormesh(nhits, nclusters, values, shading="nearest")
        ax.set_xlabel("# of hits")
        ax.set_ylabel("# of clusters")
        cbar = ax.figure.colorbar(mesh, ax=ax)
        cbar.set_label(label)

        # Tighten to the cells with a score: drops the all-NaN nclusters = 1 row and the
        # nhits columns too small for any defined score. Cells span +-0.5 around each value.
        rows, cols = np.nonzero(np.isfinite(values))
        ax.set_xlim(nhits[cols.min()] - 0.5, nhits[cols.max()] + 0.5)
        ax.set_ylim(nclusters[rows.min()] - 0.5, nclusters[rows.max()] + 0.5)

def main(args):
    assert args.null_file.endswith(".hdf5")
    assert args.out.endswith("/")
    os.makedirs(args.out, exist_ok=True)
    mean_path = args.out + "mean.png"
    std_path = args.out + "std.png"

    with h5py.File(args.null_file) as fin:
        nhits = fin["nhits"][:]
        nclusters = fin["nclusters"][:]
        for name, path in (("mean", mean_path), ("std", std_path)):
            plot_grid(nhits, nclusters, fin[name][:], path, label="Silhouette score " + name)

    return 0

if __name__ == "__main__":
    # uv run examples/toys/null_silhouette/plot_null_sihouette.py examples/toys/null_silhouette/scan/null_silhouette.hdf5 -o examples/toys/null_silhouette/scan/
    parser = argparse.ArgumentParser()
    parser.add_argument("null_file")
    parser.add_argument("-o", "--out", default="plots/")
    print("\nFinished with exit code:", main(parser.parse_args()))