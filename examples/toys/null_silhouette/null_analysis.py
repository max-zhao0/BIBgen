"""Compare how strongly MC and generated toy events are clustered, relative to pure noise.

For every event, KMeans is run with k = 2..KMAX (KMAX = the largest nclusters in the null file,
usually 15) and the silhouette score of each k is converted to a significance against the null
(Gaussian noise with the same number of hits) from null_silhouette.hdf5:

    significance(k) = (score(k) - null_mean[k, nhits]) / null_std[k, nhits]

Each event keeps the k with the highest significance. An event is dropped if the null is not
defined for every k (nhits <= KMAX or nhits beyond the null grid), or if its best k is KMAX
(the true optimum may lie beyond the scan).

Any number of generated samples can be compared at once, each given as <path.hdf5>,<name>.

Writes, in MAIA style, to OUT:
    significance_vs_nclusters.png   mean best significance per best k, one curve per sample
    significance_vs_nhits.png       mean best significance per nhits bin, one curve per sample
    significance_2d_MC.png          mean best significance in (nhits, k) cells, MC
    significance_2d_<name>.png      likewise, for each generated sample
    null_analysis.hdf5              per-event nhits, best k and significance, for replotting
"""

import os

# KMeans otherwise starts one thread per visible CPU, which is far slower for these tiny
# problems and oversubscribes the node under the process pool. Must precede numpy/sklearn.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import re
from functools import partial
from multiprocessing import Pool

import h5py
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from tqdm import tqdm

from BIBgen.analysis import MaiaAxis

SIGNIFICANCE_LABEL = r"Max silhouette significance [$\sigma$]"


def load_mc(path, split):
    with h5py.File(path, "r") as f:
        return [np.array(f[split][event_id]["tau0"]) for event_id in f[split].keys()]


def load_gen(path, mc_path):
    # generate_like.py output is sphered and carries no attributes; from_cache.py output is
    # not and says so (same convention as plot_toys.py)
    with h5py.File(mc_path, "r") as f:
        mu = np.array(f["transformation/mu"])
        std = np.array(f["transformation/std"])
    with h5py.File(path, "r") as f:
        sphered = bool(f.attrs.get("sphered", True))
        return [np.array(f[event_id]) * std + mu if sphered else np.array(f[event_id])
                for event_id in f.keys()]


def parse_gen_entry(entry):
    """'path.hdf5,name' -> (path, name)."""
    parts = entry.split(",")
    if len(parts) != 2 or not parts[0].endswith(".hdf5") or not parts[1]:
        raise argparse.ArgumentTypeError(f"{entry!r} is not <path.hdf5>,<name>")
    if "/" in parts[1]:
        raise argparse.ArgumentTypeError(f"name {parts[1]!r} may not contain '/'")
    return parts[0], parts[1].replace("_", " ")


def best_significance(event, null_mean, null_std, kmax):
    """(nhits, best k, its significance), with k = significance = NaN if the event is dropped."""
    nhits = len(event)
    ks = np.arange(2, kmax + 1)
    if nhits > null_mean.shape[1]:
        return nhits, np.nan, np.nan
    mean = null_mean[ks - 1, nhits - 1]
    std = null_std[ks - 1, nhits - 1]
    if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(std)) and np.all(std > 0)):
        return nhits, np.nan, np.nan

    # Same KMeans settings as BIBgen.toys.null_silhouette, so the comparison is like for like
    scores = np.array([silhouette_score(event, KMeans(n_clusters=k, random_state=42).fit_predict(event))
                       for k in ks])
    significance = (scores - mean) / std
    ibest = np.argmax(significance)
    if ks[ibest] == kmax:
        return nhits, np.nan, np.nan
    return nhits, ks[ibest], significance[ibest]


def analyze(name, events, null_mean, null_std, kmax, workers):
    func = partial(best_significance, null_mean=null_mean, null_std=null_std, kmax=kmax)
    with Pool(workers) as pool:
        results = list(tqdm(pool.imap(func, events, chunksize=16), total=len(events), desc=name))
    nhits, k, significance = (np.array(x, dtype=float) for x in zip(*results))

    out_of_bounds = int(np.sum((nhits <= kmax) | (nhits > null_mean.shape[1])))
    kept = np.isfinite(significance)
    at_kmax = len(events) - out_of_bounds - int(kept.sum())
    print(f"{name}: kept {kept.sum()} of {len(events)} events; dropped {out_of_bounds} outside the "
          f"null grid (nhits <= {kmax} or > {null_mean.shape[1]}) and {at_kmax} with best k = {kmax}")
    return {"nhits": nhits[kept].astype(int), "nclusters": k[kept].astype(int),
            "significance": significance[kept]}


def profile(x, y, bins, min_count):
    """Mean of y and its standard error in each bin of x; bins with < min_count entries are NaN."""
    idx = np.digitize(x, bins) - 1
    nbins = len(bins) - 1
    ok = (idx >= 0) & (idx < nbins)
    count = np.bincount(idx[ok], minlength=nbins)
    total = np.bincount(idx[ok], weights=y[ok], minlength=nbins)
    total_sq = np.bincount(idx[ok], weights=y[ok] ** 2, minlength=nbins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / count
        var = (total_sq / count - mean ** 2) * count / (count - 1)
        sem = np.sqrt(var / count)
    sparse = count < max(min_count, 2)
    mean[sparse] = np.nan
    sem[sparse] = np.nan
    return mean, sem


def plot_profiles(results, key, bins, xlabel, outpath, min_count):
    centers = 0.5 * (bins[1:] + bins[:-1])
    with MaiaAxis(outpath, bbox_inches="tight") as ax:
        for i, (name, res) in enumerate(results.items()):
            mean, sem = profile(res[key], res["significance"], bins, min_count)
            ax.errorbar(centers, mean, yerr=sem, marker="o", markersize=4, capsize=2,
                        color=f"C{i}", label=name)
        ax.set_xlim(bins[0], bins[-1])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(SIGNIFICANCE_LABEL)
        ax.set_ylim(0, 20)
        ax.legend(loc="lower right")


def mean_grid(res, k_edges, nhits_edges, min_count):
    count, _, _ = np.histogram2d(res["nclusters"], res["nhits"], bins=(k_edges, nhits_edges))
    total, _, _ = np.histogram2d(res["nclusters"], res["nhits"], bins=(k_edges, nhits_edges),
                                 weights=res["significance"])
    with np.errstate(invalid="ignore", divide="ignore"):
        grid = total / count
    grid[count < min_count] = np.nan
    return grid


def plot_2d(grid, k_edges, nhits_edges, limits, vmin, vmax, name, outpath):
    with MaiaAxis(outpath, bbox_inches="tight") as ax:
        mesh = ax.pcolormesh(nhits_edges, k_edges, grid, vmin=vmin, vmax=vmax)
        ax.set_xlim(*limits[0])
        ax.set_ylim(*limits[1])
        ax.set_xlabel("# of hits")
        ax.set_ylabel("# of clusters (best k)")
        cbar = ax.figure.colorbar(mesh, ax=ax)
        cbar.set_label(f"{name}: mean max significance [$\\sigma$]")


def main(args):
    assert args.mc_file.endswith(".hdf5") and args.null_file.endswith(".hdf5")
    names = ["MC"] + [name for _, name in args.gen_files]
    if len(set(names)) != len(names):
        raise SystemExit(f"Sample names must be unique (and not 'MC'): {names[1:]}")
    os.makedirs(args.out, exist_ok=True)

    with h5py.File(args.null_file, "r") as f:
        null_mean = np.array(f["mean"])
        null_std = np.array(f["std"])
        assert np.array_equal(f["nclusters"], np.arange(1, null_mean.shape[0] + 1))
        assert np.array_equal(f["nhits"], np.arange(1, null_mean.shape[1] + 1))
    kmax = null_mean.shape[0]

    events = {"MC": load_mc(args.mc_file, args.split)}
    for path, name in args.gen_files:
        events[name] = load_gen(path, args.mc_file)
    if args.nevents:
        events = {name: evts[:args.nevents] for name, evts in events.items()}

    workers = args.workers or len(os.sched_getaffinity(0))
    results = {name: analyze(name, evts, null_mean, null_std, kmax, workers)
               for name, evts in events.items()}

    with h5py.File(os.path.join(args.out, "null_analysis.hdf5"), "w") as f:
        for name, res in results.items():
            for key, value in res.items():
                f[f"{name}/{key}"] = value
        f.attrs["kmax"] = kmax

    # Best k can only be 2..kmax-1; nhits from kmax+1 up to the largest kept event
    k_edges = np.arange(1.5, kmax + 0.5)
    nhits_max = max(res["nhits"].max() for res in results.values())
    nhits_edges = np.arange(kmax + 0.5, nhits_max + args.nhits_bin_width, args.nhits_bin_width)

    plot_profiles(results, "nclusters", k_edges, "# of clusters (best k)",
                  os.path.join(args.out, "significance_vs_nclusters.png"), args.min_count)
    plot_profiles(results, "nhits", nhits_edges, "# of hits",
                  os.path.join(args.out, "significance_vs_nhits.png"), args.min_count)

    # Shared color scale, so the maps can be compared by eye
    grids = {name: mean_grid(res, k_edges, nhits_edges, args.min_count)
             for name, res in results.items()}
    vmin = min(np.nanmin(g) for g in grids.values())
    vmax = max(np.nanmax(g) for g in grids.values())
    # Tighten every map to the cells filled in any sample, so they share axes too
    rows, cols = np.nonzero(np.any([np.isfinite(g) for g in grids.values()], axis=0))
    limits = ((nhits_edges[cols.min()], nhits_edges[cols.max() + 1]),
              (k_edges[rows.min()], k_edges[rows.max() + 1]))
    for name, grid in grids.items():
        suffix = re.sub(r"[^\w.-]+", "_", name)
        plot_2d(grid, k_edges, nhits_edges, limits, vmin, vmax, name,
                os.path.join(args.out, f"significance_2d_{suffix}.png"))

    print(f"Wrote plots and null_analysis.hdf5 to {args.out}")
    return 0


if __name__ == "__main__":
    # uv run examples/toys/null_silhouette/null_analysis.py /global/cfs/cdirs/m5197/maxzhao/BIBgen_data/raw_toys_100k.hdf5 examples/toys/null_silhouette/scan/null_silhouette.hdf5 examples/generation/toys_v2_like.hdf5,without_encoding examples/generation/toys_v3_like.hdf5,with_encoding examples/generation/null_like.hdf5,null -o examples/toys/null_silhouette/analysis/
    # uv run examples/toys/null_silhouette/null_analysis.py /global/cfs/cdirs/m5197/maxzhao/BIBgen_data/raw_toys_100k.hdf5 examples/toys/null_silhouette/scan/null_silhouette.hdf5 examples/generation/toys_v2_like.hdf5,AI_generated examples/generation/null_like.hdf5,null -o examples/toys/null_silhouette/analysis/
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mc_file", help="Toy dataset written by make_toys.py")
    parser.add_argument("null_file", help="null_silhouette.hdf5 from null_silhouette_scan.py combine")
    parser.add_argument("gen_files", nargs="+", type=parse_gen_entry,
                        help="One or more <path.hdf5>,<name> entries of generated events (e.g. from "
                             "generate_like.py); name is the legend label")
    parser.add_argument("-o", "--out", default="plots/", help="Output directory")
    parser.add_argument("--split", default="test", help="Group of the MC file to use")
    parser.add_argument("--nhits-bin-width", default=5, type=int, help="Width of the nhits bins")
    parser.add_argument("--min-count", default=5, type=int,
                        help="2D cells and curve points with fewer events than this are left out")
    parser.add_argument("-n", "--nevents", default=0, type=int, help="Use only the first N events of each sample (0 = all)")
    parser.add_argument("-w", "--workers", default=0, type=int, help="Processes (default: every available CPU)")
    print("\nFinished with exit code:", main(parser.parse_args()))
