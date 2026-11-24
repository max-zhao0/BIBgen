import argparse
import csv
import os

import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.stats import wasserstein_distance

def nearest_neighbor_distances(event):
    """Distance from each hit to its nearest other hit. Small values reflect clustering."""
    if len(event) < 2:
        return np.empty(0)
    distances, _ = cKDTree(event).query(event, k=2)
    return distances[:, 1]

def summarize(events):
    """Aggregates a list of (n_hits, 2) events into per-hit and per-event variables."""
    return {
        "x" : np.concatenate([e[:, 0] for e in events]),
        "y" : np.concatenate([e[:, 1] for e in events]),
        "nn_distance" : np.concatenate([nearest_neighbor_distances(e) for e in events]),
        "nhits" : np.array([len(e) for e in events]),
    }

def main(args):
    mcpath = args.mc_file
    assert mcpath.endswith(".hdf5")
    gen_input = {}
    for entry in args.gen_files:
        entry_split = entry.split(",")
        assert len(entry_split) == 2, "Each gen-files entry should be a tuple of path and name"
        assert entry_split[0].endswith(".hdf5")
        gen_input[entry_split[1]] = entry_split[0]

    outdir = args.out
    os.makedirs(outdir, exist_ok=True)

    with h5py.File(mcpath, "r") as mcfile:
        mu = np.array(mcfile["transformation/mu"])
        std = np.array(mcfile["transformation/std"])
        events = {"MC" : [np.array(mcfile["test/" + event_id + "/tau0"]) for event_id in mcfile["test"].keys()]}

    # generate_like.py output is sphered and carries no attributes; from_cache.py output is not and says so
    for name in gen_input:
        with h5py.File(gen_input[name], "r") as genfile:
            sphered = bool(genfile.attrs.get("sphered", True))
            events[name] = [np.array(genfile[event_id]) * std + mu if sphered else np.array(genfile[event_id]) for event_id in genfile.keys()]

    summaries = {name : summarize(events[name]) for name in events}

    # Event displays: one row per dataset
    ndisplay = min(args.ndisplay, *(len(events[name]) for name in events))
    fig, axes = plt.subplots(len(events), ndisplay, figsize=(3 * ndisplay, 3 * len(events)), squeeze=False, sharex=True, sharey=True)
    for irow, name in enumerate(events):
        for icol in range(ndisplay):
            ax = axes[irow, icol]
            event = events[name][icol]
            ax.scatter(event[:, 0], event[:, 1], s=4)
            ax.set_xlim(-3.5, 3.5)
            ax.set_ylim(-3.5, 3.5)
            ax.set_aspect("equal")
            ax.set_title("{} ({} hits)".format(name, len(event)), fontsize=9)
    fig.supxlabel("x")
    fig.supylabel("y")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "event_displays.png"), dpi=150)
    plt.close(fig)

    # 1D distributions
    variables = {
        "x" : ("x", np.linspace(-4, 4, 81), False),
        "y" : ("y", np.linspace(-4, 4, 81), False),
        "nn_distance" : ("Nearest-neighbor distance", np.logspace(-4, 1, 81), True),
        "nhits" : ("Hits per event", np.arange(-0.5, max(s["nhits"].max() for s in summaries.values()) + 1.5), False),
    }
    for var, (label, bins, log_x) in variables.items():
        fig, ax = plt.subplots()
        for name in summaries:
            ax.hist(summaries[name][var], bins=bins, histtype="step", density=True, label=name)
        if log_x:
            ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.set_ylabel("Normalized")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "{}.png".format(var)), dpi=150)
        plt.close(fig)

    csv_path = os.path.join(outdir, "wasserstein_distances.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tag", "variable", "wasserstein_distance"])
        for name in gen_input:
            print("{}:".format(name))
            for var in variables:
                distance = wasserstein_distance(summaries["MC"][var], summaries[name][var])
                writer.writerow([name, var, distance])
                print("    {}: {:.6g}".format(var, distance))
    print("Wrote plots and {} to {}".format(os.path.basename(csv_path), outdir))

    return 0

if __name__ == "__main__":
    # python plot_toys.py raw_toys.hdf5 toy_denoiser_like.hdf5,toy
    parser = argparse.ArgumentParser(description="Compare generated toy events against the test split of the toy dataset")
    parser.add_argument("mc_file", help="Toy dataset written by make_toys.py")
    parser.add_argument("gen_files", nargs="+", help="One or more <path.hdf5>,<name> entries; name is the legend label")
    parser.add_argument("-o", "--out", default="plots", help="Output directory for plots")
    parser.add_argument("-n", "--ndisplay", default=5, type=int, help="Number of events per dataset to show in event displays")
    print("\nFinished with exit code:", main(parser.parse_args()))
