"""Write a <tag>_like.hdf5 of pure-noise events with the sizes in a size file.

Counterpart of examples/generation/generate_like.py, but instead of a trained model each event is
nhits independent 2D standard normal points, exactly as BIBgen.toys.null_silhouette draws its
null events. Useful as a "no clustering at all" reference sample in null_analysis.py or
plot_toys.py.

The events are already in physical units, so the file carries sphered=False and readers
(plot_toys.py, null_analysis.py) do not undo the training-data transformation on them.
"""

import argparse

import h5py
import numpy as np


def main(args):
    assert args.size_file.endswith(".csv")
    assert args.out.endswith(".hdf5")

    event_ids, sizes = np.loadtxt(args.size_file, delimiter=",", unpack=True, dtype=str, ndmin=2)
    sizes = sizes.astype(int)

    rng = np.random.default_rng(args.seed)
    with h5py.File(args.out, "w") as fout:
        fout.attrs["sphered"] = False
        fout.attrs["source"] = "null_like.py: standard normal hits, as in BIBgen.toys.null_silhouette"
        fout.attrs["seed"] = args.seed
        for event_id, nhits in zip(event_ids, sizes):
            fout.create_dataset(event_id, data=rng.standard_normal((nhits, args.nfeatures)))

    print(f"Wrote {len(sizes)} events ({sizes.sum()} hits) to {args.out}")
    return 0


if __name__ == "__main__":
    # uv run examples/toys/null_silhouette/null_like.py examples/generation/toys_test_sizes_100k.csv -o examples/generation/null_like.hdf5
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("size_file", help="csv of event_id,nhits, e.g. from write_test_sizes.py")
    parser.add_argument("-o", "--out", default="null_like.hdf5", help="Output .hdf5 path")
    parser.add_argument("-s", "--seed", default=0, type=int, help="Random seed")
    parser.add_argument("--nfeatures", default=2, type=int, help="Coordinates per hit (toys: 2)")
    print("\nFinished with exit code:", main(parser.parse_args()))
