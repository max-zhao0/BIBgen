import argparse

import h5py
import numpy as np

def main(args):
    inpath = args.raw_file
    outpath = args.out
    assert inpath.endswith(".hdf5") and outpath.endswith(".csv")

    outarr = []
    with h5py.File(inpath, "r") as fin:
        max_events = len(fin["test"].keys()) if args.nevents is None else args.nevents

        for ievent, event_id in enumerate(fin["test"].keys()):
            if ievent >= max_events:
                break
            outarr.append([event_id, len(fin["test/" + event_id + "/tau0"])])
    
    np.savetxt(outpath, outarr, delimiter=",", fmt='%s')

    return 0

if __name__ == "__main__":
    # uv run write_test_sizes.py ../../data/raw_cyl_phipi4_medium.hdf5 -o test_sizes_medium.csv
    # uv run write_test_sizes.py ../../data/raw_cyl_phipi4_large.hdf5 -o test_sizes_large.csv
    parser = argparse.ArgumentParser(description="Write out sizes of test events into a file.")
    parser.add_argument("raw_file", help="Preprocessed data before foward diffusion")
    parser.add_argument("-o", "--out", default="test_sizes.csv", help="Path to output as. Must be .csv")
    parser.add_argument("-n", "--nevents", default=None, type=int, help="Maximum number of sizes to parse.")
    print("\nFinished with exit code:", main(parser.parse_args()))
