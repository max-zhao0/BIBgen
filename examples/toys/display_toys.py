import argparse
import os

import h5py

from BIBgen.toys import display_toy

def main(args):
    assert args.format in {"gen", "mc"}
    os.makedirs(args.out, exist_ok=True)
    
    with h5py.File(args.infile, "r") as fin:
        event_keys = fin["test"].keys() if args.format == "mc" else fin.keys()
        for ievent, event_id in enumerate(event_keys):
            if ievent >= args.nevents:
                break
            display_toy(fin["test/{}/tau0".format(event_id) if args.format == "mc" else event_id], args.out + event_id + "_display.png", fmt=args.format)

    return 0

if __name__ == "__main__":
    # uv run examples/toys/display_toys.py /global/cfs/cdirs/m5197/maxzhao/BIBgen_data/raw_toys_100k.hdf5 -o plots/mc/ -f mc
    # uv run examples/toys/display_toys.py examples/generation/toys_v3_like.hdf5 -o plots/v3/
    parser = argparse.ArgumentParser()
    parser.add_argument("infile")
    parser.add_argument("-o", "--out", default="plots/")
    parser.add_argument("-n", "--nevents", default=100)
    parser.add_argument("-f", "--format", default="gen")
    print("\nFinished with exit code:", main(parser.parse_args()))