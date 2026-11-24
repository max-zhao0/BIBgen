import argparse

import h5py
import numpy as np
from tqdm import tqdm

from BIBgen.toys import gaussian_clusters_2d

def fill_group(group, nevents : int, start_id : int, lambda_nclusters : float, lambda_nhits : float, cluster_scale : float = 0.1):
    nclusters_per_event = np.random.poisson(lam=lambda_nclusters, size=nevents)
    nclusters_per_event[nclusters_per_event == 0] = 1

    for ievent in tqdm(range(nevents), desc=group.name.lstrip("/")):
        event = gaussian_clusters_2d(nclusters_per_event[ievent], lambda_nhits, cluster_scale)
        while len(event) == 0: # every cluster drew 0 hits; empty events give a NaN loss in training
            event = gaussian_clusters_2d(nclusters_per_event[ievent], lambda_nhits, cluster_scale)
        event_group = group.create_group("evt_{}".format(ievent + start_id))
        event_group.create_dataset("tau0", data=event)

def main(args):
    data_split = args.split.split(",")
    ntrain = int(data_split[0])
    nval = int(data_split[1])
    ntest = int(data_split[2])

    fill_abbr = lambda grp, n, start: fill_group(grp, n, start, args.lambda_nclusters, args.lambda_nhits, args.cluster_scale)
    with h5py.File(args.out, "w") as fout:
        fill_abbr(fout.create_group("training"), ntrain, 0)
        fill_abbr(fout.create_group("validation"), nval, ntrain)
        fill_abbr(fout.create_group("test"), ntest, ntrain + nval)

        # Identity transformation: toys are already standardized
        sphere_group = fout.create_group("transformation")
        sphere_group.create_dataset("mu", data=np.zeros(2))
        sphere_group.create_dataset("std", data=np.ones(2))
        sphere_group.attrs["log_energy"] = False

    return 0

if __name__ == "__main__":
    # uv run examples/toys/make_toys.py -o /global/cfs/cdirs/m5197/maxzhao/BIBgen_data/raw_toys.hdf5
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--out", default="raw_toys.hdf5")
    parser.add_argument("-s", "--split", default="70000,20000,10000", help="training,validation,test split")
    parser.add_argument("--lambda-nclusters", default=5, type=int)
    parser.add_argument("--lambda-nhits", default=10, type=int)
    parser.add_argument("--cluster-scale", default=0.1, type=float)
    print("\nFinished with exit code:", main(parser.parse_args()))