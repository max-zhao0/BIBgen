import argparse
import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import h5py
import torch
import numpy as np

from BIBgen.generation import generate_sphered
from BIBgen.training import load_empty_model

def main(args):
    model_path = args.model_path
    schedule_path = args.noise_schedule
    size_path = args.size_file
    model_config_path = args.model_config
    assert model_path.endswith(".pth")
    assert schedule_path.endswith(".csv")
    assert size_path.endswith(".csv")

    tag = args.tag or os.path.splitext(os.path.basename(model_config_path))[0]
    outpath = args.out or f"{tag}_like.hdf5"
    assert outpath.endswith(".hdf5")

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Using {device} device")

    schedule = torch.from_numpy(np.loadtxt(schedule_path)).to(device)
    # ndmin=2 so a single-row size file still unpacks to 1-element arrays rather than scalars
    test_event_ids, sizes = np.loadtxt(size_path, delimiter=",", unpack=True, dtype=str, ndmin=2)
    sizes = sizes.astype(int)

    model = load_empty_model(model_config_path, len(schedule)).to(device)
    model.load_state_dict(torch.load(model_path, weights_only=True))

    gen_schedule = None if model.predict_variances else schedule

    print(f"Writing generated events to {outpath}")

    with h5py.File(outpath, "w") as fout:
        for event_id, nhits in zip(test_event_ids, sizes):
            sphered = generate_sphered(model, nhits, device, schedule=gen_schedule, demo=False, verbosity=args.verbosity).cpu()
            fout.create_dataset(event_id, data=sphered)
            print("Wrote {} of shape {} to {}".format(event_id, sphered.size(), outpath))

    return 0

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generates demo events with a trained model of sizes provided by size_file")
    parser.add_argument("model_path", help="Path to model weights .pth file")
    parser.add_argument("model_config", help="json file specifying model name and hyperparameters")
    parser.add_argument("noise_schedule", help="Path to noise schedule used in foward diffusion")
    parser.add_argument("size_file", help="Path to file containing sizes of events to generate")
    parser.add_argument("-o", "--out", default=None, help="Path to output generated events (default: <tag>_like.hdf5)")
    parser.add_argument("-t", "--tag", default=None, help="Experiment tag for naming output (default: model_config filename stem)")
    parser.add_argument("-v", "--verbosity", type=int, default=0, help="0: silent, 1: print initial white noise, 2: also print per-tau mu/var/x stats (verbose -- one line per tau per event)")
    print("\nFinished with exit code:", main(parser.parse_args()))
