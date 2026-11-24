#!/bin/bash
# Runs the whole toy workflow end to end: make toys -> diffuse -> train -> generate -> plot.
#
#   ./run_toys.sh [OUTDIR]
#
# Everything is written to OUTDIR (default ./toy_run). Run inside the project environment
# (`source .venv/bin/activate` or `uv run ./run_toys.sh`). Knobs, as environment variables:
#   SPLIT       training,validation,test event counts   (default 2000,500,200)
#   EPOCHS      training epochs                         (default 20)
#   BATCH_SIZE  diffusion steps per batch; must divide the number of timesteps (default 20)
#   SCHEDULE    noise schedule csv                      (default config/noise_schedules/noise_schedule.csv)
#   CONFIG      model config json                       (default config/models/toy_denoiser.json)

set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repo=$(realpath "$here/../..")
examples=$repo/examples

outdir=${1:-toy_run}
SPLIT=${SPLIT:-2000,500,200}
EPOCHS=${EPOCHS:-20}
BATCH_SIZE=${BATCH_SIZE:-20}
SCHEDULE=$(realpath "${SCHEDULE:-$repo/config/noise_schedules/noise_schedule.csv}")
CONFIG=$(realpath "${CONFIG:-$repo/config/models/toy_denoiser.json}")

mkdir -p "$outdir"
cd "$outdir"

python "$here/make_toys.py" -o raw_toys.hdf5 -s "$SPLIT"
python "$examples/diffuse.py" raw_toys.hdf5 "$SCHEDULE" -o diffused_toys.hdf5 > diffuse.log
python "$examples/training/train.py" diffused_toys.hdf5 "$SCHEDULE" "$CONFIG" -e "$EPOCHS" -b "$BATCH_SIZE" -t toy
python "$examples/generation/write_test_sizes.py" raw_toys.hdf5 -o test_sizes_toys.csv
python "$examples/generation/generate_like.py" denoiser_toy.pth "$CONFIG" "$SCHEDULE" test_sizes_toys.csv -t toy > generate.log
python "$here/plot_toys.py" raw_toys.hdf5 toy_like.hdf5,Generated -o plots
