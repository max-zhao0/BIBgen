#!/bin/bash
# Perlmutter CPU job for the null silhouette scan. Normally submitted by
# submit_null_silhouette.sh, twice: as an array job (`run`, one element per task in
# OUTDIR/manifest.json) and as a single dependent job (`combine`). By hand, from
# $REPO/examples/toys/null_silhouette/ after `null_silhouette_scan.py plan OUTDIR`:
#
#   mkdir -p logs
#   REPO=$PSCRATCH/BIBgen OUTDIR=$PWD/scan sbatch --account=mxyz --array=0-26 null_silhouette.slurm run
#   REPO=$PSCRATCH/BIBgen OUTDIR=$PWD/scan sbatch --account=mxyz --dependency=afterany:<jobid> \
#       --cpus-per-task=2 --time=00:10:00 null_silhouette.slurm combine
#
# Uses the `shared` QOS, which bills per core rather than per node. Each array element runs one
# process per CPU in --cpus-per-task over its grid points (Perlmutter counts hyperthreads, so
# -c 16 is 8 physical cores).

#SBATCH --job-name=null_silhouette
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --constraint=cpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00

set -euo pipefail

: "${REPO:?REPO (path to the BIBgen checkout to run) is not set}"
: "${OUTDIR:?OUTDIR (scan directory holding manifest.json) is not set}"
stage=${1:?usage: null_silhouette.slurm run|combine [extra arguments]}
shift

if [[ ! -x $REPO/.venv/bin/python ]]; then
    echo "No environment at $REPO/.venv -- run 'uv sync' on a login node first." >&2
    exit 1
fi
source "$REPO/.venv/bin/activate"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "=== job ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID:-none} ($stage) on $(hostname) at $(date)"
srun -n 1 -c "${SLURM_CPUS_PER_TASK:-1}" --cpu-bind=cores \
    python "$REPO/examples/toys/null_silhouette/null_silhouette_scan.py" "$stage" "$OUTDIR" "$@"
echo "=== finished at $(date)"
