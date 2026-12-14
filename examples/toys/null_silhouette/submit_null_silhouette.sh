#!/bin/bash
# Scans BIBgen.toys.null_silhouette over nclusters x nhits on Perlmutter CPU nodes and gathers
# the means and stds into OUTDIR/null_silhouette.hdf5.
#
#   ./submit_null_silhouette.sh -A ACCOUNT [options] [extra sbatch options...]
#
#   -A, --account ACCT     NERSC charge account (required; see `iris -a`)
#   -o, --outdir DIR       scan directory (default ./scan): manifest, parts/, final hdf5
#   -k, --points-per-job K grid points combined into one array element (default 100);
#                          1 gives one job per grid point
#   -c, --cpus N           CPUs per array element, one worker process each (default 16)
#   -t, --time T           wall time per array element (default 01:00:00)
#   -e, --nevents N        events per grid point (default 1000)
#   --max-nclusters N      grid is nclusters = 1..N (default 15)
#   --max-nhits N          grid is nhits = 1..N (default 200)
#   --seed S               base random seed (default 0)
#   -r, --retry            resubmit only tasks of an existing OUTDIR that left no output
#   -f, --force            replace an OUTDIR planned with different settings
#   -n, --dry-run          print the sbatch commands without submitting
#   -m, --mail-user ADDR   email when the combine job ends or fails
#
# null_silhouette returns NaN where the silhouette score is undefined (outside
# 2 <= nclusters <= nhits - 1), at no cost. Any other point (1000 events of up to 200 hits)
# takes about 4 s on one core, so the default 30 jobs of 100 points on 16 CPUs
# finish within minutes. After the array, a dependent job runs `combine`, which also lists any
# tasks that left no output; rerun with -r to fill them in.
#
# Runs the code in the checkout this script lives in (REPO), whose .venv must exist.

set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
REPO=$(realpath "$here/../../..")

account="" outdir=scan points=100 cpus=16 runtime=01:00:00 nevents=1000
max_nclusters=15 max_nhits=200 seed=0 retry=0 force=0 dry_run=0 mail_user=""
while [[ $# -gt 0 && $1 == -* ]]; do
    case $1 in
        -A|--account) account=$2; shift ;;
        -o|--outdir) outdir=$2; shift ;;
        -k|--points-per-job) points=$2; shift ;;
        -c|--cpus) cpus=$2; shift ;;
        -t|--time) runtime=$2; shift ;;
        -e|--nevents) nevents=$2; shift ;;
        --max-nclusters) max_nclusters=$2; shift ;;
        --max-nhits) max_nhits=$2; shift ;;
        --seed) seed=$2; shift ;;
        -r|--retry) retry=1 ;;
        -f|--force) force=1 ;;
        -n|--dry-run) dry_run=1 ;;
        -m|--mail-user) mail_user=$2; shift ;;
        -h|--help) sed -n '2,/^$/s/^# \{0,1\}//p' "$0"; exit 0 ;;
        --) shift; break ;;
        *) break ;;  # first unknown option: it and the rest go to sbatch
    esac
    shift
done
if [[ -z $account ]]; then
    echo "Give a NERSC account with -A (see 'iris -a'); -h for help." >&2
    exit 2
fi
if [[ ! -x $REPO/.venv/bin/python ]]; then
    echo "No environment at $REPO/.venv -- run 'uv sync' first." >&2
    exit 1
fi

mkdir -p "$outdir"
OUTDIR=$(realpath "$outdir")
export REPO OUTDIR
scan=("$REPO/.venv/bin/python" "$here/null_silhouette_scan.py")

if [[ $retry -eq 1 ]]; then
    array=$("${scan[@]}" plan "$OUTDIR" --missing)
    if [[ -z $array ]]; then
        echo "Every task of $OUTDIR has output; nothing to resubmit." >&2
        exit 0
    fi
else
    plan_opts=(--max-nclusters "$max_nclusters" --max-nhits "$max_nhits" --nevents "$nevents"
               --points-per-task "$points" --seed "$seed")
    [[ $force -eq 1 ]] && plan_opts+=(--force)
    if [[ $dry_run -eq 1 && ! -f $OUTDIR/manifest.json ]]; then
        # Don't leave a manifest behind for a dry run: plan into a throwaway directory.
        tmp=$(mktemp -d)
        ntasks=$("${scan[@]}" plan "$tmp" "${plan_opts[@]}")
        rm -rf "$tmp"
    else
        ntasks=$("${scan[@]}" plan "$OUTDIR" "${plan_opts[@]}")
    fi
    array=0-$((ntasks - 1))
fi

cd "$here"
mkdir -p logs

mail_opts=()
[[ -n $mail_user ]] && mail_opts=(--mail-user="$mail_user" --mail-type=END,FAIL)

run_cmd=(sbatch --parsable --account="$account" --array="$array" --cpus-per-task="$cpus"
         --time="$runtime" --export=ALL "$@" null_silhouette.slurm run)
combine_cmd=(sbatch --parsable --account="$account" --job-name=null_silhouette_combine
             --output="logs/%x_%j.out" --cpus-per-task=2 --time=00:10:00 --export=ALL
             "${mail_opts[@]}" "$@")

if [[ $dry_run -eq 1 ]]; then
    echo "${run_cmd[*]}"
    echo "${combine_cmd[*]} --dependency=afterany:<jobid> null_silhouette.slurm combine"
    exit 0
fi

jobid=$("${run_cmd[@]}")
echo "array job $jobid: tasks $array -> $OUTDIR/parts/"
combine_id=$("${combine_cmd[@]}" --dependency="afterany:$jobid" null_silhouette.slurm combine)
echo "combine job $combine_id -> $OUTDIR/null_silhouette.hdf5"
