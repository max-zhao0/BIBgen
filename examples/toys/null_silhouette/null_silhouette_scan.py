"""Scan BIBgen.toys.null_silhouette over a grid of (nclusters, nhits), split across Slurm jobs.

Three stages, all keyed on one output directory:

    python null_silhouette_scan.py plan    OUTDIR [--max-nclusters 15] [--max-nhits 200]
                                                  [--nevents 1000] [--points-per-task 100] [--seed 0]
    python null_silhouette_scan.py run     OUTDIR --task T [--workers N]
    python null_silhouette_scan.py combine OUTDIR [-o null_silhouette.hdf5]

``plan`` writes OUTDIR/manifest.json and prints the number of tasks. ``run`` evaluates the grid
points of task T (one Slurm array element) on N processes and writes OUTDIR/parts/task_T.hdf5.
``combine`` gathers every part into a single hdf5 file holding

    nclusters  (K,)    1..max_nclusters
    nhits      (H,)    1..max_nhits
    mean       (K, H)  mean silhouette score of k-means on pure Gaussian noise
    std        (K, H)  its standard deviation over events

``null_silhouette`` returns NaN where the silhouette score is undefined (outside
2 <= nclusters <= nhits - 1), and so do ``mean`` and ``std``. ``plan --missing`` lists the tasks
whose part file does not exist yet, so failed tasks can be resubmitted.

Each grid point seeds numpy from (seed, nclusters, nhits), so results do not depend on how points
are split into tasks or on the number of workers.
"""

import os

# KMeans and silhouette_score otherwise start one thread per visible CPU, which is far slower
# for these tiny problems (and oversubscribes the node under a process pool). Must be set
# before numpy/sklearn are imported.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import math
import sys
import time
from multiprocessing import Pool

import h5py
import numpy as np

from BIBgen.toys import null_silhouette

MANIFEST = "manifest.json"
PARTS = "parts"


def all_points(manifest):
    """Every grid point, in a fixed order."""
    return [(k, n)
            for k in range(1, manifest["max_nclusters"] + 1)
            for n in range(1, manifest["max_nhits"] + 1)]


def task_points(manifest, task):
    # Strided rather than contiguous, so every task gets a similar mix of cheap (small nhits)
    # and expensive (large nhits) points.
    return all_points(manifest)[task::manifest["ntasks"]]


def part_path(outdir, task):
    return os.path.join(outdir, PARTS, f"task_{task:05d}.hdf5")


def load_manifest(outdir):
    path = os.path.join(outdir, MANIFEST)
    if not os.path.isfile(path):
        sys.exit(f"No {path}: run `plan` first")
    with open(path) as f:
        return json.load(f)


def missing_tasks(outdir, manifest):
    return [t for t in range(manifest["ntasks"]) if not os.path.isfile(part_path(outdir, t))]


def compress_ids(ids):
    """[0, 1, 2, 5, 7, 8] -> '0-2,5,7-8' (Slurm --array syntax)."""
    ranges = []
    for i in ids:
        if ranges and i == ranges[-1][1] + 1:
            ranges[-1][1] = i
        else:
            ranges.append([i, i])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in ranges)


def plan(args):
    os.makedirs(os.path.join(args.outdir, PARTS), exist_ok=True)
    path = os.path.join(args.outdir, MANIFEST)

    if args.missing:
        manifest = load_manifest(args.outdir)
        print(compress_ids(missing_tasks(args.outdir, manifest)))
        return 0

    manifest = {
        "max_nclusters": args.max_nclusters,
        "max_nhits": args.max_nhits,
        "nevents": args.nevents,
        "seed": args.seed,
    }
    npoints = len(all_points(manifest))
    if npoints == 0:
        sys.exit("The grid is empty")
    manifest["points_per_task"] = args.points_per_task
    manifest["ntasks"] = math.ceil(npoints / args.points_per_task)

    if os.path.isfile(path):
        with open(path) as f:
            old = json.load(f)
        if old != manifest:
            if os.listdir(os.path.join(args.outdir, PARTS)) and not args.force:
                sys.exit(f"{path} exists with different settings and {PARTS}/ is not empty; "
                         "use a new OUTDIR, or --force to discard the old parts")
            for name in os.listdir(os.path.join(args.outdir, PARTS)):
                os.remove(os.path.join(args.outdir, PARTS, name))

    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(manifest["ntasks"])
    print(f"{npoints} grid points in {manifest['ntasks']} tasks", file=sys.stderr)
    return 0


def evaluate(point_and_settings):
    (nclusters, nhits), nevents, seed = point_and_settings
    np.random.seed([seed, nclusters, nhits])
    start = time.time()
    failed = False
    try:
        mean, std = null_silhouette(nclusters, nhits, nevents=nevents)
    except Exception as e:  # record and carry on: one bad point should not lose the task
        print(f"nclusters={nclusters} nhits={nhits} failed: {e!r}", file=sys.stderr, flush=True)
        mean, std, failed = np.nan, np.nan, True
    return nclusters, nhits, float(mean), float(std), failed, time.time() - start


def run(args):
    manifest = load_manifest(args.outdir)
    if not 0 <= args.task < manifest["ntasks"]:
        sys.exit(f"--task {args.task} out of range: the plan has {manifest['ntasks']} tasks")
    points = task_points(manifest, args.task)
    workers = args.workers or len(os.sched_getaffinity(0))
    print(f"task {args.task}: {len(points)} points, {manifest['nevents']} events each, "
          f"{workers} workers", flush=True)

    jobs = [(p, manifest["nevents"], manifest["seed"]) for p in points]
    results = []
    with Pool(workers) as pool:
        for k, n, mean, std, failed, dt in pool.imap_unordered(evaluate, jobs):
            print(f"  nclusters={k:3d} nhits={n:4d}  mean={mean:.4f} std={std:.4f}  ({dt:.1f} s)",
                  flush=True)
            results.append((k, n, mean, std, failed))
    results.sort()

    # Write to a temporary name and rename, so a part file only exists once it is complete.
    final = part_path(args.outdir, args.task)
    tmp = final + f".tmp{os.getpid()}"
    with h5py.File(tmp, "w") as f:
        f["nclusters"] = np.array([r[0] for r in results], dtype=np.int64)
        f["nhits"] = np.array([r[1] for r in results], dtype=np.int64)
        f["mean"] = np.array([r[2] for r in results])
        f["std"] = np.array([r[3] for r in results])
        f["failed"] = np.array([r[4] for r in results], dtype=bool)
    os.replace(tmp, final)
    print(f"wrote {final}")
    return 0


def combine(args):
    manifest = load_manifest(args.outdir)
    nclusters = np.arange(1, manifest["max_nclusters"] + 1)
    nhits = np.arange(1, manifest["max_nhits"] + 1)
    mean = np.full((len(nclusters), len(nhits)), np.nan)
    std = np.full_like(mean, np.nan)
    errored = 0

    for task in range(manifest["ntasks"]):
        path = part_path(args.outdir, task)
        if not os.path.isfile(path):
            continue
        with h5py.File(path, "r") as f:
            i = np.asarray(f["nclusters"]) - 1
            j = np.asarray(f["nhits"]) - 1
            mean[i, j] = f["mean"]
            std[i, j] = f["std"]
            errored += int(np.sum(f["failed"]))

    missing = missing_tasks(args.outdir, manifest)

    out = args.output if os.path.isabs(args.output) else os.path.join(args.outdir, args.output)
    with h5py.File(out, "w") as f:
        f["nclusters"] = nclusters
        f["nhits"] = nhits
        f["mean"] = mean
        f["std"] = std
        for key, value in manifest.items():
            f.attrs[key] = value
        f.attrs["complete"] = not missing and errored == 0
        f.attrs["note"] = ("mean/std are NaN where the silhouette score is undefined "
                           "(nclusters < 2 or nclusters > nhits - 1)")
    print(f"wrote {out}: {int(np.sum(~np.isnan(mean)))} of {mean.size} points have a score")

    if missing:
        print(f"{len(missing)} of {manifest['ntasks']} tasks have no output: "
              f"--array={compress_ids(missing)}", file=sys.stderr)
    if errored:
        print(f"{errored} points raised errors and are NaN; see the task logs", file=sys.stderr)
    return 1 if (missing or errored) else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)

    p = sub.add_parser("plan", help="write the manifest and print the number of tasks")
    p.add_argument("outdir")
    p.add_argument("--max-nclusters", type=int, default=15)
    p.add_argument("--max-nhits", type=int, default=200)
    p.add_argument("--nevents", type=int, default=1000, help="events per grid point")
    p.add_argument("--points-per-task", type=int, default=100,
                   help="grid points combined into one job (1 = one job per point)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--missing", action="store_true",
                   help="print the ids of tasks without output (Slurm --array syntax) instead")
    p.add_argument("-f", "--force", action="store_true",
                   help="replace a manifest with different settings, deleting its parts")
    p.set_defaults(func=plan)

    p = sub.add_parser("run", help="evaluate the grid points of one task")
    p.add_argument("outdir")
    p.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", -1)),
                   help="task index (default: $SLURM_ARRAY_TASK_ID)")
    p.add_argument("--workers", type=int, default=0,
                   help="processes to use (default: every CPU this job may run on)")
    p.set_defaults(func=run)

    p = sub.add_parser("combine", help="merge all parts into one hdf5 file")
    p.add_argument("outdir")
    p.add_argument("-o", "--output", default="null_silhouette.hdf5",
                   help="output file, relative to OUTDIR unless absolute")
    p.set_defaults(func=combine)

    args = parser.parse_args()
    if args.stage == "plan" and args.points_per_task < 1:
        parser.error("--points-per-task must be at least 1")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
