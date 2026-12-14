# Null silhouette scan

Evaluates `BIBgen.toys.null_silhouette` (mean and std of the k-means silhouette score on pure
Gaussian noise) over a grid of `nclusters` = 1..15 and `nhits` = 1..200 on Perlmutter CPU nodes,
and writes everything to one hdf5 file.

```bash
./submit_null_silhouette.sh -A <nersc_account> -o scan            # 30 jobs of 100 points
./submit_null_silhouette.sh -A <nersc_account> -o scan -k 1       # one job per grid point
./submit_null_silhouette.sh -A <nersc_account> -o scan -r         # resubmit tasks that left no output
```

`-k/--points-per-job` sets how many grid points one array element handles; each element spreads
its points over `-c/--cpus` worker processes. `-h` lists all options; anything after them is
passed to `sbatch` (e.g. `--qos=debug`). `-n` prints the commands without submitting.

Output, `scan/null_silhouette.hdf5`:

| dataset     | shape      |                                   |
|-------------|------------|-----------------------------------|
| `nclusters` | (15,)      | 1..15                             |
| `nhits`     | (200,)     | 1..200                            |
| `mean`      | (15, 200)  | `mean[k-1, n-1]` for k clusters, n hits |
| `std`       | (15, 200)  | likewise                          |

The attributes record the scan settings (`nevents`, `seed`, ...) and whether it is `complete`.
The silhouette score is only defined for 2 <= nclusters <= nhits - 1; elsewhere (including all
of `nclusters = 1`) `null_silhouette` returns NaN, and so does the scan.

Each point seeds numpy from `(seed, nclusters, nhits)`, so results do not depend on
`--points-per-job` or the number of CPUs. The stages can also be run by hand, without Slurm:

```bash
python null_silhouette_scan.py plan scan --points-per-task 100   # prints the number of tasks
python null_silhouette_scan.py run scan --task 0
python null_silhouette_scan.py combine scan
```
