# GA Quantum Basis Optimizer

This program optimizes the exponents and size of a Gaussian basis set. A genetic algorithm (GA) and a neural network propose candidate basis sets. MOLCAS calculates their energies.

## First run, step by step

| What do you want to do? | Start here |
|---|---|
| Run an experiment on COSMOS | [COSMOS walkthrough](#cosmos) |
| Try the program without MOLCAS | [Local test](#local-test) |
| Run a real calculation on your computer | [Local MOLCAS](#local-molcas) |
| Distribute one experiment across several nodes | [MPI](#mpi) |

These commands use **Bash on Linux**. Run each block in order in the same terminal. If a step fails, check [Troubleshooting](#troubleshooting) before continuing.

<a id="cosmos"></a>
### A. COSMOS — from setup to results

[run.slurm](run.slurm) requests **two nodes with 16 MPI ranks per node** by default. This walkthrough uses calcium (Ca).

#### 1. Open the project directory

Log in to COSMOS. If you already have the project, use `cd` to enter its directory. Otherwise, download a fresh copy.

```bash
git clone https://github.com/s26435/GA-quantum-basis.git
cd GA-quantum-basis
```

Check that you are in the directory containing `main.py` and that the required files are present.

```bash
pwd
ls -l main.py INPUT run.slurm src/execution.py templates/INPUT_CA seeds/CA.json requirements.txt
bash -n run.slurm
command -v sbatch
```

You should see all the listed files. A successful `bash -n` check prints nothing. The last command should print the path to `sbatch`. If files are missing, check which version you have on the cluster. Cloning a repository only retrieves committed files available on the remote.

#### 2. Check your allocation, software and storage

```bash
head -n 16 run.slurm
```

Check the project account (`-A`), notification address (`--mail-user`) and time limit (`-t`). The script requests 168 hours and 5300 MB per CPU under project `lu2026-2-9`. Edit the directives in `run.slurm` before submitting if your account, email address or resource requirements differ.

The following paths match the script defaults. Replace them with your own **absolute paths** if needed.

```bash
export GA_PYTHON=/lunarc/nobackup/projects/omolcas/jwolski/envs/ga-basis/bin/python
export GA_MOLCAS_ROOT=/lunarc/nobackup/projects/omolcas/8.6.NEW
export GA_RESULT_ROOT=/lunarc/nobackup/projects/omolcas/jwolski/results

"$GA_PYTHON" --version
"$GA_PYTHON" -c 'import torch, numpy, matplotlib; print("Import OK")'
ls -l "$GA_MOLCAS_ROOT/bin/cmocorr.exe"
ls -l "$GA_MOLCAS_ROOT/molcas" "$GA_MOLCAS_ROOT/bin/molcas" "$GA_MOLCAS_ROOT/sbin/molcas.driver" 2>/dev/null
type -P molcas
mkdir -p "$GA_RESULT_ROOT"
test -w "$GA_RESULT_ROOT" && echo "Write access OK"
df -h "$GA_RESULT_ROOT"
```

Look for Python 3.10 or later, the messages `Import OK` and `Write access OK`, and the CMOCORR executable. The batch script looks for `molcas` in the installation root, then `bin/molcas`, `sbin/molcas.driver` and finally `molcas` on the job’s `PATH`. Only one needs to exist. To select a specific commercial MOLCAS driver, export `GA_MOLCAS_CMD` with its absolute path before submission. Verify the `MOLCAS driver:` line in the job log. The script does not invoke `Tools/pymolcas/pymolcas.py` directly. Check your project quota separately because `df` reports free space across the filesystem. The batch script loads `GCC/12.2.0 OpenMPI/4.1.4 HDF5` in that order. Use `module spider HDF5` to find compatible combinations. Override the defaults with `GA_GCC_MODULE`, `GA_MPI_MODULE` and `GA_HDF5_MODULE` if your MOLCAS or mpi4py installation requires a different combination. The script uses `rsync` on the compute node.

#### 3. Validate the basis before starting calculations

```bash
"$GA_PYTHON" main.py --input templates/INPUT_CA --check-input
```

For calcium, expect `blocks: (20, 16, 6, 4, 2)` followed by 48 exponents. The file path will depend on where you cloned the project. This command checks the parser and initial values. It does not run MOLCAS or verify its installation.

**Optional queue and file transfer test.** Submit a short job that performs the same input check. It creates a separate results directory without GA metrics. Use step 5 to check its status.

```bash
sbatch --time=00:10:00 run.slurm --input templates/INPUT_CA --check-input
```

#### 4. Submit the experiment

Run **one** of the commands below from the directory containing `main.py`. Each call to `sbatch` submits a new job.

**One calcium experiment**

```bash
sbatch run.slurm --input templates/INPUT_CA
```

**Five independent calcium experiments, with at most two running at once**

```bash
sbatch --array=1-5%2 run.slurm --input templates/INPUT_CA
```

**Your own complete MOLCAS input file**, saved as `my_INPUT` in the project directory

```bash
sbatch run.slurm --input ./my_INPUT
```

Relative paths for `--input` and `--seed` are resolved from the submission directory. The script copies the code and inputs when the job receives a node. **Keep the files unchanged while jobs are queued** if you want every job to use the same version.

SLURM should print a message such as `Submitted batch job 123456`. Save that number. It confirms that SLURM accepted the job. Run full calculations through `sbatch` and keep the login node free for lightweight tasks.

#### 5. Monitor progress

Replace `123456` with your job ID.

```bash
JOB=123456
squeue -j "$JOB"
sacct -j "$JOB" --format=JobID,State,Elapsed,ExitCode
```

| State | Meaning |
|---|---|
| `PENDING` / `PD` | Waiting for resources. Log files may not exist yet. |
| `RUNNING` / `R` | The job is running. |
| `COMPLETED` | Check the exit code and the transfer confirmation. |
| `FAILED`, `TIMEOUT`, `OUT_OF_MEMORY` | Inspect the error log and check whether the results were copied. |

For a single job, view the logs from the project directory.

```bash
tail -n 30 "ga-$JOB.stderr"
tail -f "ga-$JOB.stdout"
```

Press `Ctrl+C` to stop following the log. The job keeps running. Each array task has its own job ID for the `%j` log filename. To find the log for a particular run, list the files and their destinations.

```bash
ls -lt ga-*.stdout ga-*.stderr
grep -H '^Destination:' ga-*.stdout
```

#### 6. Locate and verify the results

After the single job finishes, run the following in the same terminal where you set `JOB`.

```bash
grep -E '^(Destination:|Verified results:|BEST_)' "ga-$JOB.stdout"
RESULT=$(sed -n 's/^Destination: //p' "ga-$JOB.stdout" | tail -n 1)
if [[ -n "$RESULT" && -f "$RESULT/job_info.txt" ]]; then
    cat "$RESULT/job_info.txt"
    ls -lh "$RESULT"
    if [[ -f "$RESULT/metrics.csv" ]]; then
        tail -n 3 "$RESULT/metrics.csv"
    fi
else
    echo "No verified results directory yet. Check the job status and stderr."
fi
```

For a successful full run, look for **`Verified results:`**, **`exit_code=0`** and data rows in `metrics.csv`. The earlier `Destination:` message only identifies the planned output path. A job submitted with `--check-input` skips training and produces no `metrics.csv`.

A completed run has a directory structure like this.

```text
$GA_RESULT_ROOT/
└── ga_123456_0.a8Kf92Ls/
    └── results/
        ├── job_info.txt
        ├── config.json
        ├── metrics.csv
        ├── populations.csv
        ├── out.log
        ├── model_be.ckpt
        ├── cache/energy.sqlite
        └── workspace/
```

Every run gets its own directory, including each array task. MPI writes directly into `.partial` on shared storage. Only the SQLite cache is copied from local scratch. Single-task runs copy the entire run from scratch. The script verifies transferred files with `rsync` checksums before renaming `.partial` to `results`. It removes its private scratch directory only after both the program and verification succeed. The project and other runs are left untouched.

**Allow time for the transfer within the job limit.** If the copy or checksum check fails, the script exits with code 74 and leaves the original files in place. COSMOS clears local scratch when a job ends. The entry in `slurm_save_files` allows the cluster to attempt recovery after an interruption. See the [LUNARC local disk guide](https://lunarc-documentation.readthedocs.io/en/latest/manual/submitting_jobs/manual_local_disk/).

<a id="local-test"></a>
### B. Test locally without MOLCAS or a cluster

Start in the directory containing `main.py`. You need Python 3.10 or later with `venv`. The requirements file includes large NVIDIA packages even though the default device is the CPU.

```bash
python3 --version
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python main.py --help
python main.py --input templates/INPUT_SI --check-input
python -m unittest discover -s tests -v
python smoke_parallel.py
```

For silicon, expect `(16, 11, 8, 6, 4, 3)`. The test suite should finish with `OK`. Batch script tests are skipped if Bash or `rsync` is missing. The last command evaluates two batches with a simulated MOLCAS executable and prints `OK` followed by the scores. When you open a new terminal, reactivate the environment with `source venv/bin/activate` from the project directory.

<a id="local-molcas"></a>
### C. Run a full experiment on your computer

Complete the local test first. You need a working MOLCAS installation with CMOCORR support. The example assumes that `molcas` is on your `PATH`. If your executable has another name, set `GA_MOLCAS_CMD` to its absolute path. Set `MOLCAS` to the installation directory if required.

```bash
command -v "${GA_MOLCAS_CMD:-molcas}"
df -h .
```

If the first command prints nothing, configure MOLCAS before starting the GA. The default free-space reserve is 150 GiB. This example uses two workers and creates a separate directory for each run. Run the entire block from the project root.

```bash
(
    set -e
    project="$PWD"
    mkdir -p "$project/runs"
    run=$(mktemp -d "$project/runs/local.XXXXXXXX")
    echo "Results: $run"
    cd "$run"
    export GA_LOCAL_WORKERS=2
    export GA_WORK_ROOT="$run/workspace"
    export GA_DB_PATH="$run/cache/energy.sqlite"
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python "$project/main.py" --input "$project/templates/INPUT_CA"
)
```

The shortest command is `python main.py`. It uses the project-root `INPUT` file, appends metrics and logs in the current directory and can overwrite an existing model. Use the isolated setup above for concurrent experiments.

<a id="troubleshooting"></a>
## Troubleshooting

| Symptom | What to check |
|---|---|
| `Missing file` or `No such file or directory` | Run `pwd` and repeat step 1. Check the Python and MOLCAS paths in step 2. |
| `ModuleNotFoundError` | Run `python -c 'import sys; print(sys.executable)'`. On COSMOS, install dependencies in the environment selected by `GA_PYTHON`. |
| Missing `SNIC_TMP` | Submit the COSMOS script through `sbatch`. For a local run, use `python main.py`. |
| `NEW placeholders require an explicit --seed file` | Supply the matching seed file, for example `--seed seeds/CA.json` for the calcium template. |
| `Set --min-mask-size between 1 and …` | If the basis has fewer than 19 exponents, choose a suitable threshold, for example `--min-mask-size 8` for a basis with 10 exponents. |
| `Bootstrap reference calculation failed` | Check `workspace/reference/*/reference_case_0000/run.out`, the orbital file and CMOCORR availability. |
| `Workspace free space below configured limit` | Check disk space and project quota. Set `GA_MIN_FREE_GIB` to a suitable reserve before starting the job. |
| Only `.partial` exists or the exit code is 74 | Read `ga-*.stderr` and check destination space and permissions. Keep the incomplete copy for diagnosis. |
| `Best path` points to a missing directory | Replace the `scratch_path` prefix with `result_path` from `job_info.txt`. Paths logged during the run refer to scratch. |

<a id="mpi"></a>
## MPI

MPI distributes one experiment across multiple processes. Install `mpi4py` against a compatible MPI implementation. On a cluster, use allocated nodes with a shared working directory and matching paths to the project, Python and MOLCAS. This example assumes an active Python environment and an available `mpiexec` launcher.

```bash
python -m pip install mpi4py
mpiexec -n 3 python smoke_parallel.py --mpi
```

After the test passes, use a 16-process allocation with a real MOLCAS installation for the following example.

```bash
mpiexec -n 16 python main.py --mpi --input templates/INPUT_SI
```

Rank 0 runs the GA, training and SQLite. The other 15 ranks evaluate MOLCAS cases. MPI mode needs at least two ranks. For SQLite in WAL mode, point `GA_DB_PATH` to local storage on rank 0. Give each experiment a separate working directory and `GA_WORK_ROOT`. On COSMOS, `run.slurm` selects MPI automatically for multiple tasks. The default 32 ranks provide one coordinator and 31 workers. All nodes must see the same writable and executable `GA_RESULT_ROOT`. Confirm that `MPI ranks per node` in the job log lists both hosts. Rank 0 must be on the batch host for cache transfer.

To use the single-node local pool instead, override all task settings:

```bash
sbatch -N 1 -n 1 --ntasks-per-node=1 -c 16 run.slurm --input templates/INPUT_CA
```

## INPUT format and initial exponents

The [parser](src/build_input.py) supports one `/ inline` basis. The nuclear charge and maximum angular momentum are followed by shell blocks. Each block contains the primitive and contraction counts, exponents and a coefficient matrix with one row per primitive. Numeric data may span lines and use Fortran `D` notation. A full calculation requires a complete MOLCAS input file.

| Input | Source of initial exponents |
|---|---|
| Explicit `--seed` | The supplied file takes precedence. |
| Numeric exponents in INPUT | The program reads the exponents directly from the basis. |
| INPUT exactly matches a bundled [template](templates/) | The program selects the corresponding file in [seeds/](seeds/). |
| Custom template with `NEW1`, `NEW2`, … | Supply `--seed` explicitly. |

Keep all blocks in the same format. The parser rejects a mix of numeric exponents and markers. The seed file accepts a JSON array, an object with an `alphas` field or whitespace-separated numbers. Supply one positive exponent per primitive in block order. The `--seed` option sets **initial exponents**. It does not set the random number generator seed.

## Algorithm and configuration

The [GA](src/ga.py) optimizes log exponents and a binary mask of active functions. It uses tournament selection, uniform crossover and mutation. The [neural generator](src/model.py) proposes part of each new population. For valid calculations, the algorithm minimizes the following objective.

```text
fitness = energy + λ × active_exponent_count + cmocorr_lambda × orbital_penalty
```

The mask weight λ varies with the smoothed energy error. Fitness for [cached results](src/cache.py) is recalculated with the current weights. Candidates below the minimum mask size receive a penalty.

Defaults are defined in [src/config.py](src/config.py). The `config.json` file saved at the end of a run records the experiment settings. `main.py` does not load it automatically.

| Setting | Default |
|---|---|
| `population_size`, `generations` | 30 individuals, up to 1000 generations |
| `blocks`, `genome_size` | Inferred from INPUT by `main.py` |
| `min_mask_size` | 19 |
| `start_lambda`, `end_lambda` | 0.05 and 0.005 |
| `ground_truth` | Energy from the reference calculation |
| `elite_frac`, `tournament_k`, `crossover_p` | 0.2, tournament size 3, 0.9 |
| `mutation_p`, `mutation_sigma`, `mask_flip_p` | 0.6, 10 and 0.01 |
| `gen_percent`, `zdim`, `lr`, `weight_decay` | 0.3, 16, 0.001 and 0.0001 |
| `cmocorr_enabled`, `cmocorr_lambda` | Enabled, 0.000001 |
| `early_stopping_patience`, `error_threshold_early_stopping` | 500 generations, 0.000001 |
| `device`, `GA_LOCAL_WORKERS` | CPU, 15 local workers. COSMOS uses the CPU count per task in single-task mode only. |
| `energy_run_timeout` | 300 seconds for the main MOLCAS invocation |

## Reading results and using the tools

| File | Contents |
|---|---|
| `metrics.csv` | One row per generation. `best_fit` includes penalties, `best_energy` is the selected candidate’s energy, `best_len` counts active exponents and `error` is the absolute energy error. |
| `populations.csv` | Exponents, mask and two legacy fitness columns. Both currently contain the same score. |
| `out.log` | Optimization progress, best exponents and mask. |
| `workspace/gen_*/` | Per-case directories with INPUT, parameters, `run.out` and `energy.txt` for evaluated cases. |
| `workspace/reference/` | CMOCORR references separated by input content and initial exponents. |
| `model_be.ckpt` | Default filename for all elements. Stores the models and optimizers. It cannot restore the complete GA state from the last generation. |
| `cache/energy.sqlite` | Calculation results available for reuse. |

After setting `RESULT` in step 6, run this command from the project directory to count cases and save a report.

```bash
python3 scripts/count_runs.py "$RESULT/workspace" --csv "$RESULT/cases.csv" --json "$RESULT/summary.json"
```

Set `run_dir` and `ground_truth` for your experiment in [analize.py](scripts/analize.py) before generating plots. [comp.py](scripts/comp.py) reads the first two rows of `tmp.txt` in the `populations.csv` format and writes `compare.png`.

**Use [cleanup.sh](cleanup.sh) with care.** It deletes `workspace/`, `cache/` and output files in the current directory without verifying backups. You do not need to run it after a COSMOS job.

## Author and license

Jan Wolski · [License terms](LICENSE)
