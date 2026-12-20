#!/bin/bash
#SBATCH -J ga_basis
#SBATCH -A lu2026-2-9
#SBATCH -t 168:00:00
#SBATCH -N 2
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=5300M
#SBATCH --no-requeue
#SBATCH -o ga-%j.stdout
#SBATCH -e ga-%j.stderr
#SBATCH --mail-user=j.wolski.944@studms.ug.edu.pl
#SBATCH --mail-type=END,FAIL

set -euo pipefail
umask 077

project=${SLURM_SUBMIT_DIR:?Submit from the project directory}
scratch=${SNIC_TMP:?This job needs local scratch on COSMOS}
job=${SLURM_JOB_ID:?Missing SLURM job ID}
nodes=${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-1}}
tasks=${SLURM_NTASKS:-1}
echo "Job $job: nodes=$nodes tasks=$tasks cpus_per_task=${SLURM_CPUS_PER_TASK:-unset}"
if (( nodes > tasks || tasks < 1 )); then
    echo "Invalid allocation: nodes=$nodes tasks=$tasks. Allocate at least one task per node." >&2
    exit 2
fi
cd "$project"
module purge
# COSMOS exposes HDF5 only after its compiler and MPI modules are loaded.
module load "${GA_GCC_MODULE:-GCC/12.2.0}" "${GA_MPI_MODULE:-OpenMPI/4.1.4}" "${GA_HDF5_MODULE:-HDF5}"
module list
if (( tasks > 1 )); then
    command -v mpirun
    export GA_MPI_TASKS="$tasks" GA_MPI_NODES="$nodes"
    export GA_BATCH_HOST="$(hostname)"
fi

base=/lunarc/nobackup/projects/omolcas
export PYTHON="${GA_PYTHON:-$base/jwolski/envs/ga-basis/bin/python}"
export MOLCAS="${GA_MOLCAS_ROOT:-$base/8.6.NEW}"
# Use the installed MOLCAS driver for both SEWARD and CMOCORR.
driver=${GA_MOLCAS_CMD:-}
if [[ -z "$driver" ]]; then
    for candidate in "$MOLCAS/molcas" "$MOLCAS/bin/molcas" "$MOLCAS/sbin/molcas.driver"; do
        if [[ -f "$candidate" && -x "$candidate" ]]; then
            driver=$candidate
            break
        fi
    done
    driver=${driver:-molcas}
fi
if [[ "$driver" != */* ]]; then
    driver=$(type -P "$driver" || true)
fi
if [[ ! -f "$driver" || ! -x "$driver" ]]; then
    echo "Missing executable MOLCAS driver. Set GA_MOLCAS_CMD to the full path of the commercial molcas launcher." >&2
    exit 23
fi
# Keep the original launcher name even if it is a symlink.
[[ "$driver" == /* ]] || driver="$PWD/$driver"
export GA_MOLCAS_CMD="$driver"
echo "MOLCAS root: $MOLCAS"
echo "MOLCAS driver: $GA_MOLCAS_CMD"
results="${GA_RESULT_ROOT:-$base/jwolski/results}"
for path in "$PYTHON" "$MOLCAS/bin/cmocorr.exe" "$project/main.py"; do
    if [[ ! -f "$path" ]]; then
        echo "Missing file: $path" >&2
        exit 1
    fi
done
"$PYTHON" --version
command -v rsync >/dev/null
mkdir -p "$results"
results=$(realpath "$results")
scratch=$(realpath "$scratch")
if [[ "$results/" == "$scratch/"* ]]; then
    echo "Results must be outside the temporary filesystem directory." >&2
    exit 2
fi

# Reserve a unique destination even if a job ID is reused or a job restarts.
prefix="ga_${job}_${SLURM_ARRAY_TASK_ID:-0}"
destination=$(mktemp -d "$results/$prefix.XXXXXXXX")
local_run=$(mktemp -d "$scratch/$prefix.XXXXXXXX")
partial="$destination/.partial"
mkdir "$partial"
# Only rank zero uses the local SQLite database. MPI cases need shared paths.
run=$local_run
if (( tasks > 1 )); then
    run=$partial
fi
echo "Scratch: $local_run"
echo "Working directory: $run"
echo "Destination: $destination/results"

# COSMOS attempts recovery into the submit directory on walltime termination.
printf '%s\n' "${local_run##*/}" >> "$scratch/slurm_save_files"

save_results() {
    local status=$? differences
    trap - EXIT
    trap 'exit 143' TERM
    trap 'exit 130' INT
    cd "$project"
    printf 'job_id=%s\nnode=%s\nexit_code=%s\nfinished=%s\n' \
        "$job" "$(hostname)" "$status" "$(date -Is)" > "$run/job_info.txt"

    printf 'scratch_path=%s\nresult_path=%s\n' "$run" "$destination/results" >> "$run/job_info.txt"

    local source="$local_run/" target="$partial/"
    if (( tasks > 1 )); then
        # The rest of the MPI output is already on shared storage.
        source="$local_run/cache/"
        target="$partial/cache/"
        mkdir -p "$target"
    fi
    # --delete is confined to the dry run so extra destination files are reported.
    if ! rsync -a -- "$source" "$target" ||
       ! differences=$(rsync -acn --delete --itemize-changes -- "$source" "$target") ||
       [[ -n "$differences" ]]; then
        echo "Copy or checksum verification failed: ${differences:-rsync error}" >&2
        echo "Incomplete copy: $partial. Scratch retained: $local_run" >&2
        exit 74
    fi
    mv -T -- "$partial" "$destination/results"
    echo "Verified results: $destination/results (program exit $status)"
    if (( status == 0 )); then
        # Only the directory allocated by this invocation can be removed.
        [[ "$local_run" == "$scratch/$prefix."???????? && ! -L "$local_run" ]] || exit 74
        rm -rf --one-file-system -- "$local_run"
    else
        echo "Job failed. Leaving scratch for cluster recovery: $local_run" >&2
    fi
    exit "$status"
}

# Snapshot only program inputs. Existing runs, caches and metrics stay out.
cp -L main.py INPUT requirements.txt "$run/"
rsync -aL --exclude='__pycache__/' --exclude='*.pyc' src templates seeds "$run/"
args=()
while (( $# )); do
    case "$1" in
        --input|--seed)
            option=$1
            shift
            source_file=${1:?Missing file argument}
            ;;
        --input=*|--seed=*)
            option=${1%%=*}
            source_file=${1#*=}
            ;;
        --mpi)
            if (( tasks < 2 )); then
                echo "--mpi requires at least two SLURM tasks" >&2
                exit 2
            fi
            shift
            continue
            ;;
        *)
            args+=("$1")
            shift
            continue
            ;;
    esac
    target="$run/selected_${option#--}"
    cp -L -- "$source_file" "$target"
    args+=("$option" "$target")
    shift
done

export GA_LOCAL_WORKERS=${SLURM_CPUS_PER_TASK:?Missing CPU allocation}
export GA_WORK_ROOT="$run/workspace" GA_DB_PATH="$local_run/cache/energy.sqlite"
mkdir -p "$local_run/cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MOLCAS_NPROCS=1 MOLCAS_MEM=4096
export PYTHONDONTWRITEBYTECODE=1

cd "$run"
trap save_results EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
if (( tasks > 1 )); then
    mpirun -np "$tasks" "$PYTHON" -X faulthandler -u main.py --mpi "${args[@]}"
else
    "$PYTHON" -X faulthandler -u main.py "${args[@]}"
fi
