#!/bin/bash
#SBATCH -J ga_basis
#SBATCH -A lu2026-2-9
#SBATCH -t 168:00:00
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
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
if [[ ${SLURM_NNODES:-1} != 1 || ${SLURM_NTASKS:-1} != 1 ]]; then
    echo "Use one node and one task with multiple CPUs for this local-scratch script." >&2
    exit 2
fi
cd "$project"
module purge
module load HDF5

base=/lunarc/nobackup/projects/omolcas
export PYTHON="${GA_PYTHON:-$base/jwolski/envs/ga-basis/bin/python}"
export MOLCAS="${GA_MOLCAS_ROOT:-$base/8.6.NEW}"
export PYMOLCAS="$MOLCAS/Tools/pymolcas/pymolcas.py"
results="${GA_RESULT_ROOT:-$base/jwolski/results}"
for path in "$PYTHON" "$MOLCAS/bin/cmocorr.exe" "$PYMOLCAS" "$project/main.py"; do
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
run=$(mktemp -d "$scratch/$prefix.XXXXXXXX")
partial="$destination/.partial"
mkdir "$partial"
echo "Scratch: $run"
echo "Destination: $destination/results"

# COSMOS attempts recovery into the submit directory on walltime termination.
printf '%s\n' "${run##*/}" >> "$scratch/slurm_save_files"

save_results() {
    local status=$? differences
    trap - EXIT
    trap 'exit 143' TERM
    trap 'exit 130' INT
    cd "$project"
    printf 'job_id=%s\nnode=%s\nexit_code=%s\nfinished=%s\n' \
        "$job" "$(hostname)" "$status" "$(date -Is)" > "$run/job_info.txt"

    printf 'scratch_path=%s\nresult_path=%s\n' "$run" "$destination/results" >> "$run/job_info.txt"

    # Include the entire isolated run, including SQLite sidecars and checkpoints.
    # --delete is confined to the dry run so extra destination files are reported.
    if ! rsync -a -- "$run/" "$partial/" ||
       ! differences=$(rsync -acn --delete --itemize-changes -- "$run/" "$partial/") ||
       [[ -n "$differences" ]]; then
        echo "Copy or checksum verification failed: ${differences:-rsync error}" >&2
        echo "Incomplete copy: $partial. Scratch retained: $run" >&2
        exit 74
    fi
    mv -T -- "$partial" "$destination/results"
    echo "Verified results: $destination/results (program exit $status)"
    if (( status == 0 )); then
        # Only the directory allocated by this invocation can be removed.
        [[ "$run" == "$scratch/$prefix."???????? && ! -L "$run" ]] || exit 74
        rm -rf --one-file-system -- "$run"
    else
        echo "Job failed. Leaving scratch for cluster recovery: $run" >&2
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
            echo "This batch script uses a local process pool." >&2
            exit 2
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
export GA_WORK_ROOT="$run/workspace" GA_DB_PATH="$run/cache/energy.sqlite"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MOLCAS_NPROCS=1 MOLCAS_MEM=4096
export PYTHONDONTWRITEBYTECODE=1
export GA_MOLCAS_CMD="$run/molcas"
cat > "$GA_MOLCAS_CMD" <<'LAUNCHER'
#!/bin/bash
exec "$PYTHON" "$PYMOLCAS" "$@"
LAUNCHER
chmod 700 "$GA_MOLCAS_CMD"

cd "$run"
trap save_results EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
"$PYTHON" -X faulthandler -u main.py "${args[@]}"
