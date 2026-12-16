#!/usr/bin/env bash
#SBATCH --job-name=ll-grid-k2
#SBATCH --array=1-24
#SBATCH --cpus-per-task=6
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=runs/grid_k2_logs/slurm-%A_%a.out
#SBATCH --error=runs/grid_k2_logs/slurm-%A_%a.err

set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  repo_directory="$SLURM_SUBMIT_DIR"
else
  repo_directory="$(cd "$(dirname "$0")/../.." && pwd)"
fi
cd "$repo_directory"
[[ -f Project.toml && -f config/grid_k2_study.toml ]] || {
  echo "Submit from the LearningLindbladian repository root." >&2
  exit 2
}

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export JULIA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-6}"

configs=(
  config/grid_k2_n4.toml
  config/grid_k2_n9.toml
  config/grid_k2_n16.toml
)
replicates_per_size=8
task_zero_based=$((SLURM_ARRAY_TASK_ID - 1))
size_index=$((task_zero_based / replicates_per_size))
replicate=$((task_zero_based % replicates_per_size + 1))
config="${configs[$size_index]}"

julia --startup-file=no --history-file=no --project=. \
  scripts/run_lindblad_experiment.jl simulate "$config" \
  --replicate-start "$replicate" --replicate-stop "$replicate"
