#!/usr/bin/env bash
#SBATCH --job-name=ll-k2
#SBATCH --array=1-8
#SBATCH --cpus-per-task=6
#SBATCH --output=runs/large_k2_ring/logs/slurm-%A_%a.out
#SBATCH --error=runs/large_k2_ring/logs/slurm-%A_%a.err

set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  repo_directory="$SLURM_SUBMIT_DIR"
else
  repo_directory="$(cd "$(dirname "$0")/../.." && pwd)"
fi
cd "$repo_directory"
[[ -f Project.toml && -f config/large_k2_ring.toml ]] || {
  echo "Submit from the LearningLindbladian repository root (or set SLURM_SUBMIT_DIR accordingly)." >&2
  exit 2
}

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export JULIA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-6}"

replicate="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
julia --startup-file=no --history-file=no --project=. \
  scripts/run_lindblad_experiment.jl simulate config/large_k2_ring.toml \
  --replicate-start "$replicate" --replicate-stop "$replicate"
