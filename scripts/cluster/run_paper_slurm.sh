#!/usr/bin/env bash
# Initialize config/paper_campaigns.toml once and create reproduced/slurm before submission.
#SBATCH --job-name=ll-paper
#SBATCH --array=1-20
#SBATCH --cpus-per-task=6
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=reproduced/slurm/paper-%A_%a.out
#SBATCH --error=reproduced/slurm/paper-%A_%a.err

set -euo pipefail
repo_directory="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$repo_directory"
[[ -f Project.toml && -f config/paper_campaigns.toml ]] || {
  echo "Submit from the LearningLindbladian repository root." >&2
  exit 2
}
task="${SLURM_ARRAY_TASK_ID:?This wrapper requires a Slurm array task.}"
[[ "$task" =~ ^[0-9]+$ ]] && (( task >= 1 && task <= 20 )) || {
  echo "Expected an array index from 1 to 20." >&2
  exit 2
}
if (( task <= 6 )); then
  campaign=sparse_n9
  replicate="$task"
elif (( task <= 12 )); then
  campaign=cloud_n9
  replicate=$((task - 6))
else
  campaign=grid_n16
  replicate=$((task - 12))
fi
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export JULIA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-6}"
"${JULIA_COMMAND:-julia}" --startup-file=no --history-file=no --project=. \
  scripts/run_paper_experiments.jl simulate "--campaign=$campaign" \
  "--replicate-start=$replicate" "--replicate-stop=$replicate"
