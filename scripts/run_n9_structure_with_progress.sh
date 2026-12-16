#!/usr/bin/env bash

set -euo pipefail

repo_directory="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_directory"

config_path="config/grid_k2_structure_n9_gapped.toml"
run_directory="runs/grid_k2_structure_n9_gapped_v1"
julia_command="${JULIA_COMMAND:-julia}"

command -v "$julia_command" >/dev/null 2>&1 || {
  echo "Julia is not available. Install Julia 1.12.6, or set JULIA_COMMAND." >&2
  exit 2
}
command -v git >/dev/null 2>&1 || {
  echo "Git is required for the clean-worktree provenance check." >&2
  exit 2
}
git rev-parse --is-inside-work-tree >/dev/null 2>&1 || {
  echo "Run this launcher from a Git checkout of LearningLindbladian." >&2
  exit 2
}
[[ -f Project.toml && -f "$config_path" ]] || {
  echo "The repository or gapped n=9 configuration is incomplete." >&2
  exit 2
}

export JULIA_NUM_THREADS="${JULIA_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

worktree_status="$(git status --porcelain --untracked-files=normal)"
if [[ -n "$worktree_status" ]]; then
  echo "Refusing to run provenance-sensitive acquisition from a dirty Git worktree." >&2
  echo "Commit, stash, or remove the following non-ignored changes first:" >&2
  printf '%s\n' "$worktree_status" >&2
  echo "Ignored run artifacts are permitted and are not included in this check." >&2
  exit 2
fi

if [[ ! -f "$run_directory/manifest.toml" ]]; then
  "$julia_command" --startup-file=no --history-file=no --project=. \
    scripts/run_lindblad_experiment.jl init "$config_path"
fi

mkdir -p "$run_directory/logs"
attempt_id="$(date -u +%Y%m%dT%H%M%SZ)"
log_path="$run_directory/logs/n9-structure-simulation-$attempt_id.log"

expected_chunks="$($julia_command --startup-file=no --history-file=no --project=. -e '
  using TOML
  configuration = TOML.parsefile(ARGS[1])
  replicates = Int(configuration["run"]["replicates"])
  chunk_size = Int(configuration["run"]["chunk_size"])
  number_of_times = Int(configuration["design"]["number_of_times"])
  positive_shots = Int(configuration["design"]["shots_per_positive_time"])
  zero_shots = Int(configuration["design"]["shots_at_zero"])
  chunks_per_replicate = cld(zero_shots, chunk_size) +
      (number_of_times - 1) * cld(positive_shots, chunk_size)
  print(replicates * chunks_per_replicate)
' "$config_path")"

count_chunks() {
  if [[ -d "$run_directory/chunks" ]]; then
    find "$run_directory/chunks" -type f -name '*.h5.sha256' | wc -l | tr -d ' '
  else
    echo 0
  fi
}

format_duration() {
  local total_seconds="$1"
  printf '%02d:%02d:%02d' \
    "$((total_seconds / 3600))" \
    "$(((total_seconds % 3600) / 60))" \
    "$((total_seconds % 60))"
}

draw_progress() {
  local completed="$1"
  local elapsed="$2"
  local initial_completed="$3"
  local width=42
  if ((completed > expected_chunks)); then
    completed="$expected_chunks"
  fi
  local filled=$((completed * width / expected_chunks))
  local empty=$((width - filled))
  local percent=$((completed * 100 / expected_chunks))
  local progressed=$((completed - initial_completed))
  local eta_text="--:--:--"

  if ((elapsed > 0 && progressed > 0)); then
    local remaining=$((expected_chunks - completed))
    local eta_seconds=$((remaining * elapsed / progressed))
    eta_text="$(format_duration "$eta_seconds")"
  fi

  printf '\r['
  printf '%*s' "$filled" '' | tr ' ' '#'
  printf '%*s' "$empty" '' | tr ' ' '-'
  printf '] %3d%%  %d/%d written chunks (approx.)  elapsed %s  ETA~ %s' \
    "$percent" "$completed" "$expected_chunks" \
    "$(format_duration "$elapsed")" "$eta_text"
}

initial_chunks="$(count_chunks)"
start_seconds="$SECONDS"

echo "Starting/resuming the gapped n=9 structure-learning shadow acquisition."
echo "Threads: $JULIA_NUM_THREADS; progress log: $log_path"

"$julia_command" --startup-file=no --history-file=no --project=. \
  scripts/run_lindblad_experiment.jl simulate "$config_path" >"$log_path" 2>&1 &
simulation_pid=$!

interrupt_simulation() {
  trap - INT TERM HUP EXIT
  echo
  if kill -0 "$simulation_pid" 2>/dev/null; then
    echo "Ctrl-C received; stopping Julia and waiting for lock cleanup."
    kill -INT "$simulation_pid" 2>/dev/null || true
    wait "$simulation_pid" 2>/dev/null || true
  fi
  echo "Stopped. Check for a stale *.h5.lock before resuming after an abrupt shutdown."
  exit 130
}

terminate_simulation() {
  trap - INT TERM HUP EXIT
  echo
  if kill -0 "$simulation_pid" 2>/dev/null; then
    echo "Stopping simulation process $simulation_pid and waiting for lock cleanup."
    kill -INT "$simulation_pid" 2>/dev/null || true
    wait "$simulation_pid" 2>/dev/null || true
  fi
  echo "Stopped. Check for a stale *.h5.lock before resuming after an abrupt shutdown."
  exit 130
}

trap interrupt_simulation INT
trap terminate_simulation TERM HUP EXIT

while kill -0 "$simulation_pid" 2>/dev/null; do
  completed_chunks="$(count_chunks)"
  draw_progress "$completed_chunks" "$((SECONDS - start_seconds))" "$initial_chunks"
  sleep 10
done

simulation_status=0
wait "$simulation_pid" || simulation_status=$?
trap - INT TERM HUP EXIT

if ((simulation_status != 0)); then
  echo
  echo "Shadow generation failed. Last log lines:" >&2
  tail -n 40 "$log_path" >&2
  exit 1
fi

completed_chunks="$(count_chunks)"
draw_progress "$completed_chunks" "$((SECONDS - start_seconds))" "$initial_chunks"
echo

"$julia_command" --startup-file=no --history-file=no --project=. \
  scripts/run_lindblad_experiment.jl verify "$config_path"

echo "Gapped n=9 shadow generation and checksum verification completed successfully."
