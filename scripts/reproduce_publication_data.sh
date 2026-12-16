#!/usr/bin/env bash
set -euo pipefail
repo_directory="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_directory"
julia_command="${JULIA_COMMAND:-julia}"
mode="${1:-verify}"
case "$mode" in
  verify)
    [[ $# -le 1 ]] || { echo "usage: $0 verify" >&2; exit 2; }
    "$julia_command" --startup-file=no scripts/verify_publication_artifacts.jl
    ;;
  smoke)
    [[ $# -eq 1 ]] || { echo "usage: $0 smoke" >&2; exit 2; }
    config="config/large_k2_smoke.toml"
    for phase in init simulate verify analyze; do
      "$julia_command" --startup-file=no --history-file=no --project=. \
        scripts/run_lindblad_experiment.jl "$phase" "$config"
    done
    ;;
  full)
    [[ $# -eq 2 ]] || { echo "usage: $0 full CONFIG (explicit large-run selection required)" >&2; exit 2; }
    for phase in init simulate verify analyze; do
      "$julia_command" --startup-file=no --history-file=no --project=. \
        scripts/run_lindblad_experiment.jl "$phase" "$2"
    done
    ;;
  *) echo "usage: $0 verify|smoke|full [CONFIG]" >&2; exit 2 ;;
esac
