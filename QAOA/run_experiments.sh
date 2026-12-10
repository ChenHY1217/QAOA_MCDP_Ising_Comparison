#!/usr/bin/env bash
# Usage: bash QAOA/run_experiments.sh {simulate|hardware|all} [--dry-run] [options]
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/.." && pwd)"

if [[ -n "${PYTHON:-}" ]]; then
    python_bin="$PYTHON"
elif [[ -x "$repo_root/.venv/bin/python" ]]; then
    python_bin="$repo_root/.venv/bin/python"
elif [[ -f "$repo_root/.venv/Scripts/python.exe" ]]; then
    python_bin="$repo_root/.venv/Scripts/python.exe"
elif command -v python3 >/dev/null 2>&1; then
    python_bin="python3"
else
    python_bin="python"
fi

exec "$python_bin" "$script_dir/experiment_sweep.py" "$@"
