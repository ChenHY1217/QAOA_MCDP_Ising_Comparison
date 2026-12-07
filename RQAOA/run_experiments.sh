#!/usr/bin/env bash
# Run from any directory. Activate the desired Python environment first.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON:-python3}" -u "$SCRIPT_DIR/experiment_sweep.py" "$@"
