#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_common.sh"

PYTHON="$VENV_DIR/bin/python"
export GITHUB_REPOSITORY

echo "=== Backing up Baseline ==="
if [[ -d "$BASELINE_RUN_DIR/colab-checkpoints" ]]; then
  "$PYTHON" "$BASELINE_DIR/scripts/github_backup_worker.py" "$BASELINE_RUN_DIR/colab-checkpoints" || echo "Baseline backup failed (non-fatal)" >&2
else
  echo "Baseline checkpoint directory not present yet: $BASELINE_RUN_DIR/colab-checkpoints"
fi

echo "=== Backing up LDF ==="
if [[ -d "$LDF_RUN_DIR/colab-checkpoints" ]]; then
  "$PYTHON" "$LDF_DIR/scripts/github_backup_worker.py" "$LDF_RUN_DIR/colab-checkpoints" || echo "LDF backup failed (non-fatal)" >&2
else
  echo "LDF checkpoint directory not present yet: $LDF_RUN_DIR/colab-checkpoints"
fi
