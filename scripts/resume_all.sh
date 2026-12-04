#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_common.sh"

# Never silently restart from epoch 1 in resume mode.
export NEW_RUN=0
exec bash "$SCRIPT_DIR/train_all.sh" --mode resume "$@"
