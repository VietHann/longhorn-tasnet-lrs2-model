#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_common.sh"

MODE=""
FOREGROUND=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="${2:-}"; shift 2 ;;
    --new) MODE="new"; shift ;;
    --resume) MODE="resume"; shift ;;
    --foreground) FOREGROUND=1; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

ensure_runtime_dirs
PID_FILE="$PID_DIR/baseline.pid"
LOG_FILE="$LOG_DIR/baseline.log"
PATTERN="lrs2-S-a100.yaml"

if is_matching_pid_alive "$PID_FILE" "$PATTERN"; then
  echo "Baseline already running (PID $(cat "$PID_FILE")); refusing duplicate launch" >&2
  exit 1
fi
existing_pid="$(find_live_pid_by_pattern "train_wsj0mix.py.*$PATTERN")"
if [[ -n "$existing_pid" ]]; then
  echo "$existing_pid" > "$PID_FILE"
  echo "Baseline already running (PID $existing_pid); refusing duplicate launch" >&2
  exit 1
fi

if [[ -z "$MODE" ]]; then
  if [[ "${NEW_RUN:-0}" == "1" ]]; then
    MODE="new"
  elif [[ -f "$BASELINE_RUN_DIR/colab-checkpoints/latest_checkpoint.pt" ]]; then
    MODE="resume"
  else
    MODE="new"
  fi
fi

if [[ "$MODE" == "new" ]]; then
  export NEW_RUN=1
elif [[ "$MODE" == "resume" ]]; then
  export NEW_RUN=0
else
  echo "Invalid mode: $MODE (expected new or resume)" >&2
  exit 2
fi

export VENV_DIR CUDA_HOME DATA_ROOT GITHUB_REPOSITORY

if [[ "$FOREGROUND" == "1" ]]; then
  echo "$$" > "$PID_FILE"
  trap 'rm -f "$PID_FILE"' EXIT
  exec bash "$BASELINE_DIR/scripts/train_colab_lrs2.sh"
else
  setsid nohup bash "$BASELINE_DIR/scripts/train_colab_lrs2.sh" > "$LOG_FILE" 2>&1 < /dev/null &
  pid=$!
  echo "$pid" > "$PID_FILE"
  sleep 2
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "Baseline exited immediately; tail of $LOG_FILE:" >&2
    tail -n 40 "$LOG_FILE" >&2 || true
    rm -f "$PID_FILE"
    exit 1
  fi
  echo "Started Baseline ($MODE) PID=$pid log=$LOG_FILE"
fi
