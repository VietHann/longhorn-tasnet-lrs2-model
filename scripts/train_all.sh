#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_common.sh"

MODE=""
EXECUTION="${LONGHORN_EXECUTION_MODE:-parallel}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="${2:-}"; shift 2 ;;
    --new) MODE="new"; shift ;;
    --resume) MODE="resume"; shift ;;
    --execution) EXECUTION="${2:-}"; shift 2 ;;
    --parallel) EXECUTION="parallel"; shift ;;
    --sequential) EXECUTION="sequential"; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

ensure_runtime_dirs

mode_args=()
if [[ -n "$MODE" ]]; then
  mode_args=(--mode "$MODE")
fi

if [[ "$EXECUTION" == "parallel" ]]; then
  bash "$SCRIPT_DIR/train_baseline.sh" "${mode_args[@]}"
  bash "$SCRIPT_DIR/train_ldf.sh" "${mode_args[@]}"
elif [[ "$EXECUTION" == "sequential" ]]; then
  ORCH_PID="$PID_DIR/sequential_orchestrator.pid"
  ORCH_LOG="$LOG_DIR/sequential_orchestrator.log"
  if is_matching_pid_alive "$ORCH_PID" "sequential_orchestrator"; then
    echo "Sequential orchestrator already running (PID $(cat "$ORCH_PID"))" >&2
    exit 1
  fi
  setsid nohup bash -c '
    set -euo pipefail
    SCRIPT_DIR="'"$SCRIPT_DIR"'"
    source "$SCRIPT_DIR/_common.sh"
    echo "[sequential] Starting Baseline..."
    bash "$SCRIPT_DIR/train_baseline.sh" --foreground '"${mode_args[*]:-}"' >> "$LOG_DIR/baseline.log" 2>&1
    echo "[sequential] Baseline finished; starting LDF..."
    bash "$SCRIPT_DIR/train_ldf.sh" --foreground '"${mode_args[*]:-}"' >> "$LOG_DIR/ldf.log" 2>&1
    echo "[sequential] Both Baseline and LDF completed."
  ' -- sequential_orchestrator > "$ORCH_LOG" 2>&1 < /dev/null &
  echo $! > "$ORCH_PID"
  echo "Started sequential training orchestrator PID=$(cat "$ORCH_PID") log=$ORCH_LOG"
else
  echo "Invalid execution mode: $EXECUTION (expected parallel or sequential)" >&2
  exit 2
fi
