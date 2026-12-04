#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_common.sh"

stop_target() {
  local label="$1"
  local pid_file="$2"
  local pattern="$3"
  local pid=""
  if is_matching_pid_alive "$pid_file" "$pattern"; then
    pid="$(cat "$pid_file")"
  else
    pid="$(find_live_pid_by_pattern "train_wsj0mix.py.*$pattern")"
  fi
  if [[ -z "$pid" ]]; then
    echo "$label: not running"
    rm -f "$pid_file"
    return 0
  fi
  echo "Sending SIGTERM to $label (PID $pid) for safe checkpoint stop..."
  kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 1 90); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "$label (PID $pid) stopped safely."
      rm -f "$pid_file"
      return 0
    fi
    sleep 2
  done
  echo "WARN: $label (PID $pid) did not exit within 180s after SIGTERM; leaving PID untouched for manual inspection" >&2
  return 1
}

if is_matching_pid_alive "$PID_DIR/sequential_orchestrator.pid" "sequential_orchestrator"; then
  orch_pid="$(cat "$PID_DIR/sequential_orchestrator.pid")"
  echo "Stopping sequential orchestrator (PID $orch_pid)..."
  kill -TERM "$orch_pid" 2>/dev/null || true
  rm -f "$PID_DIR/sequential_orchestrator.pid"
fi

stop_target "Baseline S" "$PID_DIR/baseline.pid" "lrs2-S-a100.yaml"
stop_target "LDF S" "$PID_DIR/ldf.pid" "lrs2-S-a100-ldf.yaml"
