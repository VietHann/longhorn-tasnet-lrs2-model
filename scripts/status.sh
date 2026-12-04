#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_common.sh"

echo "=== GPU & Runtime ==="
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader || true

check_model() {
  local label="$1"
  local pid_file="$2"
  local pattern="$3"
  local run_dir="$4"
  local log_file="$5"
  echo ""
  echo "=== $label ==="
  local pid=""
  if is_matching_pid_alive "$pid_file" "$pattern"; then
    pid="$(cat "$pid_file")"
  else
    pid="$(find_live_pid_by_pattern "train_wsj0mix.py.*$pattern")"
  fi
  if [[ -n "$pid" ]]; then
    echo "Process: RUNNING (PID $pid)"
  else
    echo "Process: NOT RUNNING"
  fi
  local manifest="$run_dir/run_manifest.json"
  if [[ -f "$manifest" ]]; then
    python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("Manifest:", json.dumps({k:d.get(k) for k in ("status","current_epoch","total_epochs","global_step","best_epoch","best_valid_si_snr","alpha","peak_vram_gib","heartbeat_at")}))' "$manifest"
  else
    echo "Manifest: none yet ($manifest)"
  fi
  if [[ -f "$log_file" ]]; then
    echo "Recent log ($log_file):"
    tail -n 6 "$log_file"
  fi
}

check_model "Baseline S" "$PID_DIR/baseline.pid" "lrs2-S-a100.yaml" "$BASELINE_RUN_DIR" "$LOG_DIR/baseline.log"
check_model "LDF S" "$PID_DIR/ldf.pid" "lrs2-S-a100-ldf.yaml" "$LDF_RUN_DIR" "$LOG_DIR/ldf.log"
