#!/usr/bin/env bash
# Shared paths and process helpers for Longhorn-TasNet A100 LRS2 management scripts.

CONTENT_ROOT="${CONTENT_ROOT:-/content}"
BASELINE_REPO_URL="https://github.com/VietHann/longhorn-tasnet-libri.git"
BASELINE_BRANCH="colab-a100-lrs2-s"
BASELINE_DIR="${BASELINE_DIR:-$CONTENT_ROOT/longhorn-tasnet-libri}"

LDF_REPO_URL="https://github.com/VietHann/longhorn-tasnet-libri2.git"
LDF_BRANCH="colab-a100-lrs2-s-ldf"
LDF_DIR="${LDF_DIR:-$CONTENT_ROOT/longhorn-tasnet-libri2}"

MODEL_REPO_URL="https://github.com/VietHann/longhorn-tasnet-lrs2-model.git"
MODEL_REPO_DIR="${MODEL_REPO_DIR:-$CONTENT_ROOT/longhorn-tasnet-lrs2-model}"
GITHUB_REPOSITORY="${GITHUB_REPOSITORY:-VietHann/longhorn-tasnet-lrs2-model}"

VENV_DIR="${VENV_DIR:-$CONTENT_ROOT/.venv-longhorn}"
CUDA_HOME="${CUDA_HOME:-$CONTENT_ROOT/cuda-12.4}"
LONGHORN_CUDA_DIR="${LONGHORN_CUDA_DIR:-$CONTENT_ROOT/longhorn_cuda}"
DATA_ROOT="${DATA_ROOT:-$CONTENT_ROOT/LRS2-2mix_audio}"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive}"

BASELINE_RUN_ID="baseline-a100-fp32-seed1306-v1"
LDF_RUN_ID="ldf-a100-fp32-seed1306-v1"

BASELINE_RUN_DIR="$DRIVE_ROOT/Longhorn-LRS2/baseline/runs/$BASELINE_RUN_ID"
LDF_RUN_DIR="$DRIVE_ROOT/Longhorn-LRS2/ldf/runs/$LDF_RUN_ID"

RUNTIME_STATE_DIR="${RUNTIME_STATE_DIR:-$CONTENT_ROOT/.longhorn-runtime}"
PID_DIR="$RUNTIME_STATE_DIR/pids"
LOG_DIR="$RUNTIME_STATE_DIR/logs"

ensure_runtime_dirs() {
  mkdir -p "$PID_DIR" "$LOG_DIR"
}

is_matching_pid_alive() {
  local pid_file="$1"
  local pattern="$2"
  [[ -f "$pid_file" ]] || return 1
  local pid
  pid="$(cat "$pid_file" 2>/dev/null || true)"
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  if [[ -r "/proc/$pid/cmdline" ]]; then
    tr '\0' ' ' < "/proc/$pid/cmdline" | grep -qF "$pattern"
    return $?
  fi
  return 0
}

find_live_pid_by_pattern() {
  local pattern="$1"
  pgrep -f "$pattern" 2>/dev/null | head -n 1 || true
}
