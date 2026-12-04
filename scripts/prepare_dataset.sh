#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_common.sh"

ARCHIVE="${DATASET_ARCHIVE:-$DRIVE_ROOT/LRS2-2mix_audio.tar}"
if [[ ! -f "$ARCHIVE" && -z "${DATASET_ARCHIVE:-}" ]]; then
  ARCHIVE="$DRIVE_ROOT/Datasets/LRS2-2mix_audio.tar"
fi

if [[ ! -d "$DATA_ROOT" ]] || [[ -z "$(find "$DATA_ROOT" -type f -name '*.wav' -print -quit 2>/dev/null)" ]]; then
  if [[ ! -d "$DRIVE_ROOT" ]] || ! mountpoint -q /content/drive; then
    echo "Google Drive must be mounted at /content/drive to extract dataset" >&2
    exit 1
  fi
  if [[ ! -f "$ARCHIVE" ]]; then
    echo "Dataset archive not found at $ARCHIVE" >&2
    exit 1
  fi
  mkdir -p "$DATA_ROOT"
  tar -xf "$ARCHIVE" -C "$CONTENT_ROOT/"
fi

PYTHON="$VENV_DIR/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "Python environment missing at $VENV_DIR; run scripts/setup_all.sh first" >&2
  exit 1
fi

FINGERPRINT_OUT="$DATA_ROOT/.dataset_fingerprint.json"
if ! "$PYTHON" "$LDF_DIR/scripts/audit_lrs2_dataset.py" "$DATA_ROOT" --sample-rate 16000 --fingerprint-out "$FINGERPRINT_OUT"; then
  if [[ -f "$ARCHIVE" ]]; then
    echo "Re-extracting dataset archive after failed audit..." >&2
    tar -xf "$ARCHIVE" -C "$CONTENT_ROOT/"
    "$PYTHON" "$LDF_DIR/scripts/audit_lrs2_dataset.py" "$DATA_ROOT" --sample-rate 16000 --fingerprint-out "$FINGERPRINT_OUT"
  else
    exit 1
  fi
fi
