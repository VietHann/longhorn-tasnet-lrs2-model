#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_common.sh"

PYTHON="$VENV_DIR/bin/python"
OUT_DIR="$MODEL_REPO_DIR/benchmarks"
mkdir -p "$OUT_DIR"

export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"
export LONGHORN_SCAN_BACKEND=cuda

echo "=== [1/3] Baseline solo FP32 A100 (real 2s LRS2; synthetic 6s repeated-sample stress) ==="
"$PYTHON" "$BASELINE_DIR/scripts/benchmark_colab_training.py" \
  --data-root "$DATA_ROOT" --steps 40 --warmup 6 --workers 2 --precision fp32 \
  --json-out "$OUT_DIR/baseline_solo_w2.json"

"$PYTHON" "$BASELINE_DIR/scripts/benchmark_colab_training.py" \
  --data-root "$DATA_ROOT" --steps 40 --warmup 6 --workers 4 --precision fp32 \
  --json-out "$OUT_DIR/baseline_solo_w4.json"

"$PYTHON" "$BASELINE_DIR/scripts/benchmark_colab_training.py" \
  --data-root "$DATA_ROOT" --steps 16 --warmup 4 --workers 2 --long-seconds 6.0 --precision fp32 \
  --json-out "$OUT_DIR/baseline_solo_6s.json"

echo "=== [2/3] LDF solo FP32 A100 (same real 2s LRS2; synthetic 6s repeated-sample stress) ==="
"$PYTHON" "$LDF_DIR/scripts/benchmark_colab_training.py" \
  --data-root "$DATA_ROOT" --steps 40 --warmup 6 --workers 2 --precision fp32 \
  --json-out "$OUT_DIR/ldf_solo_w2.json"

"$PYTHON" "$LDF_DIR/scripts/benchmark_colab_training.py" \
  --data-root "$DATA_ROOT" --steps 40 --warmup 6 --workers 4 --precision fp32 \
  --json-out "$OUT_DIR/ldf_solo_w4.json"

"$PYTHON" "$LDF_DIR/scripts/benchmark_colab_training.py" \
  --data-root "$DATA_ROOT" --steps 16 --warmup 4 --workers 2 --long-seconds 6.0 --precision fp32 \
  --json-out "$OUT_DIR/ldf_solo_6s.json"

echo "=== [3/3] Parallel Baseline + LDF on same A100 ==="
"$PYTHON" "$BASELINE_DIR/scripts/benchmark_colab_training.py" \
  --data-root "$DATA_ROOT" --steps 40 --warmup 6 --workers 2 --precision fp32 \
  --json-out "$OUT_DIR/parallel_baseline.json" &
PID_B=$!
"$PYTHON" "$LDF_DIR/scripts/benchmark_colab_training.py" \
  --data-root "$DATA_ROOT" --steps 40 --warmup 6 --workers 2 --precision fp32 \
  --json-out "$OUT_DIR/parallel_ldf.json" &
PID_L=$!
wait "$PID_B" "$PID_L"

echo "Benchmarks saved under $OUT_DIR"
