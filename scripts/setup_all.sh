#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_common.sh"

ensure_runtime_dirs

clone_or_update_repo() {
  local url="$1"
  local branch="$2"
  local dir="$3"
  if [[ ! -d "$dir/.git" ]]; then
    git clone --single-branch -b "$branch" "$url" "$dir"
  else
    if [[ -n "$(git -C "$dir" status --porcelain)" ]]; then
      echo "WARN: $dir has uncommitted local changes; skipping fast-forward pull" >&2
    else
      git -C "$dir" fetch origin "$branch"
      git -C "$dir" checkout "$branch"
      git -C "$dir" pull --ff-only origin "$branch"
    fi
  fi
}

echo "[1/5] Checking GitHub CLI authentication..."
command -v gh >/dev/null || { echo "gh CLI is required" >&2; exit 1; }
gh auth status
gh auth setup-git

echo "[2/5] Syncing source repositories..."
clone_or_update_repo "$BASELINE_REPO_URL" "$BASELINE_BRANCH" "$BASELINE_DIR"
clone_or_update_repo "$LDF_REPO_URL" "$LDF_BRANCH" "$LDF_DIR"

echo "[3/5] Setting up shared environment and SM80 CUDA extension (Baseline)..."
export VENV_DIR CUDA_HOME LONGHORN_CUDA_DIR
export CUDA_ROOT="$CUDA_HOME"
export LONGHORN_CUDA_ARCHS="${LONGHORN_CUDA_ARCHS:-80}"
export LONGHORN_SCAN_BACKEND=cuda
bash "$BASELINE_DIR/setup_colab.sh"

echo "[4/5] Building & verifying SM80 CUDA extension for LDF (sequential, reuses shared venv/CUDA)..."
bash "$LDF_DIR/setup_colab.sh"

echo "[5/5] Verifying dataset & both CUDA scan backends..."
bash "$SCRIPT_DIR/prepare_dataset.sh"

for repo in "$BASELINE_DIR" "$LDF_DIR"; do
  (
    cd "$repo"
    PATH="$CUDA_HOME/bin:$PATH" LONGHORN_SCAN_BACKEND=cuda \
      "$VENV_DIR/bin/python" -c "import torch; import online_selective_scan_cuda; print('$repo:', online_selective_scan_cuda.__file__)"
    PATH="$CUDA_HOME/bin:$PATH" LONGHORN_SCAN_BACKEND=cuda \
      "$VENV_DIR/bin/python" -m scripts.verify_cuda_scan
  )
done

echo "setup_all PASS"
