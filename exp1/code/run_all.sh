#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export EXP1_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export XDG_CACHE_HOME="$EXP1_ROOT/.cache"
export MODELSCOPE_CACHE="$EXP1_ROOT/.cache/modelscope"
export HF_HOME="$EXP1_ROOT/.cache/huggingface"
export TORCH_HOME="$EXP1_ROOT/.cache/torch"
export MPLCONFIGDIR="$EXP1_ROOT/.cache/matplotlib"
mkdir -p "$MODELSCOPE_CACHE" "$HF_HOME" "$TORCH_HOME" "$MPLCONFIGDIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "[1/4] Downloading pretrained multimodal models from ModelScope..."
"$PYTHON_BIN" "$SCRIPT_DIR/download_models.py"

echo "[2/4] Extracting offline GPU features (6 models x TTA x 80 prompts)..."
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PYTHON_BIN" "$SCRIPT_DIR/extract_features.py"

echo "[3/4] Running ensemble voting, ablations, and contact sheet generation..."
"$PYTHON_BIN" "$SCRIPT_DIR/ensemble_detect.py"

echo "[4/4] Generating publication figures..."
"$PYTHON_BIN" "$SCRIPT_DIR/generate_figures.py"

echo "All pipeline steps completed successfully."
