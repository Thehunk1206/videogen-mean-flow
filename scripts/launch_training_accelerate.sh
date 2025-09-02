#!/bin/bash

# Video MeanFlow Small Model Training with Accelerate
# Usage: bash scripts/train_small_accelerate.sh

set -e

echo "=== Video MeanFlow Small Model Training (Accelerate) ==="

# Setup
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

CONFIG_FILE="configs/small_model.yaml"

# Check accelerate config
if [[ ! -f ~/.cache/huggingface/accelerate/default_config.yaml ]]; then
    echo "⚠️  Accelerate config not found. Creating default config..."
    accelerate config default
fi

echo "✓ Using accelerate config:"
accelerate env

# Set environment for small model
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false

echo "=== Starting Accelerate Training ==="

# Use accelerate launch
accelerate launch vidmf/training/train_video_meanflow.py --config "$CONFIG_FILE"

echo "✅ Accelerate training completed!"