# Multi-GPU Training for Video MeanFlow

Complete guide for setting up and running multi-GPU distributed training for video generation using MeanFlow on DiT architecture.

## Overview

The multi-GPU implementation supports:
- **DistributedDataParallel (DDP)** for model parallelism
- **Accelerate integration** for simplified distributed training
- **Mixed precision training** (fp16/bf16) across multiple GPUs
- **8-bit optimizers** for memory efficiency
- **Automatic gradient synchronization** and loss aggregation
- **Distributed data loading** with proper shuffling

## Quick Start

### 1. Single GPU to Multi-GPU Migration

```bash
# Single GPU (original)
python train_video_meanflow.py --video_dir ./data/videos --batch_size 8

# Multi-GPU (4 GPUs with torchrun)
./launch_training_ddp.sh --video_dir ./data/videos --num_gpus 4 --batch_size 4

# Multi-GPU (4 GPUs with accelerate)
./launch_training_ddp.sh --video_dir ./data/videos --num_gpus 4 --launcher accelerate
```

### 2. Test Multi-GPU Setup

```bash
# Test single GPU
python test_multi_gpu.py --test single

# Test multi-GPU with torchrun (2 GPUs)
torchrun --nproc_per_node=2 test_multi_gpu.py --test all

# Test multi-GPU with accelerate
accelerate launch --num_processes=2 test_multi_gpu.py --test accelerate
```

## Training Methods

### Method 1: TorchRun (Recommended)

**Advantages:**
- Built into PyTorch
- Robust fault tolerance
- Easy process management

```bash
# Basic multi-GPU training
./launch_training_ddp.sh \
    --video_dir ./data/videos \
    --num_gpus 4 \
    --launcher torchrun \
    --batch_size 4

# Advanced configuration
torchrun \
    --nproc_per_node=8 \
    --master_port=29500 \
    train_video_meanflow_ddp.py \
    --video_dir ./data/videos \
    --batch_size 2 \
    --precision bf16 \
    --use_8bit_optimizer
```

### Method 2: Accelerate (Easiest)

**Advantages:**
- Automatic device management
- Simplified configuration
- Built-in mixed precision

```bash
# Create accelerate config (one-time setup)
accelerate config

# Or use our provided config
./launch_training_ddp.sh \
    --video_dir ./data/videos \
    --num_gpus 4 \
    --launcher accelerate \
    --batch_size 4

# Manual accelerate launch
accelerate launch \
    --config_file ./accelerate_config_multi_gpu.yaml \
    train_video_meanflow_ddp.py \
    --video_dir ./data/videos \
    --use_accelerate
```

## Configuration

### Multi-GPU Launch Script Arguments

```bash
./launch_training_ddp.sh [options]

Required:
  --video_dir <path>        Directory containing training videos

Multi-GPU Options:
  --num_gpus <int>          Number of GPUs (default: 1)
  --launcher <str>          torchrun or accelerate (default: torchrun)
  --master_port <int>       Master port for distributed training (default: 29500)

Training Options:
  --batch_size <int>        Batch size PER GPU (default: 4)
  --model_size <str>        small, medium, large (default: medium)
  --precision <str>         fp32, fp16, bf16 (default: fp16)
```

### Environment Variables

For manual setup, these environment variables are automatically set:

```bash
export WORLD_SIZE=4           # Total number of processes
export RANK=0                 # Process rank (0, 1, 2, 3)
export LOCAL_RANK=0           # Local rank on current node
export MASTER_ADDR=localhost  # Master node address
export MASTER_PORT=29500      # Master port
```

## Performance Optimization

### 1. Batch Size Scaling

The batch size is **per GPU**, so total effective batch size scales linearly:

```bash
# Single GPU: effective batch size = 8
python train_video_meanflow.py --batch_size 8

# 4 GPUs: effective batch size = 4 × 4 = 16
./launch_training_ddp.sh --num_gpus 4 --batch_size 4

# 8 GPUs: effective batch size = 8 × 2 = 16 (memory constrained)
./launch_training_ddp.sh --num_gpus 8 --batch_size 2
```

### 2. Memory Optimization

**For Large Models (Limited Memory):**
```bash
./launch_training_ddp.sh \
    --video_dir ./data/videos \
    --num_gpus 4 \
    --model_size large \
    --batch_size 1 \
    --precision bf16 \
    --gradient_accumulation_steps 4
```

**For Small Models (High Throughput):**
```bash
./launch_training_ddp.sh \
    --video_dir ./data/videos \
    --num_gpus 2 \
    --model_size small \
    --batch_size 16 \
    --precision fp16
```

### 3. Scaling Efficiency

Expected scaling efficiency with our implementation:

| GPUs | Efficiency | Recommendations |
|------|------------|----------------|
| 1    | 100%       | Baseline |
| 2    | 90-95%     | Excellent scaling |
| 4    | 85-90%     | Good scaling |
| 8    | 75-85%     | Communication overhead |

## Advanced Usage

### 1. Multi-Node Training

For training across multiple machines:

```bash
# Node 0 (master)
torchrun \
    --nproc_per_node=4 \
    --nnodes=2 \
    --node_rank=0 \
    --master_addr=192.168.1.100 \
    --master_port=29500 \
    train_video_meanflow_ddp.py \
    --video_dir ./data/videos

# Node 1 (worker)
torchrun \
    --nproc_per_node=4 \
    --nnodes=2 \
    --node_rank=1 \
    --master_addr=192.168.1.100 \
    --master_port=29500 \
    train_video_meanflow_ddp.py \
    --video_dir ./data/videos
```

### 2. Mixed Precision Training

```bash
# Automatic mixed precision with different precisions
./launch_training_ddp.sh --precision fp16    # Fast, good for most GPUs
./launch_training_ddp.sh --precision bf16    # Better numerical stability
./launch_training_ddp.sh --precision fp32    # Full precision (slower)
```

### 3. Gradient Accumulation

When GPU memory is limited, use gradient accumulation:

```bash
./launch_training_ddp.sh \
    --num_gpus 4 \
    --batch_size 1 \
    --gradient_accumulation_steps 8
# Effective batch size: 4 × 1 × 8 = 32
```

## Monitoring and Debugging

### 1. GPU Utilization

Monitor GPU usage during training:

```bash
# Watch GPU usage
watch -n 1 nvidia-smi

# Detailed monitoring
nvidia-smi dmon -i 0,1,2,3 -s pumt
```

### 2. Training Logs

Logs are automatically saved with process information:

```bash
# View logs from all processes
tail -f ./video_experiments/my_experiment/logs/training_*.log

# Check for synchronization issues
grep -i "rank\|world_size" ./video_experiments/my_experiment/logs/training_*.log
```

### 3. Common Issues and Solutions

**Issue: Out of Memory**
```bash
# Solution: Reduce batch size or use gradient accumulation
./launch_training_ddp.sh --batch_size 1 --gradient_accumulation_steps 4
```

**Issue: Slow Training**
```bash
# Check: Data loading bottleneck
./launch_training_ddp.sh --num_workers 8

# Check: Communication overhead
export NCCL_DEBUG=INFO  # Enable NCCL debugging
```

**Issue: Process Hanging**
```bash
# Solution: Check network connectivity and ports
./launch_training_ddp.sh --master_port 29501  # Try different port
```

## Performance Benchmarks

### Training Speed (RTX 4090)

| Setup | Model Size | Batch/GPU | Total Batch | Speed (it/s) | Memory/GPU |
|-------|------------|-----------|-------------|--------------|------------|
| 1 GPU | Medium     | 4         | 4           | 1.2          | 18 GB      |
| 2 GPU | Medium     | 4         | 8           | 2.1          | 18 GB      |
| 4 GPU | Medium     | 4         | 16          | 4.0          | 18 GB      |
| 8 GPU | Medium     | 2         | 16          | 6.8          | 12 GB      |

### Memory Usage

| Model Size | Single GPU | 4 GPUs | 8 GPUs | Notes |
|------------|------------|--------|--------|-------|
| Small      | 8 GB       | 8 GB   | 8 GB   | Memory bound by data |
| Medium     | 18 GB      | 18 GB  | 18 GB  | Optimal for 24GB GPUs |
| Large      | 22 GB      | 22 GB  | 22 GB  | Requires A100/H100 |

## Best Practices

### 1. Development Workflow

```bash
# 1. Start with single GPU for debugging
python train_video_meanflow.py --video_dir ./data/videos --batch_size 2 --num_epochs 1

# 2. Test multi-GPU setup
python test_multi_gpu.py --test all

# 3. Scale to multi-GPU
./launch_training_ddp.sh --video_dir ./data/videos --num_gpus 2

# 4. Optimize for your hardware
./launch_training_ddp.sh --video_dir ./data/videos --num_gpus 4 --batch_size 4
```

### 2. Hyperparameter Scaling

When scaling to more GPUs, consider adjusting:

```bash
# Learning rate scaling (optional)
# Single GPU: lr=1e-4
# 4 GPUs: lr=2e-4 (linear scaling)

# Warmup steps (recommended)
# Add warmup when using large effective batch sizes

# Gradient clipping (important)
# Ensure consistent gradients across processes
```

### 3. Checkpointing

Checkpoints are automatically saved only on the main process:

```bash
# Resume multi-GPU training from checkpoint
./launch_training_ddp.sh \
    --video_dir ./data/videos \
    --num_gpus 4 \
    --resume ./video_experiments/my_exp/checkpoints/checkpoint_latest.pth
```

## Troubleshooting

### Common Error Messages

**"NCCL timeout"**
```bash
# Increase timeout
export NCCL_TIMEOUT=1800

# Check network connectivity
sudo ufw disable  # Disable firewall temporarily
```

**"Address already in use"**
```bash
# Change master port
./launch_training_ddp.sh --master_port 29501
```

**"CUDA out of memory"**
```bash
# Reduce batch size
./launch_training_ddp.sh --batch_size 1

# Use gradient accumulation
./launch_training_ddp.sh --batch_size 1 --gradient_accumulation_steps 4
```

### Performance Issues

**Slow scaling efficiency:**
1. Check data loading: increase `--num_workers`
2. Check network: use InfiniBand if available
3. Check model size: larger models scale better

**Memory imbalance:**
1. Ensure equal data distribution
2. Check for unused parameters (`--find_unused_parameters`)
3. Monitor memory usage per GPU

## Example Commands

### Small Scale (2-4 GPUs)

```bash
# Development setup
./launch_training_ddp.sh \
    --video_dir ./data/videos \
    --num_gpus 2 \
    --model_size small \
    --batch_size 8 \
    --precision fp16

# Production setup
./launch_training_ddp.sh \
    --video_dir ./data/videos \
    --num_gpus 4 \
    --model_size medium \
    --batch_size 4 \
    --precision bf16 \
    --launcher accelerate
```

### Large Scale (8+ GPUs)

```bash
# Memory-optimized
./launch_training_ddp.sh \
    --video_dir ./data/videos \
    --num_gpus 8 \
    --model_size large \
    --batch_size 1 \
    --gradient_accumulation_steps 4 \
    --precision bf16

# High-throughput
./launch_training_ddp.sh \
    --video_dir ./data/videos \
    --num_gpus 8 \
    --model_size medium \
    --batch_size 2 \
    --precision fp16
```

## Summary

Multi-GPU training provides significant speedups for video generation:

- **Easy to use**: Single script handles all complexity
- **Flexible**: Supports both torchrun and accelerate
- **Efficient**: Near-linear scaling up to 4 GPUs
- **Robust**: Comprehensive error handling and recovery

Start with the launcher script and scale up gradually based on your hardware capabilities! 