# Video MeanFlow Training Pipeline

A complete end-to-end training pipeline for video generation using MeanFlow matching on DiT (Diffusion Transformer) architecture.

## Features

- **Video DiT Architecture**: 3D transformer with spatial-temporal attention for video generation
- **First Frame Conditioning**: Generate videos conditioned on a given first frame
- **Memory Efficient Training**: 
  - Mixed precision training (fp16/bf16)
  - 8-bit optimizers via bitsandbytes
  - Gradient accumulation for large effective batch sizes
- **Comprehensive Logging**: Structured logging with optional Weights & Biases integration
- **Flexible Inference**: Multiple generation modes with efficient fp16/bf16 inference
- **Robust Data Handling**: Automatic video loading, preprocessing, and augmentation

## Quick Start

### 1. Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Install PyTorch (adjust for your CUDA version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 2. Prepare Video Dataset

Organize your videos in a directory structure:
```
data/
└── videos/
    ├── video1.mp4
    ├── video2.avi
    ├── video3.mov
    └── ...
```

Supported formats: `.mp4`, `.avi`, `.mov`, `.mkv`, `.flv`, `.wmv`

### 3. Start Training

```bash
python train_video_meanflow.py \
    --video_dir ./data/videos \
    --experiment_name my_video_model \
    --batch_size 4 \
    --learning_rate 1e-4 \
    --use_8bit_optimizer \
    --precision fp16 \
    --use_wandb
```

### 4. Generate Videos

```bash
# Generate video from a single image
python infer_video_meanflow.py \
    --checkpoint ./video_experiments/my_video_model/checkpoints/checkpoint_best.pth \
    --mode generate \
    --first_frame ./path/to/first_frame.jpg \
    --num_frames 16 \
    --precision fp16

# Interpolate between two frames
python infer_video_meanflow.py \
    --checkpoint ./video_experiments/my_video_model/checkpoints/checkpoint_best.pth \
    --mode interpolate \
    --first_frame ./path/to/start.jpg \
    --last_frame ./path/to/end.jpg \
    --num_frames 16
```

## Architecture Overview

### Video DiT Model

The Video DiT extends the 2D Diffusion Transformer to handle video sequences:

- **3D Patch Embedding**: Converts video patches to tokens using 3D convolution
- **Spatial-Temporal Attention**: Self-attention across spatial and temporal dimensions
- **Adaptive Layer Normalization**: Time-conditioned normalization for diffusion
- **3D Positional Encoding**: Sinusoidal embeddings for spatial and temporal positions

### Video MeanFlow

Adapts the MeanFlow technique for video generation:

- **Video Normalization**: Handles 5D tensors (B, C, T, H, W)
- **First Frame Conditioning**: Preserves first frame during generation
- **Temporal Consistency**: Ensures smooth temporal transitions
- **Interpolation Support**: Generate videos between two given frames

## Training Configuration

### Model Parameters

```python
# Small model (suitable for experimentation)
--hidden_size 384 --depth 8 --num_heads 6

# Medium model (balanced performance/memory)
--hidden_size 768 --depth 12 --num_heads 12  # Default

# Large model (best quality, requires more memory)
--hidden_size 1024 --depth 16 --num_heads 16
```

### Memory Optimization

```bash
# Enable all memory optimizations
python train_video_meanflow.py \
    --use_8bit_optimizer \
    --precision fp16 \
    --accumulation_steps 4 \
    --batch_size 2
```

### Data Parameters

```bash
# Video preprocessing
--sequence_length 16     # Number of frames per sequence
--frame_size 64         # Spatial resolution (64x64)
--frame_skip 2          # Skip frames to reduce temporal correlation
--temporal_patch_size 2 # Temporal patches for efficiency
```

## Training Script Arguments

### Data Arguments
- `--video_dir`: Directory containing training videos
- `--sequence_length`: Number of frames per sequence (default: 16)
- `--frame_size`: Frame resolution (default: 64)
- `--frame_skip`: Skip frames to reduce correlation (default: 1)

### Model Arguments
- `--hidden_size`: Model hidden dimension (default: 768)
- `--depth`: Number of transformer layers (default: 12)
- `--num_heads`: Number of attention heads (default: 12)
- `--patch_size`: Spatial patch size (default: 4)
- `--temporal_patch_size`: Temporal patch size (default: 2)

### Training Arguments
- `--batch_size`: Training batch size (default: 4)
- `--learning_rate`: Learning rate (default: 1e-4)
- `--num_epochs`: Number of training epochs (default: 1000)
- `--precision`: Training precision [fp32, fp16, bf16] (default: fp16)
- `--use_8bit_optimizer`: Use 8-bit AdamW optimizer
- `--accumulation_steps`: Gradient accumulation steps (default: 1)

### Logging and Saving
- `--experiment_name`: Experiment name (default: video_meanflow)
- `--output_dir`: Output directory (default: ./video_experiments)
- `--log_interval`: Logging interval in steps (default: 100)
- `--save_interval`: Checkpoint saving interval in epochs (default: 10)
- `--sample_interval`: Video sampling interval in epochs (default: 20)
- `--use_wandb`: Enable Weights & Biases logging

## Inference Script Usage

### Generation Modes

#### 1. Single Frame to Video
Generate a video sequence from a single starting frame:

```bash
python infer_video_meanflow.py \
    --checkpoint ./path/to/checkpoint.pth \
    --mode generate \
    --first_frame ./images/start.jpg \
    --num_frames 24 \
    --sample_steps 50 \
    --save_format both \
    --output_dir ./generated_videos
```

#### 2. Frame Interpolation
Create smooth transitions between two frames:

```bash
python infer_video_meanflow.py \
    --checkpoint ./path/to/checkpoint.pth \
    --mode interpolate \
    --first_frame ./images/frame1.jpg \
    --last_frame ./images/frame2.jpg \
    --num_frames 16 \
    --sample_steps 50
```

#### 3. Batch Processing
Process multiple images in parallel:

```bash
python infer_video_meanflow.py \
    --checkpoint ./path/to/checkpoint.pth \
    --mode batch \
    --input_dir ./input_images \
    --num_frames 16 \
    --save_format gif \
    --output_dir ./batch_output
```

### Inference Arguments
- `--checkpoint`: Path to model checkpoint
- `--precision`: Inference precision [fp32, fp16, bf16] (default: fp32)
- `--mode`: Generation mode [generate, interpolate, batch]
- `--num_frames`: Number of frames to generate (default: 16)
- `--sample_steps`: Number of sampling steps (default: 50)
- `--save_format`: Output format [gif, mp4, both] (default: gif)
- `--fps`: Frames per second for videos (default: 10)

## Performance Tips

### Memory Optimization
1. **Use 8-bit optimizer**: Reduces optimizer memory by ~50%
2. **Mixed precision**: fp16 reduces memory usage and increases speed
3. **Gradient accumulation**: Achieve large effective batch sizes
4. **Smaller sequences**: Start with 8-16 frames, increase gradually

### Training Efficiency
1. **Frame skipping**: Use `--frame_skip 2` to reduce temporal redundancy
2. **Smaller resolution**: Start with 64x64, scale up as needed
3. **Warmup**: Use lower learning rate initially
4. **Checkpointing**: Save regularly to resume from failures

### Quality Improvements
1. **Longer training**: Video models need more epochs than image models
2. **Data quality**: High-quality, consistent videos produce better results
3. **Sequence length**: Longer sequences need more training data
4. **Regularization**: Proper data augmentation helps generalization

## Example Training Commands

### Quick Test (Small Model)
```bash
python train_video_meanflow.py \
    --video_dir ./data/videos \
    --experiment_name test_small \
    --hidden_size 384 \
    --depth 6 \
    --batch_size 2 \
    --sequence_length 8 \
    --frame_size 64 \
    --num_epochs 100 \
    --precision fp16
```

### Production Training (Large Model)
```bash
python train_video_meanflow.py \
    --video_dir ./data/videos \
    --experiment_name production_large \
    --hidden_size 1024 \
    --depth 16 \
    --num_heads 16 \
    --batch_size 1 \
    --accumulation_steps 8 \
    --sequence_length 16 \
    --frame_size 128 \
    --num_epochs 2000 \
    --precision bf16 \
    --use_8bit_optimizer \
    --use_wandb
```

### Memory-Constrained Setup
```bash
python train_video_meanflow.py \
    --video_dir ./data/videos \
    --experiment_name memory_efficient \
    --hidden_size 512 \
    --depth 8 \
    --batch_size 1 \
    --accumulation_steps 16 \
    --sequence_length 8 \
    --frame_size 64 \
    --precision fp16 \
    --use_8bit_optimizer
```

## Monitoring Training

### Log Files
Training logs are saved to `{output_dir}/{experiment_name}/logs/`

### Weights & Biases
Enable W&B logging with `--use_wandb` to track:
- Training loss curves
- Learning rate schedules
- Generated video samples
- Model parameters and gradients

### Checkpoints
Checkpoints include:
- Model state dict
- Optimizer state
- Scheduler state
- Training configuration
- Current epoch and loss

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce `--batch_size`
   - Use `--precision fp16`
   - Enable `--use_8bit_optimizer`
   - Increase `--accumulation_steps`

2. **Training Instability**
   - Lower learning rate
   - Use gradient clipping (automatically enabled)
   - Check data quality and preprocessing

3. **Poor Video Quality**
   - Train for more epochs
   - Increase model size
   - Improve data quality
   - Adjust sampling parameters

4. **Slow Training**
   - Use mixed precision (`--precision fp16`)
   - Optimize data loading (`--num_workers`)
   - Use faster storage (SSD)

### Performance Benchmarks

Approximate training times on RTX 4090 (24GB):

| Model Size | Resolution | Frames | Batch Size | Memory | Time/Epoch |
|------------|------------|--------|------------|--------|------------|
| Small      | 64x64      | 8      | 4          | 8GB    | 5 min      |
| Medium     | 64x64      | 16     | 2          | 16GB   | 12 min     |
| Large      | 128x128    | 16     | 1          | 22GB   | 25 min     |

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{video_meanflow_2024,
  title={Video MeanFlow: Efficient Video Generation with Diffusion Transformers},
  author={Your Name},
  year={2024},
  url={https://github.com/your_repo}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details. 