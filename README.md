# Video MeanFlow Pipeline

A complete video generation pipeline using MeanFlow on DiT (Diffusion Transformer) architecture.

## Features

- **Video Generation**: Generate high-quality videos using MeanFlow algorithm
- **Appearance Conditioning**: Support for conditioning frames to maintain consistent character/avatar appearance across video sequences
- **Multi-GPU Training**: Distributed training support with Accelerate
- **Mixed Precision**: FP16/BF16 training and inference for memory efficiency
- **Memory Optimization**: 8-bit optimization with bitsandbytes
- **Comprehensive Logging**: Integration with Weights & Biases
- **Flexible Dataset**: Support for various video formats and preprocessing

## Installation

### Prerequisites
- Python >= 3.8 (Python 3.12 recommended)
- CUDA capable GPU (for CUDA installation)
- PyTorch >= 1.13.0

### Quick Setup (Recommended)

#### Interactive Setup
```bash
# Clone the repository
git clone https://github.com/Thehunk1206/videogen-mean-flow.git
cd videogen-mean-flow

# Run the interactive setup script
bash setup_env.sh          # For Linux/macOS (interactive)
# OR
setup_env.bat              # For Windows (interactive)
```

#### Direct Installation
```bash
# Clone the repository
git clone https://github.com/Thehunk1206/videogen-mean-flow.git
cd videogen-mean-flow

# Install with specific device support
bash install.sh --cpu      # For CPU-only installation
bash install.sh --cu124    # For CUDA 12.4 installation
```

### Manual Setup

```bash
# Clone the repository
git clone https://github.com/Thehunk1206/videogen-mean-flow.git
cd videogen-mean-flow

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install with device-specific requirements
pip install -e .[cpu] --extra-index-url https://download.pytorch.org/whl/cpu       # CPU
pip install -e .[cu124] --extra-index-url https://download.pytorch.org/whl/cu124  # CUDA 12.4
```

### Development Setup

For development with compiled requirements:

```bash
# Activate your conda environment
conda activate vidmf_trainer

# Compile requirements for your device
bash compile_requirements.sh --cpu    # or --cu124

# Install with compiled requirements
bash install.sh --cpu                 # or --cu124

# Install development dependencies
pip install -e .[dev]
```

### Optional Dependencies

Install as needed for enhanced functionality:

```bash
pip install bitsandbytes>=0.35.0  # For 8-bit optimization
pip install wandb>=0.13.0         # For experiment tracking
pip install accelerate>=0.15.0    # For multi-GPU training
```

## Usage

### Training

#### Quick Start with Launch Script
```bash
# Basic training
bash scripts/launch_training_accelerate.sh --video_dir /path/to/videos

# Training with appearance conditioning for consistent characters
bash scripts/launch_training_accelerate.sh \
    --video_dir /path/to/videos \
    --use_appearance \
    --zero_temporal \
    --batch_size 8

# Custom configuration
bash scripts/launch_training_accelerate.sh \
    --video_dir /path/to/videos \
    --experiment_name my_experiment \
    --batch_size 4 \
    --learning_rate 2e-4 \
    --precision bf16 \
    --num_epochs 200
```

#### Direct Training Commands

**Single GPU Training**
```bash
python vidmf/training/train_video_meanflow_accelerate.py \
    --data_dir /path/to/videos \
    --batch_size 4 \
    --num_epochs 100 \
    --use_appearance_conditioning \
    --zero_reference_temporal
```

**Multi-GPU Training**
```bash
accelerate launch vidmf/training/train_video_meanflow_accelerate.py \
    --data_dir /path/to/videos \
    --batch_size 4 \
    --num_epochs 100 \
    --use_appearance_conditioning \
    --zero_reference_temporal
```

#### Key Training Arguments
- `--use_appearance_conditioning`: Enable conditioning frames for consistent character/avatar generation
- `--zero_reference_temporal`: Optimize temporal handling for reference tokens (recommended for appearance conditioning)
- `--cfg_scale`: Classifier-free guidance scale (default: 2.0)
- `--use_first_frame_conditioning`: Enable first frame conditioning in MeanFlow
- `--use_8bit_optimizer`: Use 8-bit optimizer for memory efficiency

### Launch Script Options

Use `bash scripts/launch_training_accelerate.sh --help` to see all available options:

- `--video_dir`: Path to video dataset (required)
- `--use_appearance`: Enable appearance conditioning
- `--zero_temporal`: Optimize for reference tokens
- `--batch_size`: Batch size per GPU
- `--learning_rate`: Learning rate
- `--precision`: Training precision (fp16, bf16, fp32)
- `--num_epochs`: Number of training epochs

### Inference

```bash
python vidmf/inference/infer_video_meanflow.py \
    --checkpoint path/to/checkpoint.pt \
    --conditioning_frame path/to/reference_image.jpg \
    --output_dir outputs/ \
    --num_frames 16
```

### Testing

```bash
# Run basic pipeline tests
python tests/test_video_pipeline.py

# Test multi-GPU functionality
python tests/test_multi_gpu.py
```

## Project Structure

```
video_meanflow_pipeline/
├── vidmf/                          # Main package
│   ├── models/                     # Model implementations
│   │   ├── video_dit_unified.py   # Unified DiT architecture for video
│   │   └── video_meanflow.py      # MeanFlow algorithm with CFG
│   ├── layers/                    # Core layers and utilities
│   │   └── basic_layers.py       # Attention layers and basic components
│   ├── utils/                     # Utility functions
│   │   └── utils.py              # Position embeddings and helpers
│   ├── data/                      # Data loading and processing
│   │   └── video_
│   ├── training/                  # Training scripts
│   │   ├── train_video_meanflow.py     # Single GPU training
│   │   ├── train_video_meanflow_ddp.py # Multi-GPU training
│   │   └── train_image_meanflow.py     # Image training
│   └── inference/                 # Inference scripts
│       ├── infer_video_meanflow.py     # Video inference
│       └── infer_image_meanflow.py     # Image inference
├── tests/                         # Test files
├── scripts/                       # Shell scripts for training
├── docs/                         # Documentation
├── requirements.txt              # Dependencies
└── setup.py                     # Package setup
```

## Requirements

- Python >= 3.8
- PyTorch >= 1.13.0
- CUDA capable GPU (recommended)

Core dependencies are automatically installed with the package. See `requirements.txt` for the complete list.

## Contributing

1. Install development dependencies: `pip install -e .[dev]`
2. Run tests: `pytest tests/`
3. Follow the existing code style and import patterns

## License

[Add your license information here] 