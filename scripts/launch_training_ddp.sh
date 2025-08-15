#!/bin/bash
# Video MeanFlow Multi-GPU Training Launch Script

# Default configuration
VIDEO_DIR=""
EXPERIMENT_NAME="video_meanflow_ddp_$(date +%Y%m%d_%H%M%S)"
BATCH_SIZE=4
LEARNING_RATE=1e-4
PRECISION="fp16"
FRAME_SIZE=64
SEQUENCE_LENGTH=16
HIDDEN_SIZE=768
DEPTH=12
NUM_HEADS=12
NUM_GPUS=1
LAUNCHER="torchrun"
MASTER_PORT=29500

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --video_dir)
            VIDEO_DIR="$2"
            shift 2
            ;;
        --experiment_name)
            EXPERIMENT_NAME="$2"
            shift 2
            ;;
        --batch_size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --learning_rate)
            LEARNING_RATE="$2"
            shift 2
            ;;
        --precision)
            PRECISION="$2"
            shift 2
            ;;
        --frame_size)
            FRAME_SIZE="$2"
            shift 2
            ;;
        --sequence_length)
            SEQUENCE_LENGTH="$2"
            shift 2
            ;;
        --num_gpus)
            NUM_GPUS="$2"
            shift 2
            ;;
        --launcher)
            LAUNCHER="$2"
            shift 2
            ;;
        --master_port)
            MASTER_PORT="$2"
            shift 2
            ;;
        --model_size)
            case $2 in
                small)
                    HIDDEN_SIZE=384
                    DEPTH=8
                    NUM_HEADS=6
                    ;;
                medium)
                    HIDDEN_SIZE=768
                    DEPTH=12
                    NUM_HEADS=12
                    ;;
                large)
                    HIDDEN_SIZE=1024
                    DEPTH=16
                    NUM_HEADS=16
                    ;;
                *)
                    echo "Invalid model size: $2. Use small, medium, or large."
                    exit 1
                    ;;
            esac
            shift 2
            ;;
        --help|-h)
            echo "Video MeanFlow Multi-GPU Training Script"
            echo ""
            echo "Usage: $0 --video_dir <path> [options]"
            echo ""
            echo "Required:"
            echo "  --video_dir <path>        Directory containing training videos"
            echo ""
            echo "Optional:"
            echo "  --experiment_name <name>  Experiment name (default: auto-generated)"
            echo "  --batch_size <int>        Batch size per GPU (default: 4)"
            echo "  --learning_rate <float>   Learning rate (default: 1e-4)"
            echo "  --precision <str>         Training precision: fp32, fp16, bf16 (default: fp16)"
            echo "  --frame_size <int>        Frame resolution (default: 64)"
            echo "  --sequence_length <int>   Number of frames per sequence (default: 16)"
            echo "  --model_size <str>        Model size: small, medium, large (default: medium)"
            echo "  --num_gpus <int>          Number of GPUs to use (default: 1)"
            echo "  --launcher <str>          Launcher: torchrun, accelerate (default: torchrun)"
            echo "  --master_port <int>       Master port for distributed training (default: 29500)"
            echo ""
            echo "Examples:"
            echo "  # Single GPU training"
            echo "  $0 --video_dir ./data/videos --num_gpus 1"
            echo ""
            echo "  # Multi-GPU training with torchrun"
            echo "  $0 --video_dir ./data/videos --num_gpus 4 --launcher torchrun"
            echo ""
            echo "  # Multi-GPU training with accelerate"
            echo "  $0 --video_dir ./data/videos --num_gpus 2 --launcher accelerate"
            echo ""
            echo "  # Large model distributed training"
            echo "  $0 --video_dir ./data/videos --model_size large --num_gpus 8 --batch_size 2"
            echo ""
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information."
            exit 1
            ;;
    esac
done

# Check required arguments
if [ -z "$VIDEO_DIR" ]; then
    echo "Error: --video_dir is required"
    echo "Use --help for usage information."
    exit 1
fi

if [ ! -d "$VIDEO_DIR" ]; then
    echo "Error: Video directory does not exist: $VIDEO_DIR"
    exit 1
fi

# Count videos in directory
video_count=$(find "$VIDEO_DIR" -type f \( -name "*.mp4" -o -name "*.avi" -o -name "*.mov" -o -name "*.mkv" -o -name "*.flv" -o -name "*.wmv" \) | wc -l)

if [ $video_count -eq 0 ]; then
    echo "Error: No video files found in $VIDEO_DIR"
    echo "Supported formats: mp4, avi, mov, mkv, flv, wmv"
    exit 1
fi

# Auto-detect number of GPUs if not specified
if [ $NUM_GPUS -eq 1 ] && command -v nvidia-smi &> /dev/null; then
    available_gpus=$(nvidia-smi --list-gpus | wc -l)
    if [ $available_gpus -gt 1 ]; then
        echo "Detected $available_gpus GPUs. Consider using --num_gpus $available_gpus for faster training."
    fi
fi

echo "=== Video MeanFlow Multi-GPU Training ==="
echo "Video directory: $VIDEO_DIR"
echo "Found $video_count video files"
echo "Experiment name: $EXPERIMENT_NAME"
echo "Multi-GPU configuration:"
echo "  - Number of GPUs: $NUM_GPUS"
echo "  - Launcher: $LAUNCHER"
echo "  - Master port: $MASTER_PORT"
echo "Model configuration:"
echo "  - Hidden size: $HIDDEN_SIZE"
echo "  - Depth: $DEPTH"
echo "  - Num heads: $NUM_HEADS"
echo "Training configuration:"
echo "  - Batch size per GPU: $BATCH_SIZE"
echo "  - Total batch size: $((BATCH_SIZE * NUM_GPUS))"
echo "  - Learning rate: $LEARNING_RATE"
echo "  - Precision: $PRECISION"
echo "  - Frame size: ${FRAME_SIZE}x${FRAME_SIZE}"
echo "  - Sequence length: $SEQUENCE_LENGTH"
echo "====================================="

# Check if CUDA is available
if command -v nvidia-smi &> /dev/null; then
    echo "GPU Status:"
    nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader,nounits
    echo ""
else
    echo "Warning: nvidia-smi not found. Make sure CUDA is properly installed."
fi

# Create a log file for this session
LOG_DIR="./video_experiments/${EXPERIMENT_NAME}/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/training_$(date +%Y%m%d_%H%M%S).log"

echo "Starting training... (logs: $LOG_FILE)"
echo ""

# Prepare common training arguments
COMMON_ARGS=(
    --video_dir "$VIDEO_DIR"
    --experiment_name "$EXPERIMENT_NAME"
    --batch_size $BATCH_SIZE
    --learning_rate $LEARNING_RATE
    --precision "$PRECISION"
    --frame_size $FRAME_SIZE
    --sequence_length $SEQUENCE_LENGTH
    --hidden_size $HIDDEN_SIZE
    --depth $DEPTH
    --num_heads $NUM_HEADS
    --use_8bit_optimizer
    --num_workers 4
    --log_interval 50
    --save_interval 10
    --sample_interval 20
    --gradient_accumulation_steps 1
)

# Run training based on launcher and number of GPUs
if [ $NUM_GPUS -eq 1 ]; then
    # Single GPU training
    echo "Running single GPU training..."
    python train_video_meanflow_ddp.py "${COMMON_ARGS[@]}" 2>&1 | tee "$LOG_FILE"
    exit_code=$?
    
elif [ "$LAUNCHER" = "torchrun" ]; then
    # Multi-GPU training with torchrun
    echo "Running multi-GPU training with torchrun ($NUM_GPUS GPUs)..."
    
    # Check if torchrun is available
    if ! command -v torchrun &> /dev/null; then
        echo "Error: torchrun not found. Please install PyTorch with distributed support."
        exit 1
    fi
    
    torchrun \
        --nproc_per_node=$NUM_GPUS \
        --master_port=$MASTER_PORT \
        train_video_meanflow_ddp.py \
        "${COMMON_ARGS[@]}" \
        2>&1 | tee "$LOG_FILE"
    exit_code=$?
    
elif [ "$LAUNCHER" = "accelerate" ]; then
    # Multi-GPU training with accelerate
    echo "Running multi-GPU training with accelerate ($NUM_GPUS GPUs)..."
    
    # Check if accelerate is available
    if ! command -v accelerate &> /dev/null; then
        echo "Error: accelerate not found. Please install accelerate: pip install accelerate"
        exit 1
    fi
    
    # Check if accelerate config exists
    ACCELERATE_CONFIG="./accelerate_config_multi_gpu.yaml"
    if [ ! -f "$ACCELERATE_CONFIG" ]; then
        echo "Creating accelerate config file..."
        cat > "$ACCELERATE_CONFIG" << EOF
compute_environment: LOCAL_MACHINE
distributed_type: MULTI_GPU
downcast_bf16: 'no'
gpu_ids: all
machine_rank: 0
main_training_function: main
mixed_precision: $PRECISION
num_machines: 1
num_processes: $NUM_GPUS
rdzv_backend: static
same_network: true
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
EOF
    fi
    
    accelerate launch \
        --config_file "$ACCELERATE_CONFIG" \
        train_video_meanflow_ddp.py \
        "${COMMON_ARGS[@]}" \
        --use_accelerate \
        2>&1 | tee "$LOG_FILE"
    exit_code=$?
    
else
    echo "Error: Unknown launcher '$LAUNCHER'. Use 'torchrun' or 'accelerate'."
    exit 1
fi

# Check if training completed successfully
if [ $exit_code -eq 0 ]; then
    echo ""
    echo "🎉 Training completed successfully!"
    echo "Results saved to: ./video_experiments/${EXPERIMENT_NAME}/"
    echo ""
    echo "To generate videos, use:"
    echo "python infer_video_meanflow.py \\"
    echo "    --checkpoint ./video_experiments/${EXPERIMENT_NAME}/checkpoints/checkpoint_best.pth \\"
    echo "    --mode generate \\"
    echo "    --first_frame <path_to_image> \\"
    echo "    --precision $PRECISION"
    echo ""
    echo "Training statistics:"
    echo "  - Total GPUs used: $NUM_GPUS"
    echo "  - Effective batch size: $((BATCH_SIZE * NUM_GPUS))"
    echo "  - Training method: $LAUNCHER"
    
    # Show GPU memory usage
    if command -v nvidia-smi &> /dev/null; then
        echo ""
        echo "Final GPU memory usage:"
        nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits
    fi
else
    echo ""
    echo "❌ Training failed with exit code $exit_code"
    echo "Check the log file: $LOG_FILE"
    
    # Show last few lines of log for quick debugging
    echo ""
    echo "Last 10 lines of log:"
    tail -10 "$LOG_FILE"
    
    exit $exit_code
fi 