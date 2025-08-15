#!/bin/bash
# Video MeanFlow Training Launch Script

# Default configuration
VIDEO_DIR=""
EXPERIMENT_NAME="video_meanflow_$(date +%Y%m%d_%H%M%S)"
BATCH_SIZE=4
LEARNING_RATE=1e-4
PRECISION="fp16"
FRAME_SIZE=64
SEQUENCE_LENGTH=16
HIDDEN_SIZE=768
DEPTH=12
NUM_HEADS=12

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
            echo "Video MeanFlow Training Script"
            echo ""
            echo "Usage: $0 --video_dir <path> [options]"
            echo ""
            echo "Required:"
            echo "  --video_dir <path>        Directory containing training videos"
            echo ""
            echo "Optional:"
            echo "  --experiment_name <name>  Experiment name (default: auto-generated)"
            echo "  --batch_size <int>        Batch size (default: 4)"
            echo "  --learning_rate <float>   Learning rate (default: 1e-4)"
            echo "  --precision <str>         Training precision: fp32, fp16, bf16 (default: fp16)"
            echo "  --frame_size <int>        Frame resolution (default: 64)"
            echo "  --sequence_length <int>   Number of frames per sequence (default: 16)"
            echo "  --model_size <str>        Model size: small, medium, large (default: medium)"
            echo ""
            echo "Examples:"
            echo "  # Basic training"
            echo "  $0 --video_dir ./data/videos"
            echo ""
            echo "  # Small model for testing"
            echo "  $0 --video_dir ./data/videos --model_size small --batch_size 8"
            echo ""
            echo "  # Large model with memory optimization"
            echo "  $0 --video_dir ./data/videos --model_size large --batch_size 1"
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

echo "=== Video MeanFlow Training ==="
echo "Video directory: $VIDEO_DIR"
echo "Found $video_count video files"
echo "Experiment name: $EXPERIMENT_NAME"
echo "Model configuration:"
echo "  - Hidden size: $HIDDEN_SIZE"
echo "  - Depth: $DEPTH"
echo "  - Num heads: $NUM_HEADS"
echo "Training configuration:"
echo "  - Batch size: $BATCH_SIZE"
echo "  - Learning rate: $LEARNING_RATE"
echo "  - Precision: $PRECISION"
echo "  - Frame size: ${FRAME_SIZE}x${FRAME_SIZE}"
echo "  - Sequence length: $SEQUENCE_LENGTH"
echo "================================"

# Check if CUDA is available
if command -v nvidia-smi &> /dev/null; then
    echo "GPU Status:"
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits
    echo ""
fi

# Create a log file for this session
LOG_DIR="./video_experiments/${EXPERIMENT_NAME}/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/training_$(date +%Y%m%d_%H%M%S).log"

echo "Starting training... (logs: $LOG_FILE)"
echo ""

# Run the training script
python train_video_meanflow.py \
    --video_dir "$VIDEO_DIR" \
    --experiment_name "$EXPERIMENT_NAME" \
    --batch_size $BATCH_SIZE \
    --learning_rate $LEARNING_RATE \
    --precision "$PRECISION" \
    --frame_size $FRAME_SIZE \
    --sequence_length $SEQUENCE_LENGTH \
    --hidden_size $HIDDEN_SIZE \
    --depth $DEPTH \
    --num_heads $NUM_HEADS \
    --use_8bit_optimizer \
    --num_workers 4 \
    --log_interval 50 \
    --save_interval 10 \
    --sample_interval 20 \
    2>&1 | tee "$LOG_FILE"

# Check if training completed successfully
if [ $? -eq 0 ]; then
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
else
    echo ""
    echo "❌ Training failed. Check the log file: $LOG_FILE"
    exit 1
fi 