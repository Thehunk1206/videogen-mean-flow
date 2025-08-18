#!/bin/bash
# Video MeanFlow Training Launch Script with Accelerate

# Default configuration
VIDEO_DIR=""
EXPERIMENT_NAME="video_meanflow_accelerate_$(date +%Y%m%d_%H%M%S)"
BATCH_SIZE=4
LEARNING_RATE=1e-4
PRECISION="fp16"
FRAME_SIZE=64
SEQUENCE_LENGTH=16
HIDDEN_SIZE=768
DEPTH=12
NUM_HEADS=12
NUM_EPOCHS=100
USE_APPEARANCE=false
ZERO_TEMPORAL=false
CFG_SCALE=2.0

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
        --hidden_size)
            HIDDEN_SIZE="$2"
            shift 2
            ;;
        --depth)
            DEPTH="$2"
            shift 2
            ;;
        --num_heads)
            NUM_HEADS="$2"
            shift 2
            ;;
        --num_epochs)
            NUM_EPOCHS="$2"
            shift 2
            ;;
        --use_appearance)
            USE_APPEARANCE=true
            shift
            ;;
        --zero_temporal)
            ZERO_TEMPORAL=true
            shift
            ;;
        --cfg_scale)
            CFG_SCALE="$2"
            shift 2
            ;;
        --help)
            echo "Video MeanFlow Training with Accelerate"
            echo ""
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Required Arguments:"
            echo "  --video_dir PATH          Path to video dataset directory"
            echo ""
            echo "Optional Arguments:"
            echo "  --experiment_name NAME    Experiment name (default: auto-generated)"
            echo "  --batch_size INT          Batch size per GPU (default: 4)"
            echo "  --learning_rate FLOAT     Learning rate (default: 1e-4)"
            echo "  --precision STR           Training precision: fp16, bf16, fp32 (default: fp16)"
            echo "  --frame_size INT          Frame size (default: 64)"
            echo "  --sequence_length INT     Video sequence length (default: 16)"
            echo "  --hidden_size INT         Model hidden size (default: 768)"
            echo "  --depth INT               Model depth (default: 12)"
            echo "  --num_heads INT           Number of attention heads (default: 12)"
            echo "  --num_epochs INT          Number of training epochs (default: 100)"
            echo "  --use_appearance          Enable appearance conditioning"
            echo "  --zero_temporal           Zero temporal component for reference tokens"
            echo "  --cfg_scale FLOAT         Classifier-free guidance scale (default: 2.0)"
            echo "  --help                    Show this help message"
            echo ""
            echo "Examples:"
            echo "  # Basic training"
            echo "  $0 --video_dir /path/to/videos"
            echo ""
            echo "  # Training with appearance conditioning"
            echo "  $0 --video_dir /path/to/videos --use_appearance --zero_temporal"
            echo ""
            echo "  # Custom configuration"
            echo "  $0 --video_dir /path/to/videos --batch_size 8 --learning_rate 2e-4 --precision bf16"
            exit 0
            ;;
        *)
            echo "Unknown option $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Validate required arguments
if [ -z "$VIDEO_DIR" ]; then
    echo "Error: --video_dir is required"
    echo "Use --help for usage information"
    exit 1
fi

if [ ! -d "$VIDEO_DIR" ]; then
    echo "Error: Video directory '$VIDEO_DIR' does not exist"
    exit 1
fi

# Create output directory
OUTPUT_DIR="./video_experiments/${EXPERIMENT_NAME}"
mkdir -p "$OUTPUT_DIR"

# Build training command
TRAIN_CMD="python vidmf/training/train_video_meanflow_accelerate.py"
TRAIN_CMD="$TRAIN_CMD --data_dir $VIDEO_DIR"
TRAIN_CMD="$TRAIN_CMD --experiment_name $EXPERIMENT_NAME"
TRAIN_CMD="$TRAIN_CMD --output_dir $OUTPUT_DIR"
TRAIN_CMD="$TRAIN_CMD --batch_size $BATCH_SIZE"
TRAIN_CMD="$TRAIN_CMD --learning_rate $LEARNING_RATE"
TRAIN_CMD="$TRAIN_CMD --mixed_precision $PRECISION"
TRAIN_CMD="$TRAIN_CMD --frame_size $FRAME_SIZE"
TRAIN_CMD="$TRAIN_CMD --sequence_length $SEQUENCE_LENGTH"
TRAIN_CMD="$TRAIN_CMD --hidden_size $HIDDEN_SIZE"
TRAIN_CMD="$TRAIN_CMD --depth $DEPTH"
TRAIN_CMD="$TRAIN_CMD --num_heads $NUM_HEADS"
TRAIN_CMD="$TRAIN_CMD --num_epochs $NUM_EPOCHS"
TRAIN_CMD="$TRAIN_CMD --cfg_scale $CFG_SCALE"
TRAIN_CMD="$TRAIN_CMD --use_8bit_optimizer"

# Add appearance conditioning flags
if [ "$USE_APPEARANCE" = true ]; then
    TRAIN_CMD="$TRAIN_CMD --use_appearance_conditioning"
    TRAIN_CMD="$TRAIN_CMD --use_first_frame_conditioning"
fi

if [ "$ZERO_TEMPORAL" = true ]; then
    TRAIN_CMD="$TRAIN_CMD --zero_reference_temporal"
fi

echo "=========================================="
echo "Video MeanFlow Training with Accelerate"
echo "=========================================="
echo "Experiment: $EXPERIMENT_NAME"
echo "Video Directory: $VIDEO_DIR"
echo "Output Directory: $OUTPUT_DIR"
echo "Batch Size: $BATCH_SIZE"
echo "Learning Rate: $LEARNING_RATE"
echo "Precision: $PRECISION"
echo "Frame Size: ${FRAME_SIZE}x${FRAME_SIZE}"
echo "Sequence Length: $SEQUENCE_LENGTH"
echo "Model: Hidden=${HIDDEN_SIZE}, Depth=${DEPTH}, Heads=${NUM_HEADS}"
echo "Epochs: $NUM_EPOCHS"
echo "Appearance Conditioning: $USE_APPEARANCE"
echo "Zero Temporal: $ZERO_TEMPORAL"
echo "CFG Scale: $CFG_SCALE"
echo "=========================================="

# Launch training with accelerate
echo "Launching training..."
echo "Command: accelerate launch $TRAIN_CMD"
echo ""

accelerate launch $TRAIN_CMD 