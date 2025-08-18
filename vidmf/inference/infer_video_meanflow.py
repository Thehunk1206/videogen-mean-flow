#!/usr/bin/env python3
"""
Video MeanFlow Inference Script

Generate videos using trained Video MeanFlow models.
Features:
- Mixed precision inference (fp16/bf16) 
- Various generation modes (single frame to video, interpolation)
- Batch processing
- Video saving utilities
"""

# Standard library imports
import os
import argparse
import logging
import warnings
from pathlib import Path
from typing import List, Optional, Union

# Third-party imports
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
import numpy as np
from PIL import Image
import cv2
import imageio
from tqdm import tqdm

# Local imports
from vidmf.models.video_dit_legacy import VideoDiT
from vidmf.models.video_meanflow import VideoMeanFlow

warnings.filterwarnings("ignore", category=UserWarning)


def setup_logging():
    """Setup basic logging."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)


def load_model_from_checkpoint(
    checkpoint_path: str, 
    device: str = "cuda",
    precision: str = "fp32"
) -> tuple[VideoDiT, VideoMeanFlow, dict]:
    """Load model from checkpoint with proper precision."""
    logger = logging.getLogger(__name__)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint.get('config', {})
    
    logger.info(f"Loading model from {checkpoint_path}")
    logger.info(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
    logger.info(f"Checkpoint loss: {checkpoint.get('loss', 'unknown')}")
    
    # Create model with config from checkpoint
    model = VideoDiT(
        img_size=config.get('frame_size', 64),
        patch_size=config.get('patch_size', 4),
        num_frames=config.get('sequence_length', 16),
        temporal_patch_size=config.get('temporal_patch_size', 2),
        in_channels=3,
        hidden_size=config.get('hidden_size', 768),
        depth=config.get('depth', 12),
        num_heads=config.get('num_heads', 12),
        mlp_ratio=4.0,
        learn_sigma=False
    )
    
    # Load model weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # Set precision
    if precision == "fp16":
        model = model.half()
    elif precision == "bf16":
        model = model.bfloat16()
    
    # Create MeanFlow
    video_flow = VideoMeanFlow(
        normalizer=["minmax", None, None],
        flow_ratio=0.5,
        time_dist=["lognorm", -0.4, 1.0],
        use_first_frame_conditioning=True
    )
    
    logger.info(f"Model loaded with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    return model, video_flow, config


def load_image(image_path: str, size: tuple[int, int] = (64, 64)) -> torch.Tensor:
    """Load and preprocess image."""
    img = Image.open(image_path).convert('RGB')
    img = img.resize(size, Image.LANCZOS)
    img_tensor = torch.from_numpy(np.array(img)).float() / 255.0
    img_tensor = img_tensor.permute(2, 0, 1)  # (C, H, W)
    return img_tensor


def save_video_as_gif(video: torch.Tensor, save_path: str, fps: int = 10):
    """Save video tensor as GIF."""
    # video: (C, T, H, W) or (T, C, H, W)
    if video.dim() == 4:
        if video.shape[1] == 3:  # (T, C, H, W)
            video = video.permute(1, 0, 2, 3)  # (C, T, H, W)
    
    C, T, H, W = video.shape
    
    # Convert to numpy and create frames
    video_np = video.cpu().numpy()
    frames = []
    
    for t in range(T):
        frame = video_np[:, t].transpose(1, 2, 0)  # (H, W, C)
        frame = np.clip(frame * 255, 0, 255).astype(np.uint8)
        frames.append(frame)
    
    # Save as GIF
    duration = 1.0 / fps
    imageio.mimsave(save_path, frames, duration=duration, loop=0)


def save_video_as_mp4(video: torch.Tensor, save_path: str, fps: int = 25):
    """Save video tensor as MP4."""
    # video: (C, T, H, W)
    C, T, H, W = video.shape
    
    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(save_path, fourcc, fps, (W, H))
    
    video_np = video.cpu().numpy()
    
    for t in range(T):
        frame = video_np[:, t].transpose(1, 2, 0)  # (H, W, C)
        frame = np.clip(frame * 255, 0, 255).astype(np.uint8)
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out.write(frame_bgr)
    
    out.release()


def save_frame_grid(video: torch.Tensor, save_path: str, max_frames: int = 16):
    """Save video frames as a grid image."""
    from torchvision.utils import save_image, make_grid
    
    # video: (C, T, H, W)
    C, T, H, W = video.shape
    T = min(T, max_frames)
    
    # Extract frames and create grid
    frames = video[:, :T]  # (C, T, H, W)
    frames = frames.permute(1, 0, 2, 3)  # (T, C, H, W)
    
    grid = make_grid(frames, nrow=int(np.sqrt(T)), normalize=True, value_range=(0, 1))
    save_image(grid, save_path)


@torch.no_grad()
def generate_video_from_image(
    model: VideoDiT,
    video_flow: VideoMeanFlow,
    first_frame: torch.Tensor,
    num_frames: int = 16,
    sample_steps: int = 50,
    device: str = "cuda",
    precision: str = "fp32"
) -> torch.Tensor:
    """Generate video from a single first frame."""
    model.eval()
    
    # Ensure first frame is on device and has batch dimension
    if first_frame.dim() == 3:
        first_frame = first_frame.unsqueeze(0)  # (1, C, H, W)
    
    first_frame = first_frame.to(device)
    
    # Set precision
    if precision == "fp16":
        first_frame = first_frame.half()
    elif precision == "bf16":
        first_frame = first_frame.bfloat16()
    
    # Generate video using mixed precision
    autocast_context = autocast(enabled=(precision in ["fp16", "bf16"]))
    
    with autocast_context:
        generated_video = video_flow.sample(
            model=model,
            first_frame=first_frame,
            num_frames=num_frames,
            sample_steps=sample_steps,
            device=device
        )
    
    return generated_video.float()  # Convert back to fp32 for saving


@torch.no_grad()
def interpolate_video(
    model: VideoDiT,
    video_flow: VideoMeanFlow,
    first_frame: torch.Tensor,
    last_frame: torch.Tensor,
    num_frames: int = 16,
    sample_steps: int = 50,
    device: str = "cuda",
    precision: str = "fp32"
) -> torch.Tensor:
    """Interpolate between first and last frame."""
    model.eval()
    
    # Ensure frames are on device and have batch dimension
    if first_frame.dim() == 3:
        first_frame = first_frame.unsqueeze(0)
    if last_frame.dim() == 3:
        last_frame = last_frame.unsqueeze(0)
    
    first_frame = first_frame.to(device)
    last_frame = last_frame.to(device)
    
    # Set precision
    if precision == "fp16":
        first_frame = first_frame.half()
        last_frame = last_frame.half()
    elif precision == "bf16":
        first_frame = first_frame.bfloat16()
        last_frame = last_frame.bfloat16()
    
    # Interpolate using mixed precision
    autocast_context = autocast(enabled=(precision in ["fp16", "bf16"]))
    
    with autocast_context:
        interpolated_video = video_flow.interpolate(
            model=model,
            first_frame=first_frame,
            last_frame=last_frame,
            num_frames=num_frames,
            sample_steps=sample_steps,
            device=device
        )
    
    return interpolated_video.float()


def batch_generate_videos(
    model: VideoDiT,
    video_flow: VideoMeanFlow,
    first_frames: List[torch.Tensor],
    output_dir: str,
    num_frames: int = 16,
    sample_steps: int = 50,
    device: str = "cuda",
    precision: str = "fp32",
    save_format: str = "gif"
):
    """Generate videos from multiple first frames."""
    logger = logging.getLogger(__name__)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Generating {len(first_frames)} videos...")
    
    for i, first_frame in enumerate(tqdm(first_frames, desc="Generating videos")):
        # Generate video
        generated_video = generate_video_from_image(
            model=model,
            video_flow=video_flow,
            first_frame=first_frame,
            num_frames=num_frames,
            sample_steps=sample_steps,
            device=device,
            precision=precision
        )
        
        # Save video
        video = generated_video[0]  # Remove batch dimension
        
        if save_format == "gif":
            save_path = output_dir / f"video_{i:04d}.gif"
            save_video_as_gif(video, str(save_path))
        elif save_format == "mp4":
            save_path = output_dir / f"video_{i:04d}.mp4"
            save_video_as_mp4(video, str(save_path))
        
        # Also save frame grid
        grid_path = output_dir / f"frames_{i:04d}.png"
        save_frame_grid(video, str(grid_path))
    
    logger.info(f"Videos saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Video MeanFlow Inference")
    
    # Model arguments
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--precision", type=str, default="fp32",
                        choices=["fp32", "fp16", "bf16"],
                        help="Inference precision")
    
    # Generation arguments
    parser.add_argument("--mode", type=str, default="generate",
                        choices=["generate", "interpolate", "batch"],
                        help="Generation mode")
    parser.add_argument("--first_frame", type=str, 
                        help="Path to first frame image")
    parser.add_argument("--last_frame", type=str,
                        help="Path to last frame image (for interpolation)")
    parser.add_argument("--input_dir", type=str,
                        help="Directory of images for batch processing")
    parser.add_argument("--num_frames", type=int, default=16,
                        help="Number of frames to generate")
    parser.add_argument("--sample_steps", type=int, default=50,
                        help="Number of sampling steps")
    
    # Output arguments
    parser.add_argument("--output_dir", type=str, default="./inference_output",
                        help="Output directory")
    parser.add_argument("--save_format", type=str, default="gif",
                        choices=["gif", "mp4", "both"],
                        help="Video save format")
    parser.add_argument("--fps", type=int, default=10,
                        help="Frames per second for video")
    
    # Hardware arguments
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to use for inference")
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging()
    
    # Check device
    if args.device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, using CPU")
        args.device = "cpu"
    
    logger.info(f"Using device: {args.device}")
    logger.info(f"Using precision: {args.precision}")
    
    # Load model
    logger.info("Loading model...")
    model, video_flow, config = load_model_from_checkpoint(
        args.checkpoint, args.device, args.precision
    )
    
    frame_size = config.get('frame_size', 64)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Run inference based on mode
    if args.mode == "generate":
        if not args.first_frame:
            raise ValueError("--first_frame is required for generate mode")
        
        logger.info(f"Generating video from {args.first_frame}")
        
        # Load first frame
        first_frame = load_image(args.first_frame, (frame_size, frame_size))
        
        # Generate video
        generated_video = generate_video_from_image(
            model=model,
            video_flow=video_flow,
            first_frame=first_frame,
            num_frames=args.num_frames,
            sample_steps=args.sample_steps,
            device=args.device,
            precision=args.precision
        )
        
        # Save results
        video = generated_video[0]  # Remove batch dimension
        
        if args.save_format in ["gif", "both"]:
            gif_path = output_dir / "generated_video.gif"
            save_video_as_gif(video, str(gif_path), args.fps)
            logger.info(f"GIF saved to {gif_path}")
        
        if args.save_format in ["mp4", "both"]:
            mp4_path = output_dir / "generated_video.mp4"
            save_video_as_mp4(video, str(mp4_path), args.fps)
            logger.info(f"MP4 saved to {mp4_path}")
        
        # Save frame grid
        grid_path = output_dir / "frame_grid.png"
        save_frame_grid(video, str(grid_path))
        logger.info(f"Frame grid saved to {grid_path}")
    
    elif args.mode == "interpolate":
        if not args.first_frame or not args.last_frame:
            raise ValueError("--first_frame and --last_frame are required for interpolate mode")
        
        logger.info(f"Interpolating between {args.first_frame} and {args.last_frame}")
        
        # Load frames
        first_frame = load_image(args.first_frame, (frame_size, frame_size))
        last_frame = load_image(args.last_frame, (frame_size, frame_size))
        
        # Interpolate
        interpolated_video = interpolate_video(
            model=model,
            video_flow=video_flow,
            first_frame=first_frame,
            last_frame=last_frame,
            num_frames=args.num_frames,
            sample_steps=args.sample_steps,
            device=args.device,
            precision=args.precision
        )
        
        # Save results
        video = interpolated_video[0]  # Remove batch dimension
        
        if args.save_format in ["gif", "both"]:
            gif_path = output_dir / "interpolated_video.gif"
            save_video_as_gif(video, str(gif_path), args.fps)
            logger.info(f"GIF saved to {gif_path}")
        
        if args.save_format in ["mp4", "both"]:
            mp4_path = output_dir / "interpolated_video.mp4"
            save_video_as_mp4(video, str(mp4_path), args.fps)
            logger.info(f"MP4 saved to {mp4_path}")
        
        # Save frame grid
        grid_path = output_dir / "interpolated_frame_grid.png"
        save_frame_grid(video, str(grid_path))
        logger.info(f"Frame grid saved to {grid_path}")
    
    elif args.mode == "batch":
        if not args.input_dir:
            raise ValueError("--input_dir is required for batch mode")
        
        # Load all images from directory
        input_dir = Path(args.input_dir)
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        image_paths = [p for p in input_dir.iterdir() 
                      if p.suffix.lower() in image_extensions]
        
        if not image_paths:
            raise ValueError(f"No images found in {input_dir}")
        
        logger.info(f"Found {len(image_paths)} images for batch processing")
        
        # Load images
        first_frames = []
        for img_path in sorted(image_paths):
            frame = load_image(str(img_path), (frame_size, frame_size))
            first_frames.append(frame)
        
        # Generate videos
        batch_generate_videos(
            model=model,
            video_flow=video_flow,
            first_frames=first_frames,
            output_dir=str(output_dir),
            num_frames=args.num_frames,
            sample_steps=args.sample_steps,
            device=args.device,
            precision=args.precision,
            save_format=args.save_format
        )
    
    logger.info("Inference completed!")


if __name__ == "__main__":
    main() 