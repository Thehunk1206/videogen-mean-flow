"""
Video sampling utilities using VideoMeanFlow directly.
"""

import os
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, Union
import logging

from vidmf.models.video_meanflow import VideoMeanFlow
from vidmf.models.video_dit import VideoDiT

try:
    from accelerate import Accelerator

    HAS_ACCELERATE = True
except ImportError:
    HAS_ACCELERATE = False

try:
    import cv2

    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False

try:
    import imageio

    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False


class VideoSampler:
    """
    Video sampler that wraps around VideoMeanFlow.sample() method.
    This is a lightweight wrapper that uses the existing sampling logic.
    """

    def __init__(
        self,
        model: Union[VideoDiT, nn.Module],
        video_flow: VideoMeanFlow,
        accelerator: Optional["Accelerator"] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize video sampler.

        Args:
            model: Trained video model (e.g., VideoDiT)
            video_flow: VideoMeanFlow instance with existing sample() method
            accelerator: Accelerate instance for device management
            config: Sampling configuration dictionary
        """
        self.model = model
        self.video_flow = video_flow
        self.accelerator = accelerator
        self.config = config or {}

        # Set default sampling parameters from config
        self.num_frames = self.config.get("num_frames", 16)
        self.sample_steps = self.config.get("sample_steps", 1)
        self.cfg_scale = self.config.get("cfg_scale", 1.0)
        self.device = self.config.get(
            "device", "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Override device with accelerator if available
        if self.accelerator is not None:
            self.device = self.accelerator.device

        self.logger = logging.getLogger(__name__)

    @torch.no_grad()
    def sample(
        self,
        conditioning_frames: Optional[torch.Tensor] = None,
        num_frames: Optional[int] = None,
        sample_steps: Optional[int] = None,
        cfg_scale: Optional[float] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_samples: Optional[int] = None,     # NEW: Number of samples to generate in loop
        batch_size: Optional[int] = None,      # Memory control: samples per batch
    ) -> torch.Tensor:
        """
        Generate video samples using VideoMeanFlow.sample().

        Args:
            conditioning_frames: Optional (B, C, H, W) first frames for conditioning
            num_frames: Number of frames to generate (override config)
            sample_steps: Number of sampling steps (override config)
            cfg_scale: CFG scale (override config)
            height: Height of generated videos (override config)
            width: Width of generated videos (override config)
            batch_size: Number of videos to generate (override config)

        Returns:
            Generated videos: (B, C, T, H, W)
        """
        # Use provided parameters or fall back to config/defaults
        num_samples = num_samples or self.config.get('num_samples', 1)  # Total samples to generate
        batch_size = batch_size or self.config.get('batch_size', 1)     # Samples per batch (memory control)

        # Get dimensions from parameters or config
        height = height or self.config.get('frame_size', 64)
        width = width or self.config.get('frame_size', 64)
        num_frames = num_frames or self.num_frames
        sample_steps = sample_steps or self.sample_steps
        cfg_scale = cfg_scale or self.cfg_scale
        
        # Handle optional conditioning frames
        if conditioning_frames is not None:
            # Move conditioning frames to correct device and dtype
            model_dtype = next(self.model.parameters()).dtype
            conditioning_frames = conditioning_frames.to(
                device=self.device, 
                dtype=model_dtype
            )
            
            # Extract single conditioning frame from batch if needed
            # VideoMeanFlow.sample() expects single conditioning frame or None
            if conditioning_frames.dim() == 4 and conditioning_frames.shape[0] > 0:
                # Use first frame as conditioning for all samples
                conditioning_frame = conditioning_frames[0:1]  # Keep batch dim
            else:
                conditioning_frame = conditioning_frames
                
            # Override height/width from conditioning frames if not specified
            if height == self.config.get('frame_size', 64):  # Using default
                height = conditioning_frames.shape[-2]
            if width == self.config.get('frame_size', 64):  # Using default  
                width = conditioning_frames.shape[-1]

            self.logger.info(
                f"Generating {batch_size} conditioned videos with "
                f"{num_frames} frames, {height}x{width}, {sample_steps} steps, CFG scale {cfg_scale}"
            )
        else:
            conditioning_frame = None
            self.logger.info(
                f"Generating {batch_size} unconditional videos with "
                f"{num_frames} frames, {height}x{width}, {sample_steps} steps"
            )

        # Generate samples in batches to control memory usage
        all_samples = []
        
        for i in range(0, num_samples, batch_size):
            current_batch_size = min(batch_size, num_samples - i)
            
            self.logger.info(f"Generating batch {i//batch_size + 1}: {current_batch_size} samples")
            
            # Call VideoMeanFlow.sample() with current batch size
            batch_samples = self.video_flow.sample(
                model=self.model,
                conditioning_frame=conditioning_frame,
                num_frames=num_frames,
                height=height,
                width=width,
                batch_size=current_batch_size,  # Use current batch size
                sample_steps=sample_steps,
                device=self.device,
                cfg_scale=cfg_scale,
            )
            
            all_samples.append(batch_samples)
            
            # Clear GPU cache between batches
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # Concatenate all batches
        generated_videos = torch.cat(all_samples, dim=0)
        
        return generated_videos

    def save_samples(
        self,
        videos: torch.Tensor,
        save_path: Union[str, Path],
        fps: int = 8,
        save_format: str = "mp4",
    ):
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)

        # Convert to numpy and denormalize
        videos_np = self._tensor_to_numpy(videos)
        B, T, H, W, C = videos_np.shape

        self.logger.info(f"Saving {B} video samples to {save_path}")

        # For MP4/GIF with multiple samples, create grid
        if B > 1 and save_format in ["mp4", "gif"]:
            grid_video = self._create_video_grid(videos_np)
            if save_format == "mp4":
                self._save_mp4(grid_video, save_path / "samples_grid.mp4", fps)
            elif save_format == "gif":
                self._save_gif(grid_video, save_path / "samples_grid.gif", fps)
        else:
            # Original individual file saving logic
            for batch_idx in range(B):
                video = videos_np[batch_idx]  # (T, H, W, C)

                if save_format == "mp4":
                    self._save_mp4(video, save_path / f"sample_{batch_idx:03d}.mp4", fps)
                elif save_format == "gif":
                    self._save_gif(video, save_path / f"sample_{batch_idx:03d}.gif", fps)
                elif save_format == "frames":
                    frame_dir = save_path / f"sample_{batch_idx:03d}"
                    self._save_frames(video, frame_dir)
                else:
                    raise ValueError(f"Unsupported save format: {save_format}")

    def _tensor_to_numpy(self, videos: torch.Tensor) -> np.ndarray:
        """Convert tensor videos to numpy arrays and denormalize."""
        # # Move to CPU and convert to numpy
        videos = videos.cpu().numpy()

        # Convert from (B, C, T, H, W) to (B, T, H, W, C)
        videos = videos.transpose(0, 2, 3, 4, 1)

        # Clamp to [0, 1] and convert to uint8
        videos = np.clip(videos, 0, 1)
        videos = (videos * 255).astype(np.uint8)

        return videos
    
    def _create_video_grid(self, videos_np: np.ndarray) -> np.ndarray:
        """Create a grid layout of multiple videos."""
        B, T, H, W, C = videos_np.shape
        
        # Determine grid size (try to make it as square as possible)
        import math
        grid_cols = int(math.ceil(math.sqrt(B)))
        grid_rows = int(math.ceil(B / grid_cols))
        
        # Create grid canvas
        grid_height = grid_rows * H
        grid_width = grid_cols * W
        grid_video = np.zeros((T, grid_height, grid_width, C), dtype=videos_np.dtype)
        
        # Place videos in grid
        for idx in range(B):
            row = idx // grid_cols
            col = idx % grid_cols
            
            start_h = row * H
            end_h = start_h + H
            start_w = col * W
            end_w = start_w + W
            
            grid_video[:, start_h:end_h, start_w:end_w, :] = videos_np[idx]
        
        return grid_video

    def _save_mp4(self, video: np.ndarray, path: Path, fps: int):
        """Save video as MP4 using imageio or opencv."""
        if HAS_IMAGEIO:
            imageio.mimsave(str(path), video, fps=fps)
        elif HAS_OPENCV:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            H, W = video.shape[1:3]
            writer = cv2.VideoWriter(str(path), fourcc, fps, (W, H))

            for frame in video:
                # Convert RGB to BGR for OpenCV
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                writer.write(frame_bgr)

            writer.release()
        else:
            self.logger.warning(
                "Neither imageio nor opencv available. Saving as frames instead."
            )
            frame_dir = path.parent / path.stem
            self._save_frames(video, frame_dir)

    def _save_gif(self, video: np.ndarray, path: Path, fps: int):
        """Save video as GIF."""
        if HAS_IMAGEIO:
            duration = 1.0 / fps
            imageio.mimsave(str(path), video, duration=duration)
        else:
            self.logger.warning(
                "imageio not available. Cannot save GIF. Saving as frames instead."
            )
            frame_dir = path.parent / path.stem
            self._save_frames(video, frame_dir)

    def _save_frames(self, video: np.ndarray, frame_dir: Path):
        """Save video as individual frame images."""
        frame_dir.mkdir(parents=True, exist_ok=True)

        if HAS_IMAGEIO:
            for i, frame in enumerate(video):
                frame_path = frame_dir / f"frame_{i:03d}.png"
                imageio.imsave(str(frame_path), frame)
        elif HAS_OPENCV:
            for i, frame in enumerate(video):
                frame_path = frame_dir / f"frame_{i:03d}.png"
                # Convert RGB to BGR for OpenCV
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(frame_path), frame_bgr)
        else:
            self.logger.error(
                "Neither imageio nor opencv available. Cannot save frames."
            )


def save_video_samples(
    accelerator: Optional["Accelerator"],
    videos: torch.Tensor,
    save_path: Union[str, Path],
    fps: int = 8,
):
    """
    Utility function for saving video samples (backward compatibility).

    Args:
        accelerator: Accelerate instance
        videos: Generated video tensor
        save_path: Path to save
        fps: Frames per second
    """
    if accelerator is not None and not accelerator.is_main_process:
        return

    # Create a temporary sampler for saving
    sampler = VideoSampler(
        model=None,  # Not needed for saving
        video_flow=None,  # Not needed for saving
        accelerator=accelerator,
    )

    sampler.save_samples(videos, save_path, fps=fps)


if __name__ == "__main__":
    # Simple VideoSampler test with consistent dimensions
    print("=== VideoSampler Test (128x128x16) ===")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Create VideoMeanFlow
    video_flow = VideoMeanFlow(
        normalizer=["minmax", None, None],
        time_sampler="uniform",
        use_improved_cfg=True,
        cfg_drop_prob=0.1
    )
    
    # Create small VideoDiT model for testing
    model = VideoDiT(
        patch_size=4,
        temporal_patch_size=2,
        in_channels=3,
        hidden_size=384,
        depth=4,
        num_heads=6,
        use_appearance_conditioning=True,
    ).to(device)
    
    # Simple config - consistent 128x128x16
    config = {
        "num_frames": 16,
        "frame_size": 128,
        "sample_steps": 1,
        "cfg_scale": 1.5,
        "num_samples": 2
    }
    
    sampler = VideoSampler(model=model, video_flow=video_flow, config=config)
    print(f"✓ VideoSampler created")
    
    # Test 1: Unconditional sampling
    print(f"\n--- Test 1: Unconditional (128x128x16) ---")
    uncond_samples = sampler.sample(
        num_samples=2,
        batch_size=1,
        num_frames=16,
        height=128,
        width=128
    )
    print(f"✓ Unconditional: {uncond_samples.shape}")
    
    # Test 2: Conditional sampling  
    print(f"\n--- Test 2: Conditional (128x128x16) ---")
    conditioning_frame = torch.rand(1, 3, 128, 128, device=device)
    
    cond_samples = sampler.sample(
        conditioning_frames=conditioning_frame,
        num_samples=8,
        batch_size=1,
        num_frames=16,
        height=128,
        width=128,
        cfg_scale=2.0
    )
    print(f"✓ Conditional: {cond_samples.shape}")
    
    # Test 3: Save samples in all formats
    print(f"\n--- Test 3: Save samples (128x128x16) ---")
    save_dir = Path("samples/test_128x128x16")
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Use unconditional samples for saving
    test_videos = cond_samples  # Use just 1 sample for saving
    print(f"Saving video shape: {test_videos.shape}")
    
    for save_format in ["frames", "mp4", "gif"]:
        try:
            sampler.save_samples(
                test_videos,
                save_dir,
                fps=8,
                save_format=save_format
            )
            
            if save_format == "frames":
                frame_dir = save_dir / "sample_000"
                if frame_dir.exists():
                    frame_count = len(list(frame_dir.glob("*.png")))
                    print(f"✓ Frames: {frame_count} files saved")
                else:
                    print(f"✗ Frames: Directory not found")
                    
            elif save_format == "mp4":
                mp4_file = save_dir / "sample_000.mp4"
                if mp4_file.exists():
                    print(f"✓ MP4: {mp4_file}")
                else:
                    print(f"✗ MP4: File not created")
                    
            elif save_format == "gif":
                gif_file = save_dir / "sample_000.gif"
                if gif_file.exists():
                    print(f"✓ GIF: {gif_file}")
                else:
                    print(f"✗ GIF: File not created")
                    
        except Exception as e:
            print(f"✗ {save_format.upper()}: {e}")
    
    print(f"\n✓ Test completed! Check '{save_dir}' for saved samples.")
    print(f"=== VideoSampler Test Complete ===")
