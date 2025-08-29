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
        model: Union[VideoDiT, nn.Module],  # it can be either VideoDiT or nn.Module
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
    ) -> torch.Tensor:
        """
        Generate video samples using VideoMeanFlow.sample().

        Args:
            conditioning_frames: Optional (B, C, H, W) first frames for conditioning
            num_frames: Number of frames to generate (override config)
            sample_steps: Number of sampling steps (override config)
            cfg_scale: CFG scale (override config)

        Returns:
            Generated videos: (B, C, T, H, W)
        """
        # Use provided parameters or fall back to config/defaults
        num_frames = num_frames or self.num_frames
        sample_steps = sample_steps or self.sample_steps
        cfg_scale = cfg_scale or self.cfg_scale

        # Handle optional conditioning frames
        if conditioning_frames is not None:
            # Move conditioning frames to correct device and dtype
            model_dtype = next(self.model.parameters()).dtype
            conditioning_frames = conditioning_frames.to(
                device=self.device, dtype=model_dtype
            )
            batch_size = conditioning_frames.shape[0]

            self.logger.info(
                f"Generating {batch_size} conditioned videos with "
                f"{num_frames} frames, {sample_steps} steps, CFG scale {cfg_scale}"
            )
        else:
            # For unconditional generation, we need to create dummy conditioning frames
            # The VideoMeanFlow.sample method will handle this based on use_first_frame_conditioning
            batch_size = self.config.get("batch_size", 1)
            H = self.config.get("frame_size", 64)
            W = H  # Assume square frames

            model_dtype = next(self.model.parameters()).dtype
            conditioning_frames = torch.randn(
                batch_size, 3, H, W, device=self.device, dtype=model_dtype
            )

            self.logger.info(
                f"Generating {batch_size} unconditional videos with "
                f"{num_frames} frames, {sample_steps} steps, CFG scale {cfg_scale}"
            )

        # Call the existing VideoMeanFlow.sample() method directly
        # Changing the model to eval and train model is handled by the VideoMeanFlow.sample() method itself
        generated_videos = self.video_flow.sample(
            model=self.model,
            conditioning_frame=conditioning_frames,
            num_frames=num_frames,
            sample_steps=sample_steps,
            device=self.device,
            cfg_scale=cfg_scale,
        )

        return generated_videos

    def save_samples(
        self,
        videos: torch.Tensor,
        save_path: Union[str, Path],
        fps: int = 8,
        save_format: str = "mp4",
    ):
        """
        Save generated video samples to disk.

        Args:
            videos: (B, C, T, H, W) tensor of videos
            save_path: Path to save directory
            fps: Frames per second for saved videos
            save_format: Video format ('mp4', 'gif', 'frames')
        """
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)

        # Convert to numpy and denormalize
        videos_np = self._tensor_to_numpy(videos)

        B, T, H, W, C = videos_np.shape

        self.logger.info(f"Saving {B} video samples to {save_path}")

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
