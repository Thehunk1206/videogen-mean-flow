import os
import json
import torch
import random
from loguru import logger
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as F

try:
    from torchcodec.decoders import VideoDecoder

    HAS_TORCHCODEC = True
except ImportError:
    raise ImportError("TorchCodec is required. Install with: pip install torchcodec")


class VideoDataset(Dataset):
    """
    Simple video dataset that loads consecutive frames from videos using TorchCodec.
    Validates videos once and caches valid paths in JSON for fast startup.
    """

    def __init__(
        self,
        video_dir: str,
        num_frames: int = 16,
        frame_size: Tuple[int, int] = (224, 224),
        validate_videos: bool = False,
        cache_file: Optional[str] = None,
        return_first_frame: bool = False,
        augment: bool = True,
        horizontal_flip_prob: float = 0.5,
        max_stride: int = 8,
        ):
        """
        Args:
            video_dir: Directory containing video files
            num_frames: Number of consecutive frames to sample
            frame_size: (height, width) for output frames
            validate_videos: Whether to re-validate all videos (slow)
            cache_file: Path to cache file (default: video_dir/.video_cache.json)
            return_first_frame: Whether to return first frame separately for conditioning
            augment: Whether to apply data augmentation
            horizontal_flip_prob: Probability of horizontal flip augmentation
            max_stride: Maximum stride to use for sampling
        """
        self.video_dir = Path(video_dir)
        self.num_frames = num_frames
        self.frame_size = frame_size
        self.return_first_frame = return_first_frame
        self.augment = augment
        self.horizontal_flip_prob = horizontal_flip_prob
        self.max_stride = max_stride
        # Set cache file path
        if cache_file is None:
            self.cache_file = self.video_dir / ".video_cache.json"
        else:
            self.cache_file = Path(cache_file)

        # Load or create video cache
        if validate_videos or not self.cache_file.exists():
            logger.info("Validating videos and creating cache...")
            self.valid_videos = self._validate_and_cache_videos()
        else:
            logger.info("Loading videos from cache...")
            self.valid_videos = self._load_cached_videos()

        logger.info(f"Found {len(self.valid_videos)} valid videos")

        if len(self.valid_videos) == 0:
            raise ValueError(f"No valid videos found in {video_dir}")

    def _find_video_files(self) -> List[Path]:
        """Find all video files in directory."""
        extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"}
        video_files = []

        for ext in extensions:
            video_files.extend(self.video_dir.rglob(f"*{ext}"))

        return sorted(video_files)

    def _validate_video(self, video_path: Path) -> Optional[dict]:
        """Validate a single video file with TorchCodec."""
        try:
            # Try to create decoder
            decoder = VideoDecoder(str(video_path))
            metadata = decoder.metadata

            # Check if video has enough frames
            if metadata.num_frames >= self.num_frames:
                relative_path = video_path.relative_to(self.video_dir)
                return {
                    "path": str(relative_path),
                    "num_frames": metadata.num_frames,
                    "fps": metadata.average_fps,
                    "duration": metadata.duration_seconds,
                }
            else:
                logger.debug(
                    f"Video too short: {video_path} ({metadata.num_frames} frames)"
                )
                return None

        except Exception as e:
            logger.debug(f"Failed to validate {video_path}: {e}")
            return None

    def _validate_and_cache_videos(self) -> List[dict]:
        """Validate all videos and save to cache."""
        video_files = self._find_video_files()
        valid_videos = []

        logger.info(f"Validating {len(video_files)} video files...")

        for video_path in video_files:
            video_info = self._validate_video(video_path)
            if video_info:
                valid_videos.append(video_info)

        # Save to cache
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_file, "w") as f:
            json.dump(valid_videos, f, indent=2)

        logger.info(f"Cached {len(valid_videos)} valid videos to {self.cache_file}")
        return valid_videos

    def _load_cached_videos(self) -> List[dict]:
        """Load valid videos from cache."""
        try:
            with open(self.cache_file, "r") as f:
                videos = json.load(f)

            # Verify cached videos still exist
            valid_videos = []
            for video_info in videos:
                video_path = self.video_dir / video_info["path"]
                if video_path.exists():
                    valid_videos.append(video_info)
                else:
                    logger.warning(f"Cached video no longer exists: {video_path}")

            if len(valid_videos) != len(videos):
                logger.info(
                    f"Some cached videos missing, found {len(valid_videos)}/{len(videos)}"
                )

            return valid_videos

        except Exception as e:
            logger.warning(f"Failed to load cache: {e}. Re-validating videos...")
            return self._validate_and_cache_videos()

    def _apply_augmentation(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Apply simple augmentations to video frames.

        Args:
            frames: Video tensor of shape (T, C, H, W)

        Returns:
            Augmented frames of same shape
        """
        if not self.augment:
            return frames

        # Horizontal flip (apply to all frames consistently)
        if random.random() < self.horizontal_flip_prob:
            frames = F.hflip(frames)

        return frames

    def __len__(self):
        return len(self.valid_videos)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Load frames from a video with random stride sampling.

        Returns:
            Dict containing:
                - 'frames': Video frames of shape (num_frames, 3, H, W) in range [0, 1]
                - 'first_frame': First frame (3, H, W) if return_first_frame=True
                - 'video_path': Path to the video file
                - 'start_frame': Starting frame index
                - 'stride': The stride used for sampling
        """
        video_info = self.valid_videos[idx]
        video_path = self.video_dir / video_info["path"]

        try:
            # Create decoder
            decoder = VideoDecoder(str(video_path))

            # Calculate maximum possible stride that allows us to get num_frames
            # Last frame index would be: start_frame + (num_frames - 1) * stride
            # This must be < video_info["num_frames"]
            # In worst case, start_frame = 0, so max stride = (num_frames - 1) / (num_frames - 1) = 1
            # In best case, we can use the full video: (num_frames - 1) / (num_frames - 1) = video_length / num_frames
            max_possible_stride = (video_info["num_frames"] - 1) // (self.num_frames - 1)
            max_possible_stride = max(1, max_possible_stride)  # At least stride of 1
            
            # Choose random stride up to our calculated maximum
            desired_max_stride = min(self.max_stride, max_possible_stride)
            stride = random.randint(1, desired_max_stride)

            # Calculate the span needed for num_frames with this stride
            frame_span = (self.num_frames - 1) * stride + 1

            # Random start frame (ensure we can get num_frames with the chosen stride)
            max_start = video_info["num_frames"] - frame_span
            max_start = max(0, max_start)  # Ensure non-negative
            start_frame = random.randint(0, max_start)

            # Get strided frame indices
            frame_indices = list(range(start_frame, start_frame + frame_span, stride))
            
            # Ensure we have exactly num_frames and all indices are valid
            frame_indices = frame_indices[:self.num_frames]
            
            # Safety check: ensure all frame indices are within bounds
            max_frame_idx = max(frame_indices)
            if max_frame_idx >= video_info["num_frames"]:
                # Fallback to consecutive frames if stride sampling fails
                # logger.warning(f"Stride sampling failed for {video_path}, falling back to consecutive frames")
                
                # Handle case where video is shorter than num_frames
                if video_info["num_frames"] < self.num_frames:
                    # logger.warning(f"Video {video_path} has only {video_info['num_frames']} frames, need {self.num_frames}. Using all available frames with repetition.")
                    # Use all available frames and repeat the last frame to fill num_frames
                    available_frames = list(range(video_info["num_frames"]))
                    # Repeat last frame to reach num_frames
                    last_frame_idx = video_info["num_frames"] - 1
                    while len(available_frames) < self.num_frames:
                        available_frames.append(last_frame_idx)
                    frame_indices = available_frames
                    start_frame = 0
                else:
                    # Normal case: video has enough frames for consecutive sampling
                    max_start = video_info["num_frames"] - self.num_frames
                    start_frame = random.randint(0, max_start)
                    frame_indices = list(range(start_frame, start_frame + self.num_frames))
                
                stride = 1

            # Load frames - returns FrameBatch object
            frame_batch = decoder.get_frames_at(frame_indices)

            # Extract tensor data from FrameBatch
            frames = frame_batch.data  # This gives us the actual tensor (T, C, H, W)

            # Resize if needed
            if frames.shape[-2:] != self.frame_size:
                frames = torch.nn.functional.interpolate(
                    frames.float(),
                    size=self.frame_size,
                    mode="bilinear",
                    align_corners=False,
                )

            # Normalize to [0, 1]
            frames = frames.float() / 255.0

            # Apply augmentation
            frames = self._apply_augmentation(frames)

            # Prepare return dict
            result = {
                "frames": frames,
                "video_path": str(video_info["path"]),
                "start_frame": start_frame,
                "stride": stride,
                "metadata": {
                    "num_frames": video_info["num_frames"],
                    "fps": video_info["fps"],
                    "duration": video_info["duration"],
                },
            }

            # Add first frame if requested
            if self.return_first_frame:
                result["first_frame"] = frames[0]  # (3, H, W)

            return result

        except Exception as e:
            logger.error(f"Failed to load frames from {video_path}: {e}")
            # Return dummy frames as fallback
            dummy_frames = torch.zeros((self.num_frames, 3, *self.frame_size))
            result = {
                "frames": dummy_frames,
                "video_path": str(video_info["path"]),
                "start_frame": 0,
                "stride": 1,
                "metadata": video_info,
            }
            if self.return_first_frame:
                result["first_frame"] = dummy_frames[0]
            return result


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Custom collate function for video batch."""
    frames = torch.stack([item["frames"] for item in batch])
    frames = frames.permute(0, 2, 1, 3, 4)  # Convert to (B, C, T, H, W)

    video_paths = [item["video_path"] for item in batch]
    start_frames = [item["start_frame"] for item in batch]
    metadata = [item["metadata"] for item in batch]

    result = {
        "frames": frames,
        "video_paths": video_paths,
        "start_frames": start_frames,
        "metadata": metadata,
    }

    # Add first frames if present
    if "first_frame" in batch[0]:
        first_frames = torch.stack([item["first_frame"] for item in batch])
        result["first_frames"] = first_frames

    return result


def create_dataloader(
    video_dir: str,
    batch_size: int = 4,
    num_frames: int = 16,
    frame_size: Tuple[int, int] = (224, 224),
    num_workers: int = 4,
    shuffle: bool = True,
    max_stride: int = 8,
    **kwargs,
) -> DataLoader:
    """Create a simple video DataLoader."""
    dataset = VideoDataset(
        video_dir=video_dir, num_frames=num_frames, frame_size=frame_size, max_stride=max_stride, **kwargs
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_fn,
    )


if __name__ == "__main__":
    """
    Simple test script for VideoDataset with timing and visualization.
    """
    import time
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    # Configuration
    video_dir = "/disk1/flow_based_research/celebVQ/256x256"

    if not Path(video_dir).exists():
        print(f"❌ Video directory not found: {video_dir}")
        print("Please update the video_dir path in the script.")
        exit(1)

    print("🚀 Simple Video Dataset Test")
    print("=" * 40)

    # Test 1: Dataset Creation and Timing
    print("\n📊 Testing Dataset Creation")
    start_time = time.time()
    dataset = VideoDataset(
        video_dir=video_dir,
        num_frames=32,
        frame_size=(256, 256),
        validate_videos=False,
        return_first_frame=True,
        augment=True,
    )
    creation_time = time.time() - start_time

    print(f"✓ Dataset created in {creation_time:.2f}s")
    print(f"✓ Found {len(dataset)} valid videos")

    # Test 2: Sample Loading Timing
    print("\n⚡ Testing Sample Loading")
    sample_times = []

    for i in range(min(5, len(dataset))):
        start_time = time.time()
        sample = dataset[i]
        sample_time = time.time() - start_time
        sample_times.append(sample_time)
        print(f"✓ Sample {i+1}: {sample_time:.3f}s, shape: {sample['frames'].shape}")

    avg_time = np.mean(sample_times)
    print(f"✓ Average loading time: {avg_time:.3f}s")

    # Test 3: DataLoader Timing
    print("\n🔄 Testing DataLoader")
    dataloader = create_dataloader(
        video_dir=video_dir,
        batch_size=4,
        num_frames=32,
        frame_size=(256, 256),
        num_workers=4,
        return_first_frame=True,
    )

    start_time = time.time()
    batch = next(iter(dataloader))
    batch_time = time.time() - start_time

    print(f"✓ Batch loaded in {batch_time:.3f}s")
    print(f"✓ Batch frames shape: {batch['frames'].shape}")
    print(f"✓ Batch first_frames shape: {batch['first_frames'].shape}")

    # Test 4: Visualization
    print("\n🎨 Creating Visualization")

    # Configuration for visualization
    num_batches = 4  # Number of batches (columns)
    frames_per_batch = 32  # Number of frames to show per batch (rows)

    # Create grid: rows = frames, columns = batches
    fig, axes = plt.subplots(
        frames_per_batch, num_batches, figsize=(num_batches * 3, frames_per_batch * 3)
    )
    fig.suptitle(
        f"Video Frames: {frames_per_batch} frames from {num_batches} different batches",
        fontsize=14,
    )

    # Handle single batch case
    if num_batches == 1:
        axes = axes.reshape(-1, 1)

    # Get frames from different batches
    for batch_idx in range(num_batches):
        try:
            batch = next(iter(dataloader))
            frames = batch["frames"]  # (B, C, T, H, W)

            # Take first sample from batch
            video_frames = frames[0]  # (C, T, H, W)

            for frame_idx in range(frames_per_batch):
                if (
                    frame_idx < video_frames.shape[1]
                ):  # Check if frame exists (T dimension)
                    # Get frame: (C, H, W)
                    frame = video_frames[:, frame_idx, :, :]

                    # Convert to numpy for display
                    frame_np = frame.permute(1, 2, 0).numpy()
                    frame_np = np.clip(frame_np, 0, 1)

                    axes[frame_idx, batch_idx].imshow(frame_np)
                    axes[frame_idx, batch_idx].set_title(
                        f"B{batch_idx+1} F{frame_idx+1}"
                    )
                    axes[frame_idx, batch_idx].axis("off")
                else:
                    # No more frames available
                    axes[frame_idx, batch_idx].axis("off")

        except StopIteration:
            # No more batches available
            for frame_idx in range(frames_per_batch):
                axes[frame_idx, batch_idx].axis("off")

    plt.tight_layout()
    plt.savefig("video_dataset_frames_grid.png", dpi=150, bbox_inches="tight")
    print(
        f"✓ Saved frames grid ({frames_per_batch}x{num_batches}) to video_dataset_frames_grid.png"
    )

    # Summary
    print("\n📋 Test Summary")
    print(f"✓ Videos found: {len(dataset)}")
    print(f"✓ Creation time: {creation_time:.2f}s")
    print(f"✓ Avg sample time: {avg_time:.3f}s")
    print(f"✓ Batch time: {batch_time:.3f}s")
    print(f"✓ Sample metadata: {sample['metadata']}")

    print("\n🎉 All tests completed!")
