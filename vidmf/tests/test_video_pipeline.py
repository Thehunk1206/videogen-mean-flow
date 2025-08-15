#!/usr/bin/env python3
"""
Test script for Video MeanFlow Pipeline

This script tests all components of the video training pipeline
to ensure they work correctly together.
"""

# Standard library imports
import os
import tempfile
import logging
from pathlib import Path

# Third-party imports
import torch
import numpy as np
import cv2

# Local imports
from vidmf.data.video_dataset import VideoDataset, create_video_dataloader
from vidmf.models.video_dit import VideoDiT
from vidmf.models.video_meanflow import VideoMeanFlow

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_dummy_videos(video_dir: str, num_videos: int = 5, num_frames: int = 20):
    """Create dummy video files for testing."""
    
    video_dir = Path(video_dir)
    video_dir.mkdir(parents=True, exist_ok=True)
    
    for i in range(num_videos):
        video_path = video_dir / f"dummy_video_{i:03d}.mp4"
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(video_path), fourcc, 10.0, (64, 64))
        
        # Generate random frames
        prev_frame = None
        for frame_idx in range(num_frames):
            # Create a frame with some pattern
            frame = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
            
            # Add some temporal consistency
            if frame_idx > 0 and prev_frame is not None:
                frame = (0.7 * frame + 0.3 * prev_frame).astype(np.uint8)
            
            prev_frame = frame.copy()
            out.write(frame)
        
        out.release()
        logger.info(f"Created dummy video: {video_path}")


def test_video_dataset():
    """Test video dataset loading."""
    logger.info("Testing video dataset...")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        video_dir = Path(temp_dir) / "videos"
        
        # Create dummy videos with sufficient frames (min_video_length=32 by default)
        create_dummy_videos(video_dir, num_videos=3, num_frames=40)
        
        # Test dataset
        dataset = VideoDataset(
            video_dir=str(video_dir),
            sequence_length=8,
            frame_size=(32, 32),
            frame_skip=1,
            min_video_length=20,  # Lower minimum to match our test videos
            max_videos=3
        )
        
        assert len(dataset) == 3, f"Expected 3 videos, got {len(dataset)}"
        
        # Test data loading
        sample = dataset[0]
        assert 'first_frame' in sample
        assert 'sequence' in sample
        assert sample['first_frame'].shape == (3, 32, 32)
        assert sample['sequence'].shape == (8, 3, 32, 32)
        
        # Test dataloader
        dataloader = create_video_dataloader(
            video_dir=str(video_dir),
            batch_size=2,
            sequence_length=8,
            frame_size=(32, 32),
            num_workers=0  # Avoid multiprocessing issues in tests
        )
        
        batch = next(iter(dataloader))
        assert batch['first_frame'].shape == (2, 3, 32, 32)
        assert batch['sequence'].shape == (2, 8, 3, 32, 32)
        
        logger.info("✓ Video dataset test passed")


def test_video_dit():
    """Test Video DiT model."""
    logger.info("Testing Video DiT model...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create model
    model = VideoDiT(
        img_size=32,
        patch_size=4,
        num_frames=8,
        temporal_patch_size=2,
        in_channels=3,
        hidden_size=128,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0
    ).to(device)
    
    # Test forward pass
    batch_size = 2
    x = torch.randn(batch_size, 3, 8, 32, 32).to(device)
    t = torch.randint(0, 1000, (batch_size,)).to(device)
    r = torch.randint(0, 1000, (batch_size,)).to(device)
    
    with torch.no_grad():
        output = model(x, t, r)
    
    assert output.shape == x.shape, f"Expected {x.shape}, got {output.shape}"
    
    logger.info(f"✓ Video DiT test passed - Model has {sum(p.numel() for p in model.parameters()):,} parameters")


def test_video_meanflow():
    """Test Video MeanFlow."""
    logger.info("Testing Video MeanFlow...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create model and flow
    model = VideoDiT(
        img_size=32,
        patch_size=4,
        num_frames=8,
        temporal_patch_size=2,
        in_channels=3,
        hidden_size=128,
        depth=2,
        num_heads=4
    ).to(device)
    
    video_flow = VideoMeanFlow(
        normalizer=["minmax", None, None],
        flow_ratio=0.5,
        time_dist=["lognorm", -0.4, 1.0],
        use_first_frame_conditioning=True
    )
    
    # Test loss computation
    batch_size = 2
    videos = torch.rand(batch_size, 3, 8, 32, 32).to(device)
    first_frames = torch.rand(batch_size, 3, 32, 32).to(device)
    
    loss, mse_val = video_flow.loss(model, videos, first_frames)
    
    assert isinstance(loss.item(), float)
    assert isinstance(mse_val.item(), float)
    assert loss.requires_grad
    
    logger.info(f"✓ Loss computation test passed - Loss: {loss.item():.6f}")
    
    # Test sampling
    with torch.no_grad():
        generated_video = video_flow.sample(
            model=model,
            first_frame=first_frames,
            num_frames=8,
            sample_steps=5,  # Use fewer steps for faster testing
            device=device
        )
    
    assert generated_video.shape == videos.shape
    assert 0 <= generated_video.min() and generated_video.max() <= 1
    
    logger.info("✓ Video sampling test passed")


def test_mixed_precision():
    """Test mixed precision capabilities."""
    logger.info("Testing mixed precision...")
    
    if not torch.cuda.is_available():
        logger.info("CUDA not available, skipping mixed precision test")
        return
    
    device = torch.device("cuda")
    
    # Test fp16
    model = VideoDiT(
        img_size=32,
        patch_size=4,
        num_frames=8,
        temporal_patch_size=2,
        in_channels=3,
        hidden_size=128,
        depth=2,
        num_heads=4
    ).to(device).half()
    
    video_flow = VideoMeanFlow()
    
    batch_size = 2
    videos = torch.rand(batch_size, 3, 8, 32, 32).to(device).half()
    first_frames = torch.rand(batch_size, 3, 32, 32).to(device).half()
    
    from torch.cuda.amp import autocast
    
    with autocast():
        loss, mse_val = video_flow.loss(model, videos, first_frames)
    
    assert loss.dtype in [torch.float16, torch.float32]  # Mixed precision might upcast
    
    logger.info("✓ Mixed precision test passed")


def test_memory_usage():
    """Test memory usage patterns."""
    logger.info("Testing memory usage...")
    
    if not torch.cuda.is_available():
        logger.info("CUDA not available, skipping memory test")
        return
    
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    
    # Record initial memory
    initial_memory = torch.cuda.memory_allocated(device)
    
    # Create model
    model = VideoDiT(
        img_size=64,
        patch_size=4,
        num_frames=16,
        temporal_patch_size=2,
        in_channels=3,
        hidden_size=256,
        depth=4,
        num_heads=8
    ).to(device)
    
    model_memory = torch.cuda.memory_allocated(device) - initial_memory
    
    # Test forward pass
    batch_size = 1
    videos = torch.rand(batch_size, 3, 16, 64, 64).to(device)
    first_frames = torch.rand(batch_size, 3, 64, 64).to(device)
    
    video_flow = VideoMeanFlow()
    
    with torch.no_grad():
        loss, mse_val = video_flow.loss(model, videos, first_frames)
    
    peak_memory = torch.cuda.max_memory_allocated(device) - initial_memory
    
    logger.info(f"Model memory: {model_memory / 1024**2:.1f} MB")
    logger.info(f"Peak memory: {peak_memory / 1024**2:.1f} MB")
    
    # Clean up
    del model, videos, first_frames
    torch.cuda.empty_cache()
    
    logger.info("✓ Memory usage test passed")


def test_end_to_end_training():
    """Test end-to-end training with dummy data."""
    logger.info("Testing end-to-end training...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        video_dir = Path(temp_dir) / "videos"
        
        # Create dummy videos
        create_dummy_videos(video_dir, num_videos=2, num_frames=40)
        
        # Create dataset and dataloader
        dataloader = create_video_dataloader(
            video_dir=str(video_dir),
            batch_size=1,
            sequence_length=8,
            frame_size=(32, 32),
            min_video_length=20,  # Lower minimum to match our test videos
            num_workers=0
        )
        
        # Create model
        model = VideoDiT(
            img_size=32,
            patch_size=4,
            num_frames=8,
            temporal_patch_size=2,
            in_channels=3,
            hidden_size=128,
            depth=2,
            num_heads=4
        ).to(device)
        
        # Create optimizer
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        
        # Create MeanFlow
        video_flow = VideoMeanFlow()
        
        # Training step
        model.train()
        
        for batch_idx, batch in enumerate(dataloader):
            if batch_idx >= 2:  # Only test a couple batches
                break
                
            sequences = batch['sequence'].to(device)  # (B, T, C, H, W)
            first_frames = batch['first_frame'].to(device)  # (B, C, H, W)
            
            # Rearrange to (B, C, T, H, W)
            sequences = sequences.permute(0, 2, 1, 3, 4)
            
            optimizer.zero_grad()
            
            loss, mse_val = video_flow.loss(model, sequences, first_frames)
            loss.backward()
            
            # Check gradients
            total_norm = 0
            for p in model.parameters():
                if p.grad is not None:
                    total_norm += p.grad.data.norm(2).item() ** 2
            total_norm = total_norm ** 0.5
            
            assert total_norm > 0, "No gradients computed"
            
            optimizer.step()
            
            logger.info(f"Batch {batch_idx}: Loss = {loss.item():.6f}, Grad norm = {total_norm:.6f}")
        
        logger.info("✓ End-to-end training test passed")


def main():
    """Run all tests."""
    logger.info("Starting Video MeanFlow Pipeline Tests")
    logger.info("="*50)
    
    try:
        test_video_dataset()
        test_video_dit()
        test_video_meanflow()
        test_mixed_precision()
        test_memory_usage()
        test_end_to_end_training()
        
        logger.info("="*50)
        logger.info("🎉 All tests passed successfully!")
        logger.info("Your video pipeline is ready for training.")
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        raise
    
    finally:
        # Clean up GPU memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main() 