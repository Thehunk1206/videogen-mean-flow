#!/usr/bin/env python3
"""
Multi-GPU Test Script for Video MeanFlow Pipeline

This script tests multi-GPU functionality and distributed training setup.
It can be used to verify that all components work correctly with multiple GPUs.
"""

# Standard library imports
import os
import tempfile
import logging
import argparse
from pathlib import Path

# Third-party imports
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import numpy as np

# Import accelerate if available
try:
    from accelerate import Accelerator
    HAS_ACCELERATE = True
except ImportError:
    HAS_ACCELERATE = False

# Local imports
from vidmf.data.video_dataset import VideoDataset, create_video_dataloader
from vidmf.models.video_dit import VideoDiT
from vidmf.models.video_meanflow import VideoMeanFlow

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def setup_distributed():
    """Setup distributed training environment."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
    else:
        rank, world_size, local_rank = 0, 1, 0
    
    if world_size > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    
    return rank, world_size, local_rank


def create_dummy_videos(video_dir: str, num_videos: int = 10, num_frames: int = 24):
    """Create dummy video files for testing."""
    import cv2
    
    video_dir = Path(video_dir)
    video_dir.mkdir(parents=True, exist_ok=True)
    
    for i in range(num_videos):
        video_path = video_dir / f"test_video_{i:03d}.mp4"
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(video_path), fourcc, 10.0, (64, 64))
        
        # Generate frames with patterns
        for frame_idx in range(num_frames):
            # Create a frame with some patterns for visual verification
            frame = np.zeros((64, 64, 3), dtype=np.uint8)
            
            # Add some patterns based on video index and frame
            frame[i*6:(i+1)*6, :, 0] = 255  # Red stripe for video ID
            frame[:, frame_idx*2:(frame_idx+1)*2, 1] = 255  # Green moving stripe for frame ID
            
            # Add temporal consistency
            if frame_idx == 0:
                prev_frame = np.zeros((64, 64, 3), dtype=np.uint8)
            else:
                frame = (0.8 * frame + 0.2 * prev_frame).astype(np.uint8)
            
            prev_frame = frame.copy()
            out.write(frame)
        
        out.release()
        logger.info(f"Created test video: {video_path}")


def test_single_gpu():
    """Test single GPU functionality."""
    logger.info("Testing single GPU functionality...")
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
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
    
    video_flow = VideoMeanFlow()
    
    # Test data
    batch_size = 2
    videos = torch.rand(batch_size, 3, 8, 32, 32).to(device)
    first_frames = torch.rand(batch_size, 3, 32, 32).to(device)
    
    # Test forward pass
    loss, mse_val = video_flow.loss(model, videos, first_frames)
    
    assert loss.requires_grad, "Loss should require gradients"
    logger.info(f"✓ Single GPU test passed - Loss: {loss.item():.6f}")
    
    return True


def test_ddp_manual():
    """Test manual DDP setup."""
    logger.info("Testing manual DDP setup...")
    
    rank, world_size, local_rank = setup_distributed()
    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
    
    if rank == 0:
        logger.info(f"Manual DDP: Rank {rank}/{world_size}, Device: {device}")
    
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
    
    # Wrap with DDP if multiple GPUs
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])
    
    video_flow = VideoMeanFlow()
    
    # Test data
    batch_size = 2
    videos = torch.rand(batch_size, 3, 8, 32, 32).to(device)
    first_frames = torch.rand(batch_size, 3, 32, 32).to(device)
    
    # Test forward pass
    loss, mse_val = video_flow.loss(model, videos, first_frames)
    
    # Test backward pass
    loss.backward()
    
    # Check gradients exist
    for name, param in model.named_parameters():
        if param.grad is None:
            logger.warning(f"No gradient for parameter: {name}")
        else:
            grad_norm = param.grad.norm().item()
            if grad_norm == 0:
                logger.warning(f"Zero gradient for parameter: {name}")
    
    if rank == 0:
        logger.info(f"✓ Manual DDP test passed - Loss: {loss.item():.6f}")
    
    # Cleanup
    if world_size > 1:
        dist.destroy_process_group()
    
    return True


def test_accelerate_ddp():
    """Test accelerate DDP setup."""
    if not HAS_ACCELERATE:
        logger.info("Accelerate not available, skipping accelerate DDP test")
        return True
    
    logger.info("Testing accelerate DDP setup...")
    
    # Setup accelerate
    accelerator = Accelerator()
    
    logger.info(f"Accelerate: Rank {accelerator.process_index}/{accelerator.num_processes}")
    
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
    )
    
    # Create optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    # Prepare with accelerate
    model, optimizer = accelerator.prepare(model, optimizer)
    
    video_flow = VideoMeanFlow()
    
    # Test data
    batch_size = 2
    videos = torch.rand(batch_size, 3, 8, 32, 32)
    first_frames = torch.rand(batch_size, 3, 32, 32)
    
    # Test forward pass
    loss, mse_val = video_flow.loss(model, videos, first_frames)
    
    # Test backward pass with accelerate
    accelerator.backward(loss)
    optimizer.step()
    optimizer.zero_grad()
    
    if accelerator.is_main_process:
        logger.info(f"✓ Accelerate DDP test passed - Loss: {loss.item():.6f}")
    
    return True


def test_data_loading_distributed():
    """Test distributed data loading."""
    logger.info("Testing distributed data loading...")
    
    rank, world_size, local_rank = setup_distributed()
    
    with tempfile.TemporaryDirectory() as temp_dir:
        video_dir = Path(temp_dir) / "videos"
        
        # Create test videos (only on rank 0)
        if rank == 0:
            create_dummy_videos(video_dir, num_videos=8, num_frames=16)
        
        # Synchronize all processes
        if world_size > 1:
            dist.barrier()
        
        # Create dataset
        dataset = VideoDataset(
            video_dir=str(video_dir),
            sequence_length=8,
            frame_size=(32, 32),
            frame_skip=1
        )
        
        if world_size > 1:
            from torch.utils.data.distributed import DistributedSampler
            sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
            shuffle = False
        else:
            sampler = None
            shuffle = True
        
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=2,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=0,  # Avoid multiprocessing in tests
            drop_last=True
        )
        
        # Test loading data
        batch_count = 0
        for batch in dataloader:
            batch_count += 1
            if batch_count >= 2:  # Test a couple batches
                break
            
            assert 'first_frame' in batch
            assert 'sequence' in batch
            assert batch['first_frame'].shape[0] == 2  # batch size
            assert batch['sequence'].shape[0] == 2
        
        if rank == 0:
            logger.info(f"✓ Distributed data loading test passed - Loaded {batch_count} batches")
        
        # Cleanup
        if world_size > 1:
            dist.destroy_process_group()
    
    return True


def test_communication():
    """Test inter-GPU communication."""
    if not torch.cuda.is_available():
        logger.info("CUDA not available, skipping communication test")
        return True
    
    rank, world_size, local_rank = setup_distributed()
    
    if world_size <= 1:
        logger.info("Single GPU setup, skipping communication test")
        return True
    
    device = torch.device(f'cuda:{local_rank}')
    
    logger.info(f"Testing communication on rank {rank}/{world_size}")
    
    # Test all-reduce
    tensor = torch.tensor([rank], dtype=torch.float32, device=device)
    original_value = tensor.item()
    
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    
    expected_sum = sum(range(world_size))
    actual_sum = tensor.item()
    
    assert abs(actual_sum - expected_sum) < 1e-6, f"All-reduce failed: expected {expected_sum}, got {actual_sum}"
    
    # Test broadcast
    tensor = torch.tensor([rank * 10], dtype=torch.float32, device=device)
    dist.broadcast(tensor, src=0)
    
    assert tensor.item() == 0.0, f"Broadcast failed: expected 0.0, got {tensor.item()}"
    
    if rank == 0:
        logger.info("✓ Inter-GPU communication test passed")
    
    # Cleanup
    dist.destroy_process_group()
    
    return True


def test_memory_efficiency():
    """Test memory efficiency improvements."""
    if not torch.cuda.is_available():
        logger.info("CUDA not available, skipping memory test")
        return True
    
    logger.info("Testing memory efficiency...")
    
    device = torch.device("cuda:0")
    torch.cuda.empty_cache()
    
    # Test with different precisions
    precisions = ["fp32", "fp16"]
    
    for precision in precisions:
        torch.cuda.empty_cache()
        initial_memory = torch.cuda.memory_allocated(device)
        
        # Create model
        model = VideoDiT(
            img_size=64,
            patch_size=4,
            num_frames=16,
            temporal_patch_size=2,
            in_channels=3,
            hidden_size=384,
            depth=6,
            num_heads=6
        ).to(device)
        
        if precision == "fp16":
            model = model.half()
        
        # Test data
        batch_size = 2
        videos = torch.rand(batch_size, 3, 16, 64, 64).to(device)
        first_frames = torch.rand(batch_size, 3, 64, 64).to(device)
        
        if precision == "fp16":
            videos = videos.half()
            first_frames = first_frames.half()
        
        video_flow = VideoMeanFlow()
        
        # Test forward pass
        with torch.cuda.amp.autocast(enabled=(precision == "fp16")):
            loss, mse_val = video_flow.loss(model, videos, first_frames)
        
        peak_memory = torch.cuda.max_memory_allocated(device) - initial_memory
        logger.info(f"Peak memory ({precision}): {peak_memory / 1024**2:.1f} MB")
        
        # Clean up
        del model, videos, first_frames
        torch.cuda.empty_cache()
    
    logger.info("✓ Memory efficiency test passed")
    return True


def main():
    parser = argparse.ArgumentParser(description="Test Multi-GPU Video MeanFlow Pipeline")
    parser.add_argument("--test", type=str, default="all",
                       choices=["all", "single", "ddp", "accelerate", "data", "comm", "memory"],
                       help="Which test to run")
    
    args = parser.parse_args()
    
    # Get distributed info if available
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    
    if rank == 0:
        logger.info("Starting Multi-GPU Video MeanFlow Tests")
        logger.info("=" * 50)
        logger.info(f"World size: {world_size}")
        logger.info(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            logger.info(f"CUDA devices: {torch.cuda.device_count()}")
    
    success = True
    
    try:
        if args.test in ["all", "single"]:
            if rank == 0:  # Only run single GPU test on rank 0
                try:
                    success &= test_single_gpu()
                except NameError:
                    logger.error("❌ test_single_gpu function is not defined.")
                    success = False
        
        if args.test in ["all", "ddp"] and torch.cuda.is_available():
            success &= test_ddp_manual()
        
        if args.test in ["all", "accelerate"] and HAS_ACCELERATE and torch.cuda.is_available():
            success &= test_accelerate_ddp()
        
        if args.test in ["all", "data"]:
            success &= test_data_loading_distributed()
        
        if args.test in ["all", "comm"] and torch.cuda.is_available():
            success &= test_communication()
        
        if args.test in ["all", "memory"] and torch.cuda.is_available():
            if rank == 0:  # Only run memory test on rank 0
                success &= test_memory_efficiency()
        
        if rank == 0:
            logger.info("=" * 50)
            if success:
                logger.info("🎉 All multi-GPU tests passed successfully!")
                logger.info("Your video pipeline is ready for multi-GPU training.")
            else:
                logger.error("❌ Some tests failed!")
    
    except Exception as e:
        if rank == 0:
            logger.error(f"❌ Test failed with error: {e}")
        success = False
    
    finally:
        # Clean up GPU memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    return 0 if success else 1


if __name__ == "__main__":
    exit(main()) 