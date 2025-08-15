#!/usr/bin/env python3
"""
Video MeanFlow Training Script

Complete training pipeline for video generation using MeanFlow on DiT architecture.
Features:
- Mixed precision training (fp16/bf16)
- 8-bit optimizer from bitsandbytes for memory efficiency
- Comprehensive logging and monitoring
- Automatic checkpointing and resuming
- Video sampling and evaluation
"""

# Standard library imports
import os
import sys
import argparse
import logging
import warnings
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

# Third-party imports
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
import numpy as np
from tqdm import tqdm
import wandb

# Local imports
from vidmf.data.video_dataset import VideoDataset, create_video_dataloader
from vidmf.models.video_dit import VideoDiT
from vidmf.models.video_meanflow import VideoMeanFlow

# Try to import bitsandbytes for 8-bit optimization
try:
    import bitsandbytes as bnb
    HAS_BITSANDBYTES = True
except ImportError:
    print("Warning: bitsandbytes not found. Falling back to regular AdamW.")
    HAS_BITSANDBYTES = False

warnings.filterwarnings("ignore", category=UserWarning)


def setup_logging(log_dir: str, experiment_name: str) -> logging.Logger:
    """Setup comprehensive logging."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger("video_meanflow")
    logger.setLevel(logging.INFO)
    
    # Clear existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # File handler
    log_file = log_dir / f"{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    epoch: int,
    step: int,
    loss: float,
    config: Dict[str, Any],
    checkpoint_dir: str,
    is_best: bool = False
):
    """Save training checkpoint."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scaler_state_dict': scaler.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'loss': loss,
        'config': config
    }
    
    # Save regular checkpoint
    checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch:04d}.pth"
    torch.save(checkpoint, checkpoint_path)
    
    # Save latest checkpoint
    latest_path = checkpoint_dir / "checkpoint_latest.pth"
    torch.save(checkpoint, latest_path)
    
    # Save best checkpoint
    if is_best:
        best_path = checkpoint_dir / "checkpoint_best.pth"
        torch.save(checkpoint, best_path)
    
    return str(checkpoint_path)


def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    device: str = "cuda"
) -> Dict[str, Any]:
    """Load training checkpoint."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scaler.load_state_dict(checkpoint['scaler_state_dict'])
    
    if scheduler and checkpoint.get('scheduler_state_dict'):
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    return {
        'epoch': checkpoint['epoch'],
        'step': checkpoint['step'],
        'loss': checkpoint['loss'],
        'config': checkpoint.get('config', {})
    }


def save_video_samples(videos: torch.Tensor, save_path: str):
    """Save video samples as a grid of frames."""
    import torchvision.utils as vutils
    from torchvision.utils import save_image
    import imageio
    
    # videos: (B, C, T, H, W)
    B, C, T, H, W = videos.shape
    
    # Save as individual videos
    for b in range(min(B, 4)):  # Save up to 4 videos
        video_frames = videos[b].cpu()  # (C, T, H, W)
        
        # Create gif
        frames_list = []
        for t in range(T):
            frame = video_frames[:, t].permute(1, 2, 0)  # (H, W, C)
            frame = (frame.clamp(0, 1) * 255).numpy().astype(np.uint8)
            frames_list.append(frame)
        
        gif_path = f"{save_path}_sample_{b}.gif"
        imageio.mimsave(gif_path, frames_list, duration=0.1)
    
    # Save frame grid
    grid_frames = []
    for t in range(min(T, 8)):  # Show up to 8 frames
        frame_batch = videos[:4, :, t]  # (B, C, H, W) - up to 4 videos
        grid_frames.append(frame_batch)
    
    if grid_frames:
        grid = torch.cat(grid_frames, dim=0)  # Stack all frames
        grid_path = f"{save_path}_grid.png"
        save_image(grid, grid_path, nrow=4, normalize=True, value_range=(0, 1))


def create_optimizer(model: nn.Module, learning_rate: float, use_8bit: bool = True):
    """Create optimizer with optional 8-bit precision."""
    if use_8bit and HAS_BITSANDBYTES:
        print("Using 8-bit AdamW optimizer")
        optimizer = bnb.optim.AdamW8bit(
            model.parameters(),
            lr=learning_rate,
            weight_decay=0.01,
            betas=(0.9, 0.95)
        )
    else:
        print("Using regular AdamW optimizer")
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=0.01,
            betas=(0.9, 0.95)
        )
    
    return optimizer


def train_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    video_flow: VideoMeanFlow,
    device: str,
    epoch: int,
    logger: logging.Logger,
    precision: str = "fp16",
    log_interval: int = 100,
    accumulation_steps: int = 1
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    num_batches = len(dataloader)
    
    # Progress bar
    pbar = tqdm(
        enumerate(dataloader),
        total=num_batches,
        desc=f"Epoch {epoch}",
        ncols=120
    )
    
    for step, batch in pbar:
        # Move data to device
        sequences = batch['sequence'].to(device)  # (B, T, C, H, W)
        first_frames = batch['first_frame'].to(device)  # (B, C, H, W)
        
        # Rearrange to (B, C, T, H, W)
        sequences = sequences.permute(0, 2, 1, 3, 4)
        
        # Mixed precision forward pass
        autocast_context = autocast(enabled=(precision in ["fp16", "bf16"]))
        
        with autocast_context:
            loss, mse_val = video_flow.loss(model, sequences, first_frames)
            loss = loss / accumulation_steps  # Scale loss for accumulation
        
        # Backward pass
        scaler.scale(loss).backward()
        
        # Update weights every accumulation_steps
        if (step + 1) % accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        
        # Logging
        current_loss = loss.item() * accumulation_steps
        total_loss += current_loss
        
        if step % log_interval == 0:
            lr = optimizer.param_groups[0]['lr']
            logger.info(
                f"Epoch {epoch}, Step {step}/{num_batches}, "
                f"Loss: {current_loss:.6f}, MSE: {mse_val.item():.6f}, "
                f"LR: {lr:.2e}"
            )
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f"{current_loss:.4f}",
            'mse': f"{mse_val.item():.4f}",
            'lr': f"{optimizer.param_groups[0]['lr']:.2e}"
        })
    
    avg_loss = total_loss / num_batches
    return avg_loss


def main():
    parser = argparse.ArgumentParser(description="Train Video MeanFlow")
    
    # Data arguments
    parser.add_argument("--video_dir", type=str, required=True,
                        help="Directory containing training videos")
    parser.add_argument("--sequence_length", type=int, default=16,
                        help="Number of frames per sequence")
    parser.add_argument("--frame_size", type=int, default=64,
                        help="Frame size (height and width)")
    parser.add_argument("--frame_skip", type=int, default=1,
                        help="Skip frames to reduce temporal correlation")
    
    # Model arguments
    parser.add_argument("--hidden_size", type=int, default=768,
                        help="Model hidden dimension")
    parser.add_argument("--depth", type=int, default=12,
                        help="Number of transformer layers")
    parser.add_argument("--num_heads", type=int, default=12,
                        help="Number of attention heads")
    parser.add_argument("--patch_size", type=int, default=4,
                        help="Spatial patch size")
    parser.add_argument("--temporal_patch_size", type=int, default=2,
                        help="Temporal patch size")
    
    # Training arguments
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--num_epochs", type=int, default=1000,
                        help="Number of training epochs")
    parser.add_argument("--precision", type=str, default="fp16", 
                        choices=["fp32", "fp16", "bf16"],
                        help="Training precision")
    parser.add_argument("--use_8bit_optimizer", action="store_true",
                        help="Use 8-bit optimizer")
    parser.add_argument("--accumulation_steps", type=int, default=1,
                        help="Gradient accumulation steps")
    
    # Logging and saving
    parser.add_argument("--experiment_name", type=str, default="video_meanflow",
                        help="Experiment name")
    parser.add_argument("--output_dir", type=str, default="./video_experiments",
                        help="Output directory")
    parser.add_argument("--log_interval", type=int, default=100,
                        help="Logging interval")
    parser.add_argument("--save_interval", type=int, default=10,
                        help="Checkpoint saving interval (epochs)")
    parser.add_argument("--sample_interval", type=int, default=20,
                        help="Video sampling interval (epochs)")
    
    # Resume training
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    
    # Miscellaneous
    parser.add_argument("--num_workers", type=int, default=4,
                        help="Number of dataloader workers")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--use_wandb", action="store_true",
                        help="Use Weights & Biases logging")
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir) / args.experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    logger = setup_logging(output_dir / "logs", args.experiment_name)
    logger.info(f"Starting experiment: {args.experiment_name}")
    logger.info(f"Arguments: {vars(args)}")
    
    # Initialize wandb if requested
    if args.use_wandb:
        wandb.init(
            project="video-meanflow",
            name=args.experiment_name,
            config=vars(args)
        )
    
    # Create dataset and dataloader
    logger.info("Creating dataset...")
    dataloader = create_video_dataloader(
        video_dir=args.video_dir,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        frame_size=(args.frame_size, args.frame_size),
        frame_skip=args.frame_skip,
        num_workers=args.num_workers
    )
    logger.info(f"Dataset created with {len(dataloader)} batches per epoch")
    
    # Create model
    logger.info("Creating model...")
    model = VideoDiT(
        img_size=args.frame_size,
        patch_size=args.patch_size,
        num_frames=args.sequence_length,
        temporal_patch_size=args.temporal_patch_size,
        in_channels=3,
        hidden_size=args.hidden_size,
        depth=args.depth,
        num_heads=args.num_heads,
        mlp_ratio=4.0,
        learn_sigma=False
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model created with {num_params:,} trainable parameters")
    
    # Create MeanFlow
    video_flow = VideoMeanFlow(
        normalizer=["minmax", None, None],
        flow_ratio=0.5,
        time_dist=["lognorm", -0.4, 1.0],
        use_first_frame_conditioning=True
    )
    
    # Create optimizer
    optimizer = create_optimizer(
        model, 
        args.learning_rate, 
        use_8bit=args.use_8bit_optimizer
    )
    
    # Create scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=args.num_epochs * len(dataloader)
    )
    
    # Mixed precision scaler
    scaler = GradScaler(enabled=(args.precision in ["fp16", "bf16"]))
    
    # Resume from checkpoint if provided
    start_epoch = 0
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        checkpoint_info = load_checkpoint(
            args.resume, model, optimizer, scaler, scheduler, device
        )
        start_epoch = checkpoint_info['epoch'] + 1
        logger.info(f"Resumed from epoch {start_epoch}")
    
    # Training loop
    logger.info("Starting training...")
    best_loss = float('inf')
    
    for epoch in range(start_epoch, args.num_epochs):
        # Train one epoch
        avg_loss = train_epoch(
            model=model,
            dataloader=dataloader,
            optimizer=optimizer,
            scaler=scaler,
            video_flow=video_flow,
            device=device,
            epoch=epoch,
            logger=logger,
            precision=args.precision,
            log_interval=args.log_interval,
            accumulation_steps=args.accumulation_steps
        )
        
        # Update scheduler
        if scheduler:
            scheduler.step()
        
        # Log epoch results
        logger.info(f"Epoch {epoch} completed. Average loss: {avg_loss:.6f}")
        
        if args.use_wandb:
            wandb.log({
                "epoch": epoch,
                "train_loss": avg_loss,
                "learning_rate": optimizer.param_groups[0]['lr']
            })
        
        # Save checkpoint
        is_best = avg_loss < best_loss
        if is_best:
            best_loss = avg_loss
        
        if (epoch + 1) % args.save_interval == 0 or is_best:
            checkpoint_path = save_checkpoint(
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                scheduler=scheduler,
                epoch=epoch,
                step=0,
                loss=avg_loss,
                config=vars(args),
                checkpoint_dir=output_dir / "checkpoints",
                is_best=is_best
            )
            logger.info(f"Checkpoint saved: {checkpoint_path}")
        
        # Generate samples
        if (epoch + 1) % args.sample_interval == 0:
            logger.info("Generating video samples...")
            model.eval()
            
            with torch.no_grad():
                # Get a batch for conditioning
                sample_batch = next(iter(dataloader))
                first_frames = sample_batch['first_frame'][:4].to(device)
                
                # Generate videos
                generated_videos = video_flow.sample(
                    model=model,
                    first_frame=first_frames,
                    num_frames=args.sequence_length,
                    sample_steps=50,
                    device=device
                )
                
                # Save samples
                sample_dir = output_dir / "samples"
                sample_dir.mkdir(exist_ok=True)
                sample_path = sample_dir / f"epoch_{epoch:04d}"
                save_video_samples(generated_videos, str(sample_path))
                
                logger.info(f"Samples saved to {sample_path}")
            
            model.train()
    
    logger.info("Training completed!")
    
    if args.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main() 