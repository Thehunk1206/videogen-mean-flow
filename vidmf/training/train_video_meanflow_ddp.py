#!/usr/bin/env python3
"""
Video MeanFlow Multi-GPU Training Script

Complete training pipeline for video generation using MeanFlow on DiT architecture.
Features:
- Multi-GPU training with DistributedDataParallel (DDP)
- Accelerate integration for easy multi-GPU setup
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
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import numpy as np
from tqdm import tqdm
import wandb

# Import accelerate for easier multi-GPU training
try:
    from accelerate import Accelerator, DistributedDataParallelKwargs
    from accelerate.logging import get_logger
    from accelerate.utils import set_seed, gather_object
    HAS_ACCELERATE = True
except ImportError:
    print("Warning: accelerate not found. Using manual DDP setup.")
    HAS_ACCELERATE = False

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


def setup_logging(log_dir: str, experiment_name: str, rank: int = 0) -> logging.Logger:
    """Setup comprehensive logging for multi-GPU training."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    if HAS_ACCELERATE:
        logger = get_logger(__name__, log_level="INFO")
    else:
        # Create logger only for rank 0 in manual DDP
        logger = logging.getLogger("video_meanflow")
        logger.setLevel(logging.INFO)
        
        # Clear existing handlers
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
        
        if rank == 0:  # Only setup handlers for main process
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


def setup_distributed():
    """Setup distributed training environment."""
    if not HAS_ACCELERATE:
        # Manual DDP setup
        if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
            rank = int(os.environ["RANK"])
            world_size = int(os.environ['WORLD_SIZE'])
            local_rank = int(os.environ['LOCAL_RANK'])
        else:
            print("Environment variables for distributed training not found.")
            rank, world_size, local_rank = 0, 1, 0
        
        if world_size > 1:
            dist.init_process_group(backend="nccl")
            torch.cuda.set_device(local_rank)
        
        return rank, world_size, local_rank
    else:
        # Accelerate handles this automatically
        return 0, 1, 0


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    epoch: int,
    step: int,
    loss: float,
    config: Dict[str, Any],
    checkpoint_dir: str,
    is_best: bool = False,
    accelerator: Optional[object] = None,
    rank: int = 0
):
    """Save training checkpoint (only on main process)."""
    if accelerator is not None:
        # Use accelerate's save method
        if accelerator.is_main_process:
            checkpoint_dir = Path(checkpoint_dir)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            
            checkpoint = {
                'epoch': epoch,
                'step': step,
                'loss': loss,
                'config': config
            }
            
            # Save model, optimizer, and scheduler
            unwrapped_model = accelerator.unwrap_model(model)
            checkpoint['model_state_dict'] = unwrapped_model.state_dict()
            
            # Save regular checkpoint
            checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch:04d}.pth"
            torch.save(checkpoint, checkpoint_path)
            
            # Save accelerate state
            accelerator.save_state(checkpoint_dir / f"accelerate_state_epoch_{epoch:04d}")
            
            # Save latest checkpoint
            latest_path = checkpoint_dir / "checkpoint_latest.pth"
            torch.save(checkpoint, latest_path)
            accelerator.save_state(checkpoint_dir / "accelerate_state_latest")
            
            # Save best checkpoint
            if is_best:
                best_path = checkpoint_dir / "checkpoint_best.pth"
                torch.save(checkpoint, best_path)
                accelerator.save_state(checkpoint_dir / "accelerate_state_best")
            
            return str(checkpoint_path)
    else:
        # Manual DDP checkpoint saving
        if rank == 0:
            checkpoint_dir = Path(checkpoint_dir)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            
            # Get the actual model from DDP wrapper
            model_state = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
            
            checkpoint = {
                'epoch': epoch,
                'step': step,
                'model_state_dict': model_state,
                'optimizer_state_dict': optimizer.state_dict(),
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
    
    return None


def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    accelerator: Optional[object] = None,
    device: str = "cuda"
) -> Dict[str, Any]:
    """Load training checkpoint."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    if accelerator is not None:
        # Use accelerate's load method
        accelerator_state_path = str(Path(checkpoint_path).parent / "accelerate_state_latest")
        if os.path.exists(accelerator_state_path):
            accelerator.load_state(accelerator_state_path)
        
        # Load additional checkpoint info
        checkpoint = torch.load(checkpoint_path, map_location=device)
        return {
            'epoch': checkpoint['epoch'],
            'step': checkpoint['step'],
            'loss': checkpoint['loss'],
            'config': checkpoint.get('config', {})
        }
    else:
        # Manual loading
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # Load model state (handle DDP wrapper)
        if hasattr(model, 'module'):
            model.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint['model_state_dict'])
        
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if scheduler and checkpoint.get('scheduler_state_dict'):
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        return {
            'epoch': checkpoint['epoch'],
            'step': checkpoint['step'],
            'loss': checkpoint['loss'],
            'config': checkpoint.get('config', {})
        }


def save_video_samples(videos: torch.Tensor, save_path: str, rank: int = 0):
    """Save video samples as a grid of frames (only on main process)."""
    if rank != 0 and not HAS_ACCELERATE:
        return  # Only save on main process for manual DDP
    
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
    video_flow: VideoMeanFlow,
    epoch: int,
    logger: logging.Logger,
    log_interval: int = 100,
    accelerator: Optional[object] = None,
    rank: int = 0
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    num_batches = len(dataloader)
    
    # Progress bar only on main process
    if (accelerator and accelerator.is_main_process) or (not accelerator and rank == 0):
        pbar = tqdm(
            enumerate(dataloader),
            total=num_batches,
            desc=f"Epoch {epoch}",
            ncols=120
        )
    else:
        pbar = enumerate(dataloader)
    
    for step, batch in pbar:
        with accelerator.accumulate(model) if accelerator else nullcontext():
            # Move data to device (accelerate handles this automatically)
            if accelerator:
                sequences = batch['sequence']  # Already on correct device
                first_frames = batch['first_frame']
            else:
                sequences = batch['sequence'].to(f'cuda:{rank}')
                first_frames = batch['first_frame'].to(f'cuda:{rank}')
            
            # Rearrange to (B, C, T, H, W)
            sequences = sequences.permute(0, 2, 1, 3, 4)
            
            # Forward pass
            loss, mse_val = video_flow.loss(model, sequences, first_frames)
            
            # Backward pass
            if accelerator:
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
        
        # Logging
        current_loss = loss.item()
        total_loss += current_loss
        
        # Log only on main process
        if ((accelerator and accelerator.is_main_process) or (not accelerator and rank == 0)) and step % log_interval == 0:
            lr = optimizer.param_groups[0]['lr']
            logger.info(
                f"Epoch {epoch}, Step {step}/{num_batches}, "
                f"Loss: {current_loss:.6f}, MSE: {mse_val.item():.6f}, "
                f"LR: {lr:.2e}"
            )
        
        # Update progress bar
        if hasattr(pbar, 'set_postfix'):
            pbar.set_postfix({
                'loss': f"{current_loss:.4f}",
                'mse': f"{mse_val.item():.4f}",
                'lr': f"{optimizer.param_groups[0]['lr']:.2e}"
            })
    
    avg_loss = total_loss / num_batches
    return avg_loss


class nullcontext:
    """Null context manager for when accelerate is not used."""
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description="Train Video MeanFlow with Multi-GPU Support")
    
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
                        help="Batch size per GPU")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--num_epochs", type=int, default=1000,
                        help="Number of training epochs")
    parser.add_argument("--precision", type=str, default="fp16", 
                        choices=["fp32", "fp16", "bf16"],
                        help="Training precision")
    parser.add_argument("--use_8bit_optimizer", action="store_true",
                        help="Use 8-bit optimizer")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1,
                        help="Gradient accumulation steps")
    
    # Multi-GPU arguments
    parser.add_argument("--use_accelerate", action="store_true",
                        help="Use accelerate for multi-GPU training")
    parser.add_argument("--find_unused_parameters", action="store_true",
                        help="Find unused parameters in DDP (slower but more stable)")
    
    # Logging and saving
    parser.add_argument("--experiment_name", type=str, default="video_meanflow_ddp",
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
    
    # Setup distributed training
    if args.use_accelerate and HAS_ACCELERATE:
        # Setup accelerate
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)
        accelerator = Accelerator(
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            mixed_precision=args.precision if args.precision != "fp32" else "no",
            kwargs_handlers=[ddp_kwargs]
        )
        
        # Set seed for reproducibility
        set_seed(args.seed)
        
        rank = accelerator.process_index
        world_size = accelerator.num_processes
        device = accelerator.device
        
        print(f"Using accelerate: Rank {rank}/{world_size}, Device: {device}")
    else:
        # Manual DDP setup
        rank, world_size, local_rank = setup_distributed()
        accelerator = None
        device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
        
        # Set random seed
        torch.manual_seed(args.seed + rank)
        np.random.seed(args.seed + rank)
        
        print(f"Using manual DDP: Rank {rank}/{world_size}, Device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir) / args.experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    logger = setup_logging(output_dir / "logs", args.experiment_name, rank)
    
    if (accelerator and accelerator.is_main_process) or (not accelerator and rank == 0):
        logger.info(f"Starting experiment: {args.experiment_name}")
        logger.info(f"World size: {world_size}, Rank: {rank}")
        logger.info(f"Arguments: {vars(args)}")
    
        # Initialize wandb if requested
        if args.use_wandb:
            wandb.init(
                project="video-meanflow-ddp",
                name=args.experiment_name,
                config=vars(args)
            )
    
    # Create dataset and dataloader
    if (accelerator and accelerator.is_main_process) or (not accelerator and rank == 0):
        logger.info("Creating dataset...")
    
    dataset = VideoDataset(
        video_dir=args.video_dir,
        sequence_length=args.sequence_length,
        frame_size=(args.frame_size, args.frame_size),
        frame_skip=args.frame_skip
    )
    
    if world_size > 1 and not accelerator:
        # Manual DDP sampler
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
        shuffle = False
    else:
        sampler = None
        shuffle = True
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=dataset.__class__.__dict__.get('collate_fn', None) or \
                   (lambda x: torch.utils.data.dataloader.default_collate(x))
    )
    
    if (accelerator and accelerator.is_main_process) or (not accelerator and rank == 0):
        logger.info(f"Dataset created with {len(dataloader)} batches per epoch")
    
    # Create model
    if (accelerator and accelerator.is_main_process) or (not accelerator and rank == 0):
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
    )
    
    if (accelerator and accelerator.is_main_process) or (not accelerator and rank == 0):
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
    
    # Setup model for distributed training
    if accelerator:
        # Use accelerate
        model, optimizer, dataloader, scheduler = accelerator.prepare(
            model, optimizer, dataloader, scheduler
        )
    else:
        # Manual DDP setup
        model = model.to(device)
        if world_size > 1:
            model = DDP(
                model, 
                device_ids=[local_rank],
                find_unused_parameters=args.find_unused_parameters
            )
    
    # Resume from checkpoint if provided
    start_epoch = 0
    if args.resume:
        if (accelerator and accelerator.is_main_process) or (not accelerator and rank == 0):
            logger.info(f"Resuming from checkpoint: {args.resume}")
        
        checkpoint_info = load_checkpoint(
            args.resume, model, optimizer, scheduler, accelerator, device
        )
        start_epoch = checkpoint_info['epoch'] + 1
        
        if (accelerator and accelerator.is_main_process) or (not accelerator and rank == 0):
            logger.info(f"Resumed from epoch {start_epoch}")
    
    # Training loop
    if (accelerator and accelerator.is_main_process) or (not accelerator and rank == 0):
        logger.info("Starting training...")
    
    best_loss = float('inf')
    
    for epoch in range(start_epoch, args.num_epochs):
        # Set epoch for distributed sampler
        if sampler is not None:
            sampler.set_epoch(epoch)
        
        # Train one epoch
        avg_loss = train_epoch(
            model=model,
            dataloader=dataloader,
            optimizer=optimizer,
            video_flow=video_flow,
            epoch=epoch,
            logger=logger,
            log_interval=args.log_interval,
            accelerator=accelerator,
            rank=rank
        )
        
        # Update scheduler
        if scheduler:
            scheduler.step()
        
        # Gather loss from all processes
        if accelerator:
            avg_loss = accelerator.gather(torch.tensor(avg_loss).to(device)).mean().item()
        elif world_size > 1:
            loss_tensor = torch.tensor(avg_loss).to(device)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
            avg_loss = loss_tensor.item() / world_size
        
        # Log epoch results (main process only)
        if (accelerator and accelerator.is_main_process) or (not accelerator and rank == 0):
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
                scheduler=scheduler,
                epoch=epoch,
                step=0,
                loss=avg_loss,
                config=vars(args),
                checkpoint_dir=output_dir / "checkpoints",
                is_best=is_best,
                accelerator=accelerator,
                rank=rank
            )
            
            if checkpoint_path and ((accelerator and accelerator.is_main_process) or (not accelerator and rank == 0)):
                logger.info(f"Checkpoint saved: {checkpoint_path}")
        
        # Generate samples (main process only)
        if (epoch + 1) % args.sample_interval == 0:
            if (accelerator and accelerator.is_main_process) or (not accelerator and rank == 0):
                logger.info("Generating video samples...")
                
                model.eval()
                with torch.no_grad():
                    # Get a batch for conditioning
                    sample_batch = next(iter(dataloader))
                    first_frames = sample_batch['first_frame'][:4]
                    
                    if accelerator:
                        first_frames = first_frames.to(device)
                    else:
                        first_frames = first_frames.to(device)
                    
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
                    save_video_samples(generated_videos, str(sample_path), rank)
                    
                    logger.info(f"Samples saved to {sample_path}")
                
                model.train()
            
            # Synchronize all processes
            if accelerator:
                accelerator.wait_for_everyone()
            elif world_size > 1:
                dist.barrier()
    
    if (accelerator and accelerator.is_main_process) or (not accelerator and rank == 0):
        logger.info("Training completed!")
        
        if args.use_wandb:
            wandb.finish()
    
    # Clean up distributed training
    if world_size > 1 and not accelerator:
        dist.destroy_process_group()


if __name__ == "__main__":
    main() 