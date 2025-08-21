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
import numpy as np
from tqdm import tqdm

from vidmf.data.video_dataset import VideoDataset, collate_fn
from vidmf.models.video_dit import VideoDiT
from vidmf.models.video_meanflow import VideoMeanFlow


# Import accelerate - required for this script
try:
    from accelerate import Accelerator, DistributedDataParallelKwargs
    from accelerate.logging import get_logger
    from accelerate.utils import set_seed
except ImportError:
    raise ImportError("accelerate is required. Install with: pip install accelerate")

# Try to import bitsandbytes for 8-bit optimization
try:
    import bitsandbytes as bnb
    HAS_BITSANDBYTES = True
except ImportError:
    print("Warning: bitsandbytes not found. Falling back to regular AdamW.")
    HAS_BITSANDBYTES = False

try:
    from safetensors.torch import save_file, load_file
    HAS_SAFETENSORS = True
except ImportError:
    print("Warning: safetensors not found. Falling back to torch.save")
    HAS_SAFETENSORS = False

warnings.filterwarnings("ignore", category=UserWarning)



def setup_logging(accelerator: Accelerator, log_dir: str, experiment_name: str) -> logging.Logger:
    """Setup logging with accelerate."""
    if accelerator.is_main_process:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
    
    # Use accelerate's logger
    logger = get_logger(__name__, log_level="INFO")
    
    if accelerator.is_main_process:
        # Additional file logging for main process
        log_file = Path(log_dir) / f"{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        
        # Get the root logger and add our handler
        root_logger = logging.getLogger()
        root_logger.addHandler(file_handler)
    
    return logger


def save_checkpoint(
    accelerator: Accelerator,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    epoch: int,
    step: int,
    loss: float,
    config: Dict[str, Any],
    checkpoint_dir: str,
    is_best: bool = False
):
    """Save training checkpoint using accelerate with safetensors."""
    if accelerator.is_main_process:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Save accelerate state (handles model, optimizer, scheduler automatically)
        accelerator_state_dir = checkpoint_dir / f"accelerate_state_epoch_{epoch:04d}"
        accelerator.save_state(accelerator_state_dir)
        
        # Save model separately in safetensors format
        if HAS_SAFETENSORS:
            model_state = accelerator.unwrap_model(model).state_dict()
            model_path = checkpoint_dir / f"model_epoch_{epoch:04d}.safetensors"
            save_file(model_state, model_path)
        
        # Save additional info
        checkpoint = {
            'epoch': epoch,
            'step': step,
            'loss': loss,
            'config': config
        }
        
        # Save checkpoint info
        checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch:04d}.json"
        import json
        with open(checkpoint_path, 'w') as f:
            json.dump(checkpoint, f, indent=2)
        
        # Save latest
        latest_accelerate_dir = checkpoint_dir / "accelerate_state_latest"
        accelerator.save_state(latest_accelerate_dir)
        latest_path = checkpoint_dir / "checkpoint_latest.json"
        with open(latest_path, 'w') as f:
            json.dump(checkpoint, f, indent=2)
        
        # Save latest model in safetensors
        if HAS_SAFETENSORS:
            latest_model_path = checkpoint_dir / "model_latest.safetensors"
            save_file(model_state, latest_model_path)
        
        # Save best if needed
        if is_best:
            best_accelerate_dir = checkpoint_dir / "accelerate_state_best"
            accelerator.save_state(best_accelerate_dir)
            best_path = checkpoint_dir / "checkpoint_best.json"
            with open(best_path, 'w') as f:
                json.dump(checkpoint, f, indent=2)
            
            # Save best model in safetensors
            if HAS_SAFETENSORS:
                best_model_path = checkpoint_dir / "model_best.safetensors"
                save_file(model_state, best_model_path)
        
        return str(checkpoint_path)
    return None


def load_checkpoint(
    accelerator: Accelerator,
    checkpoint_dir: str,
    checkpoint_name: str = "latest"
) -> Dict[str, Any]:
    """Load training checkpoint using accelerate with safetensors."""
    checkpoint_dir = Path(checkpoint_dir)
    
    # Load accelerate state (this handles optimizer, scheduler, etc.)
    accelerate_state_dir = checkpoint_dir / f"accelerate_state_{checkpoint_name}"
    if accelerate_state_dir.exists():
        accelerator.load_state(accelerate_state_dir)
    else:
        raise FileNotFoundError(f"Accelerate state not found: {accelerate_state_dir}")
    
    # Optionally load model separately from safetensors (for inference or manual loading)
    model_path = checkpoint_dir / f"model_{checkpoint_name}.safetensors"
    if HAS_SAFETENSORS and model_path.exists():
        # Note: In training, accelerate.load_state already loads the model
        # This is mainly for reference or manual model loading
        pass
    
    # Load additional info
    checkpoint_path = checkpoint_dir / f"checkpoint_{checkpoint_name}.json"
    if checkpoint_path.exists():
        import json
        with open(checkpoint_path, 'r') as f:
            checkpoint = json.load(f)
        return checkpoint
    else:
        # Return default values if no checkpoint info found
        return {'epoch': 0, 'step': 0, 'loss': float('inf'), 'config': {}}


def load_model_from_safetensors(
    model: nn.Module,
    checkpoint_dir: str,
    checkpoint_name: str = "best"
) -> nn.Module:
    """Load only the model weights from safetensors (useful for inference)."""
    if not HAS_SAFETENSORS:
        raise ImportError("safetensors required for this function")
    
    checkpoint_dir = Path(checkpoint_dir)
    model_path = checkpoint_dir / f"model_{checkpoint_name}.safetensors"
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model safetensors not found: {model_path}")
    
    # Load state dict from safetensors
    state_dict = load_file(model_path)
    model.load_state_dict(state_dict)
    
    return model


def save_video_samples(
    accelerator: Accelerator,
    videos: torch.Tensor, 
    save_path: str
):
    """Save video samples as a grid of frames (main process only)."""
    if not accelerator.is_main_process:
        return
    
    import torchvision.utils as vutils
    from torchvision.utils import save_image
    import imageio
    
    # Gather videos from all processes
    videos = accelerator.gather(videos)
    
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
    accelerator: Accelerator,
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    video_flow: VideoMeanFlow,
    epoch: int,
    logger: logging.Logger,
    log_interval: int = 100
) -> float:
    """Train for one epoch using accelerate."""
    model.train()
    total_loss = 0.0
    num_batches = len(dataloader)
    
    # Progress bar only on main process
    if accelerator.is_main_process:
        pbar = tqdm(
            enumerate(dataloader),
            total=num_batches,
            desc=f"Epoch {epoch}",
            ncols=120
        )
    else:
        pbar = enumerate(dataloader)
    
    for step, batch in pbar:
        with accelerator.accumulate(model):
            # Data is already on correct device thanks to accelerate
            videos = batch['frames']  # (B, C, T, H, W)
            first_frames = batch.get('first_frames', None)  # (B, C, H, W) - optional
            
            # Forward pass
            loss, mse_val = video_flow.loss(model, videos, first_frames)
            
            # Backward pass
            accelerator.backward(loss)
            
            # Gradient clipping and optimization
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            optimizer.zero_grad()
        
        # Logging
        current_loss = loss.item()
        total_loss += current_loss
        
        # Log only on main process
        if accelerator.is_main_process and step % log_interval == 0:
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


def main():
    parser = argparse.ArgumentParser(description="Train Video MeanFlow with Accelerate")
    
    # Data arguments
    parser.add_argument("--video_dir", type=str, required=True,
                        help="Directory containing training videos")
    parser.add_argument("--sequence_length", type=int, default=16,
                        help="Number of frames per sequence")
    parser.add_argument("--frame_size", type=int, default=64,
                        help="Frame size (height and width)")
    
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
    
    # Appearance conditioning (NEW)
    parser.add_argument("--use_appearance_conditioning", action="store_true",
                        help="Enable appearance frame conditioning for face consistency")
    
    # MeanFlow arguments (NEW section)
    parser.add_argument("--use_first_frame_conditioning", action="store_true",
                        help="Enable first frame conditioning in MeanFlow")
    parser.add_argument("--cfg_scale", type=float, default=2.0,
                        help="Classifier-free guidance scale")
    
    # Add improved CFG arguments:
    parser.add_argument("--cfg_omega", type=float, default=0.5,
                        help="CFG omega weight for sample conditional v_t")
    parser.add_argument("--cfg_kappa", type=float, default=0.3, 
                        help="CFG kappa weight for conditional output")
    parser.add_argument("--cfg_drop_prob", type=float, default=0.1,
                        help="Probability of dropping conditioning in CFG training")
    parser.add_argument("--use_improved_cfg", action="store_true",
                        help="Enable improved CFG training from MeanFlow paper")
    
    # Time sampling arguments
    parser.add_argument("--time_sampler", type=str, default="logit_normal", 
                        choices=["uniform", "logit_normal"],
                        help="Time sampling method")
    parser.add_argument("--time_mu", type=float, default=-0.4,
                        help="Mean for logit normal time distribution")
    parser.add_argument("--time_sigma", type=float, default=1.0,
                        help="Standard deviation for logit normal time distribution")
    parser.add_argument("--ratio_r_not_equal_t", type=float, default=0.5,
                        help="Proportion of samples where r != t")
    
    # Logging and saving
    parser.add_argument("--experiment_name", type=str, default="video_meanflow_accelerate",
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
                        help="Path to checkpoint directory to resume from")
    
    # Miscellaneous
    parser.add_argument("--num_workers", type=int, default=4,
                        help="Number of dataloader workers")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--use_wandb", action="store_true",
                        help="Use Weights & Biases logging")
    
    args = parser.parse_args()
    
    # Setup accelerate
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.precision if args.precision != "fp32" else "no",
        kwargs_handlers=[ddp_kwargs],
        log_with="wandb" if args.use_wandb else None,
        project_dir=args.output_dir
    )
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    # Create output directory
    output_dir = Path(args.output_dir) / args.experiment_name
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    logger = setup_logging(accelerator, output_dir / "logs", args.experiment_name)
    
    if accelerator.is_main_process:
        logger.info(f"Starting experiment: {args.experiment_name}")
        logger.info(f"World size: {accelerator.num_processes}")
        logger.info(f"Arguments: {vars(args)}")
    
        # Initialize wandb if requested
        if args.use_wandb:
            accelerator.init_trackers(
                project_name="video-meanflow-accelerate",
                config=vars(args)
            )
    
    # Create dataset and dataloader
    if accelerator.is_main_process:
        logger.info("Creating dataset...")
    
    dataset = VideoDataset(
        video_dir=args.video_dir,
        num_frames=args.sequence_length,
        frame_size=(args.frame_size, args.frame_size),
        return_first_frame=True,  # Always return first frame for potential conditioning
        augment=True
    )
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_fn
    )
    
    if accelerator.is_main_process:
        logger.info(f"Dataset created with {len(dataloader)} batches per epoch")
    
    # Create model
    if accelerator.is_main_process:
        logger.info("Creating model...")
    
    model = VideoDiT(
        patch_size=args.patch_size,
        temporal_patch_size=args.temporal_patch_size,
        in_channels=3,
        hidden_size=args.hidden_size,
        depth=args.depth,
        num_heads=args.num_heads,
        mlp_ratio=4.0,
        learn_sigma=False,
        use_appearance_conditioning=args.use_appearance_conditioning  # NEW
    )
    
    if accelerator.is_main_process:
        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Model created with {num_params:,} trainable parameters")
        if args.use_appearance_conditioning:
            logger.info("✓ Appearance frame conditioning ENABLED")
        else:
            logger.info("✗ Appearance frame conditioning DISABLED")
    
    # Create MeanFlow
    video_flow = VideoMeanFlow(
        normalizer=["minmax", None, None],
        time_sampler=args.time_sampler,
        time_mu=args.time_mu,
        time_sigma=args.time_sigma,
        ratio_r_not_equal_t=args.ratio_r_not_equal_t,
        use_first_frame_conditioning=args.use_first_frame_conditioning,
        cfg_omega=args.cfg_omega,
        cfg_kappa=args.cfg_kappa,
        cfg_drop_prob=args.cfg_drop_prob,
        use_improved_cfg=args.use_improved_cfg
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
    
    # Prepare everything with accelerate
    model, optimizer, dataloader, scheduler = accelerator.prepare(
        model, optimizer, dataloader, scheduler
    )
    
    # Resume from checkpoint if provided
    start_epoch = 0
    if args.resume:
        if accelerator.is_main_process:
            logger.info(f"Resuming from checkpoint: {args.resume}")
        
        checkpoint_info = load_checkpoint(accelerator, args.resume)
        start_epoch = checkpoint_info['epoch'] + 1
        
        if accelerator.is_main_process:
            logger.info(f"Resumed from epoch {start_epoch}")
    
    # Training loop
    if accelerator.is_main_process:
        logger.info("Starting training...")
    
    best_loss = float('inf')
    
    for epoch in range(start_epoch, args.num_epochs):
        # Train one epoch
        avg_loss = train_epoch(
            accelerator=accelerator,
            model=model,
            dataloader=dataloader,
            optimizer=optimizer,
            video_flow=video_flow,
            epoch=epoch,
            logger=logger,
            log_interval=args.log_interval
        )
        
        # Update scheduler
        scheduler.step()
        
        # Gather loss from all processes
        avg_loss = accelerator.gather(torch.tensor(avg_loss).to(accelerator.device)).mean().item()
        
        # Log epoch results (main process only)
        if accelerator.is_main_process:
            logger.info(f"Epoch {epoch} completed. Average loss: {avg_loss:.6f}")
            
            if args.use_wandb:
                accelerator.log({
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
                accelerator=accelerator,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                step=0,
                loss=avg_loss,
                config=vars(args),
                checkpoint_dir=output_dir / "checkpoints",
                is_best=is_best
            )
            
            if checkpoint_path and accelerator.is_main_process:
                logger.info(f"Checkpoint saved: {checkpoint_path}")
        
        # Generate samples (main process only)
        if (epoch + 1) % args.sample_interval == 0:
            if accelerator.is_main_process:
                logger.info("Generating video samples...")
            
            model.eval()
            with torch.no_grad():
                # Get a batch for conditioning
                sample_batch = next(iter(dataloader))
                first_frames = sample_batch['first_frames'][:4]
                
                # Generate videos
                generated_videos = video_flow.sample(
                    model=model,
                    first_frame=first_frames,
                    num_frames=args.sequence_length,
                    sample_steps=10,
                    device=accelerator.device
                )
                
                # Save samples
                if accelerator.is_main_process:
                    sample_dir = output_dir / "samples"
                    sample_dir.mkdir(exist_ok=True)
                    sample_path = sample_dir / f"epoch_{epoch:04d}"
                    save_video_samples(accelerator, generated_videos, str(sample_path))
                    logger.info(f"Samples saved to {sample_path}")
            
            model.train()
            
            # Synchronize all processes
            accelerator.wait_for_everyone()
    
    if accelerator.is_main_process:
        logger.info("Training completed!")
        
        if args.use_wandb:
            accelerator.end_training()


if __name__ == "__main__":
    main()