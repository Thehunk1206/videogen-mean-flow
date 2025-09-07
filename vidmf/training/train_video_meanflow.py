"""
Video MeanFlow Training Script with Accelerate
Efficient, modular, and configurable training pipeline.
"""

import warnings
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional
from torch.optim import Optimizer
from torch.utils.data import DataLoader
import yaml

import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm

# Core imports
from vidmf.data.video_dataset import VideoDataset, collate_fn
from vidmf.models.video_dit import VideoDiT
from vidmf.models.video_meanflow import VideoMeanFlow
from vidmf.config.config_classes import VideoMeanFlowConfig

# Training utilities
from vidmf.utils.ema import EMAModel
from vidmf.utils.optimizer import create_optimizer
from vidmf.utils.scheduler import create_scheduler
from vidmf.utils.checkpoint import CheckpointManager
from vidmf.utils.logger import setup_logger
from vidmf.utils.sampler import VideoSampler

# Accelerate
try:
    from accelerate import Accelerator, DistributedDataParallelKwargs
    from accelerate.utils import set_seed
except ImportError:
    raise ImportError("accelerate is required. Install with: pip install accelerate")

warnings.filterwarnings("ignore", category=UserWarning)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


class VideoMeanFlowTrainer:
    """Main trainer class for Video MeanFlow."""

    def __init__(self, config: VideoMeanFlowConfig):
        """Initialize trainer with typed config."""
        self.config = config
        self.setup_accelerator()
        self.setup_logging()
        self.setup_directories()

    def setup_accelerator(self):
        """Setup accelerate for distributed training."""
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False, broadcast_buffers=False)

        mixed_precision = self.config.training.mixed_precision
        if mixed_precision == "no":
            mixed_precision = None

        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.config.training.gradient_accumulation_steps,
            mixed_precision=mixed_precision,
            kwargs_handlers=[ddp_kwargs],
        )

        # Set seed
        set_seed(self.config.experiment.seed)

    def setup_logging(self):
        """Setup logging."""
        self.logger = setup_logger(
            name="video_meanflow_trainer",
            log_dir=Path(self.config.experiment.output_dir) / "logs",
            accelerator=self.accelerator,
        )

        if self.accelerator.is_main_process:
            self._log_experiment_info()

    def _log_experiment_info(self):
        """Log detailed experiment information."""
        self.logger.info("=" * 80)
        self.logger.info("🚀 VIDEO MEANFLOW TRAINING STARTED")
        self.logger.info("=" * 80)

        # Experiment info
        self.logger.info(f"📋 Experiment: {self.config.experiment.name}")
        self.logger.info(f"📁 Output dir: {self.config.experiment.output_dir}")
        self.logger.info(f"🎲 Seed: {self.config.experiment.seed}")
        self.logger.info(f"🌐 World size: {self.accelerator.num_processes}")
        self.logger.info(f"🔧 Mixed precision: {self.config.training.mixed_precision}")

        # Data configuration
        self.logger.info("\n📊 DATA CONFIGURATION:")
        self.logger.info(f"  Video directory: {self.config.data.video_dir}")
        self.logger.info(
            f"  Sequence length: {self.config.data.sequence_length} frames"
        )
        self.logger.info(
            f"  Frame size: {self.config.data.frame_size}x{self.config.data.frame_size}"
        )
        self.logger.info(f"  Augmentation: {self.config.data.augment}")
        self.logger.info(f"  Workers: {self.config.data.num_workers}")

        # Model configuration
        self.logger.info("\n🏗️ MODEL CONFIGURATION:")
        self.logger.info(f"  Patch size: {self.config.model.patch_size}")
        self.logger.info(
            f"  Temporal patch size: {self.config.model.temporal_patch_size}"
        )
        self.logger.info(f"  Hidden size: {self.config.model.hidden_size}")
        self.logger.info(f"  Depth: {self.config.model.depth} layers")
        self.logger.info(f"  Num heads: {self.config.model.num_heads}")
        self.logger.info(f"  MLP ratio: {self.config.model.mlp_ratio}")
        self.logger.info(
            f"  Appearance conditioning: {self.config.model.use_appearance_conditioning}"
        )

        # Training configuration
        self.logger.info("\n🎯 TRAINING CONFIGURATION:")
        self.logger.info(f"  Epochs: {self.config.training.num_epochs}")
        self.logger.info(f"  Batch size: {self.config.training.batch_size}")
        self.logger.info(f"  Learning rate: {self.config.training.learning_rate}")
        self.logger.info(f"  Optimizer: {self.config.training.optimizer_type}")
        self.logger.info(f"  Weight decay: {self.config.training.weight_decay}")
        self.logger.info(f"  Gradient clipping: {self.config.training.max_grad_norm}")
        self.logger.info(
            f"  Gradient accumulation: {self.config.training.gradient_accumulation_steps}"
        )
        self.logger.info(
            f"  Gradient checkpointing: {self.config.training.gradient_checkpointing}"
        )

        # MeanFlow configuration
        self.logger.info("\n🌊 MEANFLOW CONFIGURATION:")
        self.logger.info(f"  Normalizer: {self.config.meanflow.normalizer}")
        self.logger.info(f"  Time sampler: {self.config.meanflow.time_sampler}")
        self.logger.info(f"  CFG enabled: {self.config.meanflow.use_improved_cfg}")
        if self.config.meanflow.use_improved_cfg:
            self.logger.info(f"  CFG drop prob: {self.config.meanflow.cfg_drop_prob}")
            self.logger.info(f"  CFG omega: {self.config.meanflow.cfg_omega}")
            self.logger.info(f"  CFG kappa: {self.config.meanflow.cfg_kappa}")

        # EMA configuration
        if self.config.ema.enabled:
            self.logger.info("\n📈 EMA CONFIGURATION:")
            self.logger.info(f"  EMA decay: {self.config.ema.decay}")
            self.logger.info(f"  Update every: {self.config.ema.update_every} steps")

        # Sampling configuration
        self.logger.info("\n🎬 SAMPLING CONFIGURATION:")
        self.logger.info(f"  Num samples: {self.config.sampling.num_samples}")
        self.logger.info(f"  Sample steps: {self.config.sampling.sample_steps}")
        self.logger.info(f"  CFG scale: {self.config.sampling.cfg_scale}")
        self.logger.info(f"  Save format: {self.config.sampling.save_format}")
        self.logger.info(f"  FPS: {self.config.sampling.fps}")

        self.logger.info("=" * 80)

    def setup_directories(self):
        """Create necessary directories."""
        # Create exp_dir for all processes (but only mkdir on main process)
        self.exp_dir = (
            Path(self.config.experiment.output_dir) / self.config.experiment.name
        )

        if self.accelerator.is_main_process:
            self.exp_dir.mkdir(parents=True, exist_ok=True)

            # Create subdirectories
            (self.exp_dir / "checkpoints").mkdir(exist_ok=True)
            (self.exp_dir / "samples").mkdir(exist_ok=True)
            (self.exp_dir / "logs").mkdir(exist_ok=True)

            # Save config to experiment directory
            config_path = self.exp_dir / "config.yaml"
            with open(config_path, "w") as f:
                yaml.dump(self.config.to_dict(), f, default_flow_style=False, indent=2)
            self.logger.info(f"💾 Config saved to: {config_path}")

    def create_dataset(self):
        """Create dataset and dataloader."""
        self.logger.info("\n📚 CREATING DATASET...")

        dataset = VideoDataset(
            video_dir=self.config.data.video_dir,
            num_frames=self.config.data.sequence_length,
            frame_size=(self.config.data.frame_size, self.config.data.frame_size),
            return_first_frame=self.config.model.use_appearance_conditioning,
            augment=self.config.data.augment,
            horizontal_flip_prob=self.config.data.horizontal_flip_prob,
            validate_videos=self.config.data.validate_videos,
            cache_file=self.config.data.cache_file,
            max_stride=self.config.data.max_stride,
        )

        # Main training dataloader (will be prepared by accelerate)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.config.training.batch_size,
            shuffle=True,
            num_workers=self.config.data.num_workers,
            pin_memory=self.config.data.pin_memory,
            drop_last=True,
            collate_fn=collate_fn,
        )

        # Separate sampling dataloader (NOT prepared by accelerate)
        self.sampling_dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.config.sampling.num_samples,  # Use sampling batch size
            shuffle=False,  # Don't shuffle for consistent sampling
            num_workers=0,   # Single worker to avoid multiprocessing issues
            pin_memory=False,
            drop_last=False,
            collate_fn=collate_fn,
        )

        # Detailed dataset logging
        self.logger.info(f"✅ Dataset created successfully!")
        self.logger.info(f"  📹 Total videos: {len(dataset)}")
        self.logger.info(f"  📦 Batches per epoch: {len(dataloader)}")
        self.logger.info(f"  🎯 Samples per epoch: {len(dataset)}")
        self.logger.info(
            f"  ⚡ Estimated steps per epoch: {len(dataloader) // self.config.training.gradient_accumulation_steps}"
        )

        return dataloader

    def create_model(self):
        """Create model."""
        self.logger.info("\n🏗️ CREATING MODEL...")

        model = VideoDiT(
            patch_size=self.config.model.patch_size,
            temporal_patch_size=self.config.model.temporal_patch_size,
            in_channels=self.config.model.in_channels,
            hidden_size=self.config.model.hidden_size,
            depth=self.config.model.depth,
            num_heads=self.config.model.num_heads,
            mlp_ratio=self.config.model.mlp_ratio,
            learn_sigma=self.config.model.learn_sigma,
            use_appearance_conditioning=self.config.model.use_appearance_conditioning,
            zero_reference_temporal=self.config.model.use_appearance_conditioning,
        )

        # Enable gradient checkpointing if requested
        if self.config.training.gradient_checkpointing:
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable()
                self.logger.info("✅ Gradient checkpointing enabled")

        # Detailed model logging
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        model_size_mb = total_params * 4 / (1024**2)  # Assuming FP32

        self.logger.info(f"✅ Model created successfully!")
        self.logger.info(f"  📊 Total parameters: {total_params:,}")
        self.logger.info(f"  🎯 Trainable parameters: {trainable_params:,}")
        self.logger.info(f"  💾 Model size: {model_size_mb:.1f} MB (FP32)")
        self.logger.info(f"  🧠 Hidden dimension: {self.config.model.hidden_size}")
        self.logger.info(f"  🔢 Number of layers: {self.config.model.depth}")
        self.logger.info(f"  👁️ Attention heads: {self.config.model.num_heads}")
        self.logger.info(
            f"  📐 Head dimension: {self.config.model.hidden_size // self.config.model.num_heads}"
        )

        return model

    def create_meanflow(self):
        """Create MeanFlow."""
        self.logger.info("\n🌊 CREATING MEANFLOW...")

        cfg = self.config.meanflow

        video_flow = VideoMeanFlow(
            normalizer=cfg.normalizer,
            time_sampler=cfg.time_sampler,
            time_mu=cfg.time_mu,
            time_sigma=cfg.time_sigma,
            ratio_r_not_equal_t=cfg.ratio_r_not_equal_t,
            cfg_omega=cfg.cfg_omega,
            cfg_kappa=cfg.cfg_kappa,
            cfg_drop_prob=cfg.cfg_drop_prob,
            use_improved_cfg=cfg.use_improved_cfg,
        )

        self.logger.info(f"✅ MeanFlow created successfully!")
        self.logger.info(f"  📏 Normalizer: {cfg.normalizer}")
        self.logger.info(f"  ⏰ Time sampler: {cfg.time_sampler}")
        self.logger.info(f"  🎛️ CFG training: {cfg.use_improved_cfg}")

        return video_flow

    def generate_samples(self, epoch: int, step: int = 0):
        """Generate video samples with proper EMA/model handling."""
        try:
            # Determine which model to use and store the choice
            using_ema = self.config.ema.enabled and self.ema is not None
            
            if using_ema:
                # Use EMA model (already unwrapped, no need to unwrap)
                model = self.ema.averaged_model
                model.eval()  # EMA model should be in eval mode
                self.logger.info("🔄 Using EMA model for sampling")
            else:
                # Use current training model (unwrap for sampling)
                model = self.accelerator.unwrap_model(self.model)
                model.eval()
                self.logger.info("🔄 Using current training model for sampling")

            with torch.no_grad():
                # Get sample batch from separate sampling dataloader
                sample_batch = next(iter(self.sampling_dataloader))

                # Only use conditioning if model supports it
                use_conditioning = self.config.model.use_appearance_conditioning
                if use_conditioning and "first_frames" in sample_batch:
                    conditioning_frames = sample_batch["first_frames"][
                        : self.config.sampling.num_samples
                    ]
                else:
                    conditioning_frames = None

                # Generate videos
                sampler = VideoSampler(
                    model=model,
                    video_flow=self.video_flow,
                    device=self.accelerator.device,
                    config=(
                        self.config.sampling.to_dict()
                        if hasattr(self.config.sampling, "to_dict")
                        else self.config.sampling.__dict__
                    ),
                )

                generated_videos = sampler.sample(
                    conditioning_frames=conditioning_frames,
                    num_frames=self.config.data.sequence_length,
                    height=self.config.data.frame_size,
                    width=self.config.data.frame_size,
                    num_samples=self.config.sampling.num_samples,
                    batch_size=self.config.sampling.batch_size,
                    sample_steps=self.config.sampling.sample_steps,
                    cfg_scale=self.config.sampling.cfg_scale,
                )

                # Save samples
                sample_path = self.exp_dir / "samples" / f"epoch_{epoch:04d}_step_{step:07d}"
                sampler.save_samples(
                    generated_videos,
                    sample_path,
                    fps=self.config.sampling.fps,
                    save_format=self.config.sampling.save_format,
                )
                self.logger.info(f"✅ Samples saved to {sample_path}")

            # CRITICAL: Only put the training model back to train mode
            if not using_ema:
                # Put the WRAPPED training model back to train mode
                self.model.train()  # This is the wrapped model!
                self.logger.info("🔄 Training model set back to train mode")
            else:
                # EMA model should remain in eval mode, but ensure training model is in train mode
                self.model.train()  # Keep the training model in train mode
                self.logger.info("🔄 EMA used for sampling, training model remains in train mode")
                
        except Exception as e:
            self.logger.error(f"❌ Error during sampling: {e}")
            import traceback
            self.logger.error(f"Traceback: {traceback.format_exc()}")
            
            # Ensure training model is in train mode even if sampling fails
            self.model.train()

    def resume_training(
        self, 
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler,
        ema: Optional[Any] = None
    ) -> int:
        """
        Attempt to resume training from checkpoint.
        
        Args:
            model: Model to load weights into
            optimizer: Optimizer to load state into
            scheduler: Scheduler to load state into  
            ema: EMA model to load weights into (optional)
        
        Returns:
            Starting global step (0 if no resume)
        """
        resume_path = getattr(self.config.experiment, 'resume_from', None)
        auto_resume = getattr(self.config.experiment, 'auto_resume', True)
        
        # Determine what to resume from
        if resume_path:
            self.logger.info(f"🔄 Attempting to resume from: {resume_path}")
            metadata = self.checkpoint_manager.load_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                ema=ema,
                checkpoint_path=resume_path
            )
        elif auto_resume and self.checkpoint_manager.has_checkpoint():
            self.logger.info("🔄 Auto-resuming from latest checkpoint...")
            metadata = self.checkpoint_manager.load_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                ema=ema,
                checkpoint_path="latest"
            )
        else:
            self.logger.info("🆕 Starting fresh training (no resume)")
            return 0
            
        if metadata:
            global_step = metadata.get('steps', 0)
            loss = metadata.get('loss', 'unknown')
            self.logger.info(f"✅ Resumed training from step {global_step} (loss: {loss})")
            return global_step
        else:
            self.logger.warning("⚠️ Failed to load checkpoint, starting fresh")
            return 0

    def train(self):
        """Main training loop."""
        # Create components
        dataloader = self.create_dataset()
        model = self.create_model()
        video_flow = self.create_meanflow()

        # Create optimizer and scheduler
        self.logger.info("\n⚙️ CREATING OPTIMIZER & SCHEDULER...")
        optimizer = create_optimizer(model, self.config.training.__dict__)
        scheduler = create_scheduler(
            optimizer, self.config.training.__dict__, len(dataloader)
        )

        # Setup EMA
        ema = None
        if self.config.ema.enabled:
            self.logger.info("\n📈 SETTING UP EMA...")
            ema = EMAModel(
                model=model, decay=self.config.ema.decay, device=self.accelerator.device
            )

        # Setup checkpoint manager
        self.logger.info("\n💾 SETTING UP CHECKPOINTS...")
        self.checkpoint_manager = CheckpointManager(
            exp_dir=self.exp_dir,
            keep_last_n=self.config.logging.keep_last_n_checkpoints,
            accelerator=self.accelerator,
        )

        # Prepare with accelerate
        self.logger.info("\n🚀 PREPARING WITH ACCELERATE...")
        model, optimizer, dataloader, scheduler = self.accelerator.prepare(
            model, optimizer, dataloader, scheduler
        )
        self.logger.info("✅ All components prepared with Accelerate")

        # 🔄 RESUME AFTER ACCELERATE PREPARE
        self.logger.info("\n🔄 CHECKING FOR RESUME...")
        
        if self.accelerator.is_main_process:
            global_step = self.resume_training(
                model=model,
                optimizer=optimizer, 
                scheduler=scheduler,
                ema=ema
            )
            global_step = global_step + 1
        else:
            global_step = 0

        # Synchronize all processes
        if self.accelerator.num_processes > 1:
            import torch.distributed as dist
            step_tensor = torch.tensor([global_step], dtype=torch.long, device=self.accelerator.device)
            dist.broadcast(step_tensor, src=0)
            global_step = step_tensor.item()

        # Store components...
        self.model: VideoDiT = model
        self.optimizer: Optimizer = optimizer
        self.dataloader: DataLoader = dataloader
        self.scheduler: torch.optim.lr_scheduler._LRScheduler = scheduler
        self.video_flow: VideoMeanFlow = video_flow
        self.ema: EMAModel = ema
        self.logger.info("✅ All components prepared with Accelerate")

    
        # Calculate training statistics
        effective_batch_size = (
            self.config.training.batch_size
            * self.accelerator.num_processes
            * self.config.training.gradient_accumulation_steps
        )

        max_train_steps = self.config.training.num_epochs * (len(dataloader) // self.accelerator.gradient_accumulation_steps)


        # Resume (every rank) - this is the only way to resume training with accelerate 
        self.logger.info("\n" + "=" * 80)
        self.logger.info("🎯 STARTING TRAINING LOOP")
        self.logger.info("=" * 80)
        self.logger.info("📊 Training Statistics:")
        self.logger.info(f"  Total epochs: {self.config.training.num_epochs}")
        self.logger.info(f"  Steps per epoch: {len(dataloader) // self.accelerator.gradient_accumulation_steps}")
        self.logger.info(f"  Max train steps: {max_train_steps}")
        self.logger.info(f"  Starting from step: {global_step}")  # Show resume info
        self.logger.info(f"  Effective batch size: {effective_batch_size}")
        self.logger.info(f"  Gradient accumulation: {self.config.training.gradient_accumulation_steps}")
        self.logger.info("=" * 80)

        # Single training loop with step-based progress bar
        progress_bar = tqdm(
            range(0, max_train_steps),
            initial=global_step,  # Start from resumed step
            desc="Steps",
            disable=not self.accelerator.is_main_process,
        )

        for epoch in range(global_step // (len(dataloader) // self.accelerator.gradient_accumulation_steps), self.config.training.num_epochs):
            self.model.train()

            # For the very first (resumed) epoch, skip consumed batches
            if epoch == global_step // (len(dataloader) // self.accelerator.gradient_accumulation_steps) and global_step % (len(dataloader) // self.accelerator.gradient_accumulation_steps) > 0:
                batch_iter = self.accelerator.skip_first_batches(self.dataloader, global_step % (len(dataloader) // self.accelerator.gradient_accumulation_steps))
            else:
                batch_iter = self.dataloader
            
            for _, batch in enumerate(batch_iter):
                
                with self.accelerator.accumulate(self.model):
                    # Forward pass
                    videos = batch["frames"]
                    conditioning_frames = batch.get("first_frames", None)

                    loss, mse_val = self.video_flow.loss(
                        self.model, videos, conditioning_frames
                    )

                    # Backward pass
                    self.accelerator.backward(loss)

                    # Gradient clipping and optimizer step
                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(
                            self.model.parameters(), self.config.training.max_grad_norm
                        )

                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    
                    if self.accelerator.sync_gradients:
                        self.scheduler.step()
                
                    # Update EMA when gradients sync
                    if self.config.ema.enabled and self.accelerator.sync_gradients:
                        self.ema.update(self.model)

                # Update progress and gather loss only when gradients sync
                if self.accelerator.sync_gradients:
                    progress_bar.update(1)
                    global_step += 1
                
                # Gather loss only when syncing (less frequent)
                gathered_loss = self.accelerator.gather(loss.detach()).mean().item()
                gathered_mse = self.accelerator.gather(mse_val.detach()).mean().item()

                # Moving average loss (EMA)
                if not hasattr(self, "_loss_ema"):
                    self._loss_ema = gathered_loss
                else:
                    ema_beta = 0.98  # Smoothing factor
                    self._loss_ema = ema_beta * self._loss_ema + (1 - ema_beta) * gathered_loss

                lr = self.optimizer.param_groups[0]["lr"]
                logs = {
                    "loss": gathered_loss,
                    "mse": gathered_mse,
                    "ema_loss": self._loss_ema,
                    "lr": f"{lr:.2e}"
                }
                progress_bar.set_postfix(**logs)

                # Checkpointing with proper synchronization
                if (global_step % self.config.logging.save_interval == 0 and global_step > 0) or global_step >= max_train_steps:
                    # Only main process saves checkpoint
                    if self.accelerator.is_main_process:
                        self.logger.info(f"💾 Saving checkpoint at step {global_step}...")
                        try:
                            self.checkpoint_manager.save_checkpoint(
                                model=self.model,
                                optimizer=self.optimizer,
                                scheduler=self.scheduler,
                                ema=self.ema,
                                steps=global_step,
                                loss=gathered_loss,
                                config=self.config.to_dict(),
                            )
                            self.logger.info(f"✅ Checkpoint saved successfully")
                        except Exception as e:
                            self.logger.error(f"❌ Error saving checkpoint: {e}")
                    
                # Sampling with proper synchronization
                if global_step % self.config.logging.sample_interval == 0 and global_step > 0:                    
                    
                    self.accelerator.wait_for_everyone()

                    if self.accelerator.is_main_process:
                        self.generate_samples(epoch, global_step)

                    self.accelerator.wait_for_everyone()
                    
                if global_step >= max_train_steps:
                    break
            
            # Log epoch completion
            # if self.accelerator.is_main_process:
            #     self.logger.info(f"Completed epoch {epoch+1}/{self.config.training.num_epochs}")
                
            if global_step >= max_train_steps:
                break

        self.accelerator.wait_for_everyone()

        if self.accelerator.is_main_process:
            self.logger.info("\n" + "=" * 80)
            self.logger.info("🎉 TRAINING COMPLETED SUCCESSFULLY!")
            self.logger.info("=" * 80)
            self.logger.info(f"📁 Results saved in: {self.exp_dir}")

        self.accelerator.end_training()


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Train Video MeanFlow")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to YAML config file"
    )
    args = parser.parse_args()

    # Load YAML config as dictionary
    with open(args.config, "r") as f:
        config_dict = yaml.safe_load(f)

    # Convert to typed config
    config = VideoMeanFlowConfig.from_dict(config_dict)

    # Create and run trainer
    trainer = VideoMeanFlowTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
