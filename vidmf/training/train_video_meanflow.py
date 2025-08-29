"""
Video MeanFlow Training Script with Accelerate
Efficient, modular, and configurable training pipeline.
"""

import os
import sys
import logging
import warnings
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional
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
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)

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
            self.logger.info(f"Starting experiment: {self.config.experiment.name}")
            self.logger.info(f"World size: {self.accelerator.num_processes}")
            self.logger.info(f"Mixed precision: {self.config.training.mixed_precision}")

    def setup_directories(self):
        """Create necessary directories."""
        if self.accelerator.is_main_process:
            self.exp_dir = (
                Path(self.config.experiment.output_dir) / self.config.experiment.name
            )
            self.exp_dir.mkdir(parents=True, exist_ok=True)

            # Create subdirectories
            (self.exp_dir / "checkpoints").mkdir(exist_ok=True)
            (self.exp_dir / "samples").mkdir(exist_ok=True)
            (self.exp_dir / "logs").mkdir(exist_ok=True)

    def create_dataset(self):
        """Create dataset and dataloader."""
        self.logger.info("Creating dataset...")

        dataset = VideoDataset(
            video_dir=self.config.data.video_dir,
            num_frames=self.config.data.sequence_length,
            frame_size=(self.config.data.frame_size, self.config.data.frame_size),
            return_first_frame=self.config.model.use_appearance_conditioning,
            augment=self.config.data.augment,
            horizontal_flip_prob=self.config.data.horizontal_flip_prob,
            validate_videos=self.config.data.validate_videos,
            cache_file=self.config.data.cache_file,
        )

        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.config.training.batch_size,
            shuffle=True,
            num_workers=self.config.data.num_workers,
            pin_memory=self.config.data.pin_memory,
            drop_last=True,
            collate_fn=collate_fn,
        )

        self.logger.info(f"Dataset created with {len(dataloader)} batches per epoch")
        return dataloader

    def create_model(self):
        """Create model."""
        self.logger.info("Creating model...")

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
                self.logger.info("✓ Gradient checkpointing enabled")

        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.logger.info(f"Model created with {num_params:,} trainable parameters")

        return model

    def create_meanflow(self):
        """Create MeanFlow."""
        cfg = self.config.meanflow

        video_flow = VideoMeanFlow(
            normalizer=cfg.normalizer,
            time_sampler=cfg.time_sampler,
            time_mu=cfg.time_mu,
            time_sigma=cfg.time_sigma,
            ratio_r_not_equal_t=cfg.ratio_r_not_equal_t,
            use_first_frame_conditioning=cfg.use_first_frame_conditioning,
            cfg_omega=cfg.cfg_omega,
            cfg_kappa=cfg.cfg_kappa,
            cfg_drop_prob=cfg.cfg_drop_prob,
            use_improved_cfg=cfg.use_improved_cfg,
        )

        return video_flow

    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.dataloader)

        # Progress bar only on main process
        if self.accelerator.is_main_process:
            pbar = tqdm(
                enumerate(self.dataloader),
                total=num_batches,
                desc=f"Epoch {epoch:3d}",
                ncols=120,
                leave=True,
            )
        else:
            pbar = enumerate(self.dataloader)

        for step, batch in pbar:
            with self.accelerator.accumulate(self.model):
                # Forward pass
                videos = batch["frames"]
                conditioning_frames = batch.get("first_frames", None)

                loss, mse_val = self.video_flow.loss(
                    self.model, videos, conditioning_frames
                )

                # Backward pass
                self.accelerator.backward(loss)

                # Gradient clipping
                if self.accelerator.sync_gradients:
                    self.accelerator.clip_grad_norm_(
                        self.model.parameters(), self.config.training.max_grad_norm
                    )

                # Optimizer step
                self.optimizer.step()
                self.optimizer.zero_grad()

                # Update EMA
                if self.config.ema.enabled and step % self.config.ema.update_every == 0:
                    self.ema.update(self.model)

            # Logging
            current_loss = loss.item()
            total_loss += current_loss

            # Update progress bar
            if hasattr(pbar, "set_postfix"):
                lr = self.optimizer.param_groups[0]["lr"]
                pbar.set_postfix(
                    {
                        "loss": f"{current_loss:.4f}",
                        "mse": f"{mse_val.item():.4f}",
                        "lr": f"{lr:.2e}",
                    }
                )

            # Detailed logging
            if step % self.config.logging.log_interval == 0:
                self.logger.info(
                    f"Epoch {epoch:3d}, Step {step:4d}/{num_batches}, "
                    f"Loss: {current_loss:.6f}, MSE: {mse_val.item():.6f}, "
                    f"LR: {lr:.2e}"
                )

        avg_loss = total_loss / num_batches
        return avg_loss

    def generate_samples(self, epoch: int):
        """Generate video samples."""
        if not self.accelerator.is_main_process:
            return

        self.logger.info("Generating video samples...")

        # Use EMA model if available
        model = self.ema.averaged_model if self.config.ema.enabled else self.model
        model.eval()

        with torch.no_grad():
            # Get sample batch
            sample_batch = next(iter(self.dataloader))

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
                accelerator=self.accelerator,
                config=(
                    self.config.sampling.to_dict()
                    if hasattr(self.config.sampling, "to_dict")
                    else self.config.sampling.__dict__
                ),
            )

            generated_videos = sampler.sample(
                conditioning_frames=conditioning_frames,
                num_frames=self.config.data.sequence_length,
                sample_steps=self.config.sampling.sample_steps,
                cfg_scale=self.config.sampling.cfg_scale,
            )

            # Save samples
            sample_path = self.exp_dir / "samples" / f"epoch_{epoch:04d}"
            sampler.save_samples(
                generated_videos,
                sample_path,
                fps=self.config.sampling.fps,
                save_format=self.config.sampling.save_format,
            )

            self.logger.info(f"Samples saved to {sample_path}")

        model.train()

    def train(self):
        """Main training loop."""
        # Create components
        dataloader = self.create_dataset()
        model = self.create_model()
        video_flow = self.create_meanflow()

        # Create optimizer and scheduler
        optimizer = create_optimizer(model, self.config.training.__dict__)
        scheduler = create_scheduler(
            optimizer, self.config.training.__dict__, len(dataloader)
        )

        # Setup EMA
        ema = None
        if self.config.ema.enabled:
            ema = EMAModel(
                model=model, decay=self.config.ema.decay, device=self.accelerator.device
            )
            self.logger.info("✓ EMA enabled")

        # Setup checkpoint manager
        checkpoint_manager = CheckpointManager(
            exp_dir=self.exp_dir,
            keep_last_n=self.config.logging.keep_last_n_checkpoints,
            accelerator=self.accelerator,
        )

        # Prepare with accelerate
        model, optimizer, dataloader, scheduler = self.accelerator.prepare(
            model, optimizer, dataloader, scheduler
        )

        # Store components
        self.model = model
        self.optimizer = optimizer
        self.dataloader = dataloader
        self.scheduler = scheduler
        self.video_flow = video_flow
        self.ema = ema
        self.checkpoint_manager = checkpoint_manager

        # Training loop
        self.logger.info("Starting training...")
        best_loss = float("inf")

        for epoch in range(self.config.training.num_epochs):
            # Train epoch
            avg_loss = self.train_epoch(epoch)

            # Update scheduler
            self.scheduler.step()

            # Gather loss from all processes
            avg_loss = (
                self.accelerator.gather(
                    torch.tensor(avg_loss).to(self.accelerator.device)
                )
                .mean()
                .item()
            )

            # Log epoch results
            if self.accelerator.is_main_process:
                self.logger.info(
                    f"Epoch {epoch:3d} completed. Average loss: {avg_loss:.6f}"
                )

            # Save checkpoint
            is_best = avg_loss < best_loss
            if is_best:
                best_loss = avg_loss

            if (epoch + 1) % self.config.logging.save_interval == 0 or is_best:
                self.checkpoint_manager.save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    ema=self.ema,
                    epoch=epoch,
                    loss=avg_loss,
                    is_best=is_best,
                    config=self.config.to_dict(),
                )

            # Generate samples
            if (epoch + 1) % self.config.logging.sample_interval == 0:
                self.generate_samples(epoch)
                self.accelerator.wait_for_everyone()

        self.logger.info("Training completed!")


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
