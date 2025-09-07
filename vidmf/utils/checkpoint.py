"""Checkpoint management utilities with simple PyTorch checkpoints."""

import torch
import json
from pathlib import Path
from typing import Dict, Any, Optional, Union
from accelerate import Accelerator

try:
    from safetensors.torch import save_file, load_file
    HAS_SAFETENSORS = True
except ImportError:
    HAS_SAFETENSORS = False


class CheckpointManager:
    """Manages model checkpoints with simple PyTorch format."""

    def __init__(
        self,
        exp_dir: Union[str, Path],
        keep_last_n: int = 5,
        accelerator: Optional[Accelerator] = None,
    ):
        # Convert to Path if it's a string
        self.checkpoint_dir = Path(exp_dir) / "checkpoints"
        self.keep_last_n = keep_last_n
        self.accelerator = accelerator

        if accelerator and accelerator.is_main_process:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler,
        ema: Optional[Any],
        steps: int,
        loss: float,
        is_best: bool = False,
        config: Optional[Dict[str, Any]] = None,
    ):
        """Save checkpoint in simple PyTorch format."""
        if not (self.accelerator is None or self.accelerator.is_main_process):
            return

        try:
            # Unwrap model to get clean state dict
            if self.accelerator:
                model_state = self.accelerator.unwrap_model(model).state_dict()
            else:
                # Handle DDP manually if no accelerator
                if hasattr(model, 'module'):
                    model_state = model.module.state_dict()
                else:
                    model_state = model.state_dict()

            # Create checkpoint dictionary
            checkpoint = {
                "model": model_state,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "steps": steps,
                "loss": loss,
                "config": config or {},
            }

            # Add EMA if available
            if ema:
                checkpoint["ema"] = ema.state_dict()

            # Save checkpoint
            checkpoint_path = self.checkpoint_dir / f"{steps:07d}.pt"
            torch.save(checkpoint, checkpoint_path)
            print(f"✅ Saved checkpoint to {checkpoint_path}")

            # Save as latest
            self._save_latest(steps)

            # Save as best if requested
            if is_best:
                self._save_best(steps)

            # Cleanup old checkpoints
            self._cleanup_old_checkpoints()

        except Exception as e:
            print(f"❌ Error saving checkpoint: {e}")

    def load_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler,
        ema: Optional[Any] = None,
        checkpoint_path: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Load checkpoint from simple PyTorch format.
        
        Args:
            model: Model to load weights into
            optimizer: Optimizer to load state into
            scheduler: Scheduler to load state into
            ema: EMA model to load weights into (optional)
            checkpoint_path: Specific checkpoint path, "latest", or None for auto-detect
            
        Returns:
            Metadata dict if successful, None if failed
        """
        try:
            # Determine checkpoint file to load
            if checkpoint_path == "latest":
                checkpoint_file = self._find_latest_checkpoint()
            elif checkpoint_path and checkpoint_path.isdigit():
                checkpoint_file = self.checkpoint_dir / f"{int(checkpoint_path):07d}.pt"
            elif checkpoint_path and Path(checkpoint_path).exists():
                checkpoint_file = Path(checkpoint_path)
            else:
                checkpoint_file = self._find_latest_checkpoint()
                
            if checkpoint_file is None or not checkpoint_file.exists():
                return None

            print(f"🔄 Loading checkpoint from {checkpoint_file}")
            
            # Load checkpoint
            checkpoint = torch.load(checkpoint_file, map_location="cpu")
            
            # Load model weights
            if self.accelerator:
                actual_model = self.accelerator.unwrap_model(model)
            else:
                # Handle DDP manually if no accelerator
                actual_model = model.module if hasattr(model, 'module') else model
                
            actual_model.load_state_dict(checkpoint["model"])
            print("✅ Loaded model weights")

            # Load optimizer state
            optimizer.load_state_dict(checkpoint["optimizer"])
            print("✅ Loaded optimizer state")

            # Load scheduler state
            scheduler.load_state_dict(checkpoint["scheduler"])
            print("✅ Loaded scheduler state")

            # Load EMA if available
            if ema and "ema" in checkpoint:
                ema.load_state_dict(checkpoint["ema"])
                print("✅ Loaded EMA weights")

            # Return metadata
            metadata = {
                "steps": checkpoint.get("steps", 0),
                "loss": checkpoint.get("loss", "unknown"),
                "config": checkpoint.get("config", {}),
            }
            
            print(f"✅ Loaded checkpoint from step {metadata['steps']}")
            return metadata
                
        except Exception as e:
            print(f"❌ Error loading checkpoint: {e}")
            return None

    def _find_latest_checkpoint(self) -> Optional[Path]:
        """Find the latest checkpoint file."""
        checkpoint_files = list(self.checkpoint_dir.glob("*.pt"))
        if not checkpoint_files:
            return None
        
        # Filter out latest.pt and best.pt, then sort by step number
        step_files = [f for f in checkpoint_files if f.stem.isdigit()]
        if not step_files:
            return None
            
        step_files.sort(key=lambda x: int(x.stem))
        return step_files[-1]

    def _save_latest(self, steps: int):
        """Save as latest checkpoint."""
        src_path = self.checkpoint_dir / f"{steps:07d}.pt"
        dst_path = self.checkpoint_dir / "latest.pt"
        
        if src_path.exists():
            import shutil
            shutil.copy2(src_path, dst_path)

    def _save_best(self, steps: int):
        """Save as best checkpoint."""
        src_path = self.checkpoint_dir / f"{steps:07d}.pt"
        dst_path = self.checkpoint_dir / "best.pt"
        
        if src_path.exists():
            import shutil
            shutil.copy2(src_path, dst_path)

    def has_checkpoint(self) -> bool:
        """Check if any checkpoints exist."""
        checkpoint_files = list(self.checkpoint_dir.glob("*.pt"))
        step_files = [f for f in checkpoint_files if f.stem.isdigit()]
        return len(step_files) > 0

    def _cleanup_old_checkpoints(self):
        """Remove old checkpoints keeping only the last N."""
        checkpoint_files = list(self.checkpoint_dir.glob("*.pt"))
        step_files = [f for f in checkpoint_files if f.stem.isdigit()]
        
        if len(step_files) > self.keep_last_n:
            step_files.sort(key=lambda x: int(x.stem))
            for old_file in step_files[:-self.keep_last_n]:
                old_file.unlink()
                print(f"🗑️ Removed old checkpoint {old_file}")
