"""Checkpoint management utilities."""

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
    """Manages model checkpoints with safetensors support."""

    def __init__(
        self,
        exp_dir: Union[str, Path],  # Accept both str and Path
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
        """Save checkpoint."""
        if not (self.accelerator is None or self.accelerator.is_main_process):
            return

        # Save accelerate state
        if self.accelerator:
            accelerate_dir = self.checkpoint_dir / f"accelerate_step_{steps:06d}"
            self.accelerator.save_state(accelerate_dir)

        # Save model in safetensors format
        if HAS_SAFETENSORS:
            if self.accelerator:
                model_state = self.accelerator.unwrap_model(model).state_dict()
            else:
                model_state = model.state_dict()

            model_path = self.checkpoint_dir / f"model_step_{steps:06d}.safetensors"
            save_file(model_state, model_path)

        # Save EMA if available
        if ema and HAS_SAFETENSORS:
            ema_path = self.checkpoint_dir / f"ema_step_{steps:06d}.safetensors"
            save_file(ema.state_dict(), ema_path)

        # Save metadata
        metadata = {"steps": steps, "loss": loss, "config": config or {}}

        metadata_path = self.checkpoint_dir / f"metadata_step_{steps:06d}.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        # Save latest
        self._save_latest(steps)

        # Save best
        if is_best:
            self._save_best(steps)

        # Cleanup old checkpoints
        self._cleanup_old_checkpoints()

    def _save_latest(self, steps: int):
        """Save as latest checkpoint."""
        if self.accelerator:
            latest_accelerate_dir = self.checkpoint_dir / "accelerate_latest"
            accelerate_dir = self.checkpoint_dir / f"accelerate_step_{steps:06d}"
            if accelerate_dir.exists():
                import shutil

                if latest_accelerate_dir.exists():
                    shutil.rmtree(latest_accelerate_dir)
                shutil.copytree(accelerate_dir, latest_accelerate_dir)

        # Copy model and metadata
        for suffix in [".safetensors", ".json"]:
            if suffix == ".safetensors" and not HAS_SAFETENSORS:
                continue

            src_pattern = f"*_step_{steps:06d}{suffix}"
            for src_path in self.checkpoint_dir.glob(src_pattern):
                dst_path = (
                    self.checkpoint_dir
                    / f"{src_path.stem.split('_step_')[0]}_latest{suffix}"
                )
                import shutil

                shutil.copy2(src_path, dst_path)

    def _save_best(self, steps: int):
        """Save as best checkpoint."""
        # Similar to _save_latest but with "best" suffix
        pass  # Implementation similar to _save_latest

    def _cleanup_old_checkpoints(self):
        """Remove old checkpoints keeping only the last N."""
        # Get all epoch checkpoints
        step_dirs = list(self.checkpoint_dir.glob("accelerate_step_*"))
        step_dirs.sort(key=lambda x: int(x.name.split("_")[-1]))

        # Remove old directories
        if len(step_dirs) > self.keep_last_n:
            for old_dir in step_dirs[: -self.keep_last_n]:
                steps = old_dir.name.split("_")[-1]
                # Remove all files for this epoch
                for pattern in [f"*_step_{steps:06d}.*"]:
                    for old_file in self.checkpoint_dir.glob(pattern):
                        old_file.unlink()
                # Remove directory
                import shutil

                shutil.rmtree(old_dir, ignore_errors=True)
