"""Learning rate scheduler utilities."""

import torch
from typing import Dict, Any
import math
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, CosineAnnealingLR, LinearLR


def create_scheduler(
    optimizer: torch.optim.Optimizer, config: Dict[str, Any], steps_per_epoch: int
) -> torch.optim.lr_scheduler._LRScheduler:
    """Create learning rate scheduler."""
    
    # Flattened structure (from dataclass) with type conversion
    scheduler_type = config.get("scheduler_type", "cosine").lower()
    warmup_steps = int(config.get("warmup_steps", 0))  # Ensure int conversion
    min_lr_ratio = float(config.get("min_lr_ratio", 0.1))  # Ensure float conversion
    num_epochs = int(config["num_epochs"])  # Ensure int conversion
    learning_rate = float(config["learning_rate"])  # Ensure float conversion

    total_steps = num_epochs * steps_per_epoch
    warmup_steps_calculated = warmup_steps

    # Get base learning rate and minimum learning rate
    base_lr = learning_rate
    min_lr = base_lr * min_lr_ratio

    print(f"Scheduler config: type={scheduler_type}, warmup_steps={warmup_steps_calculated}, min_lr_ratio={min_lr_ratio}")

    if scheduler_type == "cosine":
        if warmup_steps_calculated > 0:
            # Custom cosine scheduler with warmup
            scheduler = CosineAnnealingLR(
                optimizer, 
                T_max=total_steps - warmup_steps_calculated, 
                eta_min=min_lr
            )
        else:
            scheduler = CosineAnnealingLR(
                optimizer, T_max=total_steps, eta_min=min_lr
            )
    elif scheduler_type == "linear":
        scheduler = LinearLR(
            optimizer,
            start_factor=1.0,
            end_factor=min_lr_ratio,
            total_iters=total_steps,
        )
    else:
        raise ValueError(f"Unsupported scheduler type: {scheduler_type}")

    return scheduler


class CosineAnnealingWarmRestarts(torch.optim.lr_scheduler._LRScheduler):
    """Cosine annealing with warmup."""

    def __init__(self, optimizer, T_0, eta_min=0, warmup_steps=0, last_epoch=-1):
        self.T_0 = T_0
        self.eta_min = eta_min
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            # Warmup phase
            return [
                base_lr * self.last_epoch / self.warmup_steps
                for base_lr in self.base_lrs
            ]
        else:
            # Cosine annealing phase
            progress = (self.last_epoch - self.warmup_steps) / self.T_0
            return [
                self.eta_min
                + (base_lr - self.eta_min) * (1 + math.cos(math.pi * progress)) / 2
                for base_lr in self.base_lrs
            ]
