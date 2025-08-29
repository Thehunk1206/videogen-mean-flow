"""Learning rate scheduler utilities."""

import torch
from typing import Dict, Any
import math


def create_scheduler(
    optimizer: torch.optim.Optimizer, config: Dict[str, Any], steps_per_epoch: int
) -> torch.optim.lr_scheduler._LRScheduler:
    """Create learning rate scheduler."""
    scheduler_config = config.get("scheduler", {"type": "cosine"})
    scheduler_type = scheduler_config["type"].lower()

    total_steps = config["num_epochs"] * steps_per_epoch
    warmup_steps = scheduler_config.get("warmup_epochs", 0) * steps_per_epoch

    if scheduler_type == "cosine":
        if warmup_steps > 0:
            scheduler = CosineAnnealingWarmRestarts(
                optimizer,
                T_0=total_steps - warmup_steps,
                eta_min=config["learning_rate"] * 0.01,
                warmup_steps=warmup_steps,
            )
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=total_steps, eta_min=config["learning_rate"] * 0.01
            )
    elif scheduler_type == "linear":
        scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1.0, end_factor=0.01, total_iters=total_steps
        )
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")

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
