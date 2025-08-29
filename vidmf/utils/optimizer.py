"""Optimizer utilities."""

import torch
from typing import Dict, Any

try:
    import bitsandbytes as bnb

    HAS_BITSANDBYTES = True
except ImportError:
    HAS_BITSANDBYTES = False


def create_optimizer(
    model: torch.nn.Module, config: Dict[str, Any]
) -> torch.optim.Optimizer:
    """Create optimizer based on configuration."""
    optimizer_config = config["optimizer"]
    optimizer_type = optimizer_config["type"].lower()

    lr = config["learning_rate"]
    weight_decay = optimizer_config["weight_decay"]
    betas = tuple(optimizer_config["betas"])

    if optimizer_type == "adamw8bit" and HAS_BITSANDBYTES:
        print("Using 8-bit AdamW optimizer")
        optimizer = bnb.optim.AdamW8bit(
            model.parameters(), lr=lr, weight_decay=weight_decay, betas=betas
        )
    elif optimizer_type == "adamw" or (
        optimizer_type == "adamw8bit" and not HAS_BITSANDBYTES
    ):
        if optimizer_type == "adamw8bit" and not HAS_BITSANDBYTES:
            print("Warning: bitsandbytes not available, falling back to regular AdamW")
        print("Using regular AdamW optimizer")
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay, betas=betas
        )
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")

    return optimizer
