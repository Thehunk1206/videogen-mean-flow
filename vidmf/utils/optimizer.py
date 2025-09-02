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
    
    # Flattened structure (from dataclass) with type conversion
    optimizer_type = config.get("optimizer_type", "adamw").lower()
    lr = float(config["learning_rate"])  # Ensure float conversion
    weight_decay = float(config["weight_decay"])  # Ensure float conversion
    beta1 = float(config.get("beta1", 0.9))  # Ensure float conversion
    beta2 = float(config.get("beta2", 0.999))  # Ensure float conversion
    betas = (beta1, beta2)

    print(f"Optimizer config: type={optimizer_type}, lr={lr} (type: {type(lr)}), weight_decay={weight_decay}")

    if optimizer_type == "adamw8bit" and HAS_BITSANDBYTES:
        print("Using 8-bit AdamW optimizer")
        optimizer = bnb.optim.AdamW8bit(
            model.parameters(), lr=lr, weight_decay=weight_decay, betas=betas
        )
    elif optimizer_type == "adamw" or (
        optimizer_type == "adamw8bit" and not HAS_BITSANDBYTES
    ):
        if optimizer_type == "adamw8bit" and not HAS_BITSANDBYTES:
            print("8-bit AdamW not available, falling back to regular AdamW")
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay, betas=betas
        )
    else:
        raise ValueError(f"Unsupported optimizer type: {optimizer_type}")

    return optimizer
