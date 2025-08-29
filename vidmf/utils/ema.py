"""Exponential Moving Average for model parameters."""

import torch
import torch.nn as nn
from typing import Optional


class EMAModel:
    """Exponential Moving Average of model parameters."""

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.9999,
        device: Optional[torch.device] = None,
    ):
        self.decay = decay
        self.device = device

        # Create a copy of the model for EMA
        self.averaged_model = self._create_ema_model(model)
        self.averaged_model.eval()

        # Initialize EMA parameters
        self._initialize_ema_params(model)

    def _create_ema_model(self, model: nn.Module) -> nn.Module:
        """Create a copy of the model for EMA."""
        import copy

        ema_model = copy.deepcopy(model)
        if self.device is not None:
            ema_model = ema_model.to(self.device)
        return ema_model

    def _initialize_ema_params(self, model: nn.Module):
        """Initialize EMA parameters with current model parameters."""
        for ema_param, param in zip(
            self.averaged_model.parameters(), model.parameters()
        ):
            ema_param.data.copy_(param.data)

    @torch.no_grad()
    def update(self, model: nn.Module):
        """Update EMA parameters."""
        for ema_param, param in zip(
            self.averaged_model.parameters(), model.parameters()
        ):
            ema_param.data.mul_(self.decay).add_(param.data, alpha=1 - self.decay)

    def state_dict(self):
        """Return EMA model state dict."""
        return self.averaged_model.state_dict()

    def load_state_dict(self, state_dict):
        """Load EMA model state dict."""
        self.averaged_model.load_state_dict(state_dict)
