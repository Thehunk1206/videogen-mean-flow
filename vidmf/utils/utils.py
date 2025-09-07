import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from typing import Optional, Tuple


# ==================== Position Embedding Utilities ====================


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """Generate 1D sincos position embeddings."""
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega

    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)

    emb_sin = np.sin(out)
    emb_cos = np.cos(out)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)
    return emb


def get_2d_sincos_pos_embed(
    embed_dim, grid_size_h, grid_size_w, cls_token=False, extra_tokens=0
):
    """Create 2D sinusoidal position embeddings for appearance frame."""
    grid_h = np.arange(grid_size_h, dtype=np.float32)
    grid_w = np.arange(grid_size_w, dtype=np.float32)
    grid_w_mesh, grid_h_mesh = np.meshgrid(grid_w, grid_h, indexing="ij")

    grid_w_flat = grid_w_mesh.flatten()
    grid_h_flat = grid_h_mesh.flatten()

    # Stack into grid: (N, 2) where N = H*W
    grid = np.stack([grid_w_flat, grid_h_flat], axis=1)

    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)

    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate(
            [np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0
        )

    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    """Generate 2D sincos position embeddings from grid."""
    dim_w = embed_dim // 2
    dim_h = embed_dim - dim_w  # Handle odd embed_dim

    # grid shape: (N, 2) where N = H*W
    emb_w = get_1d_sincos_pos_embed_from_grid(dim_w, grid[:, 0])  # W
    emb_h = get_1d_sincos_pos_embed_from_grid(dim_h, grid[:, 1])  # H

    emb = np.concatenate([emb_w, emb_h], axis=1)  # (N, embed_dim)
    return emb


def get_3d_sincos_pos_embed(
    embed_dim, grid_size_t, grid_size_h, grid_size_w, cls_token=False, extra_tokens=0
):
    """Create 3D sinusoidal position embeddings for video."""
    grid_t = np.arange(grid_size_t, dtype=np.float32)
    grid_h = np.arange(grid_size_h, dtype=np.float32)
    grid_w = np.arange(grid_size_w, dtype=np.float32)

    # Create meshgrid and flatten properly
    grid_t_mesh, grid_h_mesh, grid_w_mesh = np.meshgrid(
        grid_t, grid_h, grid_w, indexing="ij"
    )

    # Flatten each dimension
    grid_t_flat = grid_t_mesh.flatten()
    grid_h_flat = grid_h_mesh.flatten()
    grid_w_flat = grid_w_mesh.flatten()

    # Stack into grid: (N, 3) where N = T*H*W
    grid = np.stack([grid_w_flat, grid_h_flat, grid_t_flat], axis=1)

    pos_embed = get_3d_sincos_pos_embed_from_grid(embed_dim, grid)

    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate(
            [np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0
        )

    return pos_embed


def get_3d_sincos_pos_embed_from_grid(embed_dim, grid):
    """Generate 3D sincos position embeddings from grid."""
    # Flexible dimension split that works with any embed_dim
    dim_w = embed_dim // 3
    dim_h = embed_dim // 3
    dim_t = embed_dim - dim_w - dim_h  # Handles remainder for non-divisible-by-3 cases

    # grid shape: (N, 3) where N = T*H*W
    emb_w = get_1d_sincos_pos_embed_from_grid(dim_w, grid[:, 0])  # W
    emb_h = get_1d_sincos_pos_embed_from_grid(dim_h, grid[:, 1])  # H
    emb_t = get_1d_sincos_pos_embed_from_grid(dim_t, grid[:, 2])  # T

    emb = np.concatenate([emb_w, emb_h, emb_t], axis=1)  # (N, embed_dim)
    return emb


# ==================== Model Utilities ====================


def modulate(x, shift, scale):
    """Apply modulation (shift and scale) to input."""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


# ==================== Basic Building Blocks ====================


def stopgrad(x):
    """Stop gradient computation."""
    return x.detach()


# def adaptive_l2_loss(error, gamma=0.5, c=1e-3):
#     """Adaptive L2 loss function."""
#     # For video: error shape is (B, C, T, H, W)
#     delta_sq = torch.mean(error**2, dim=(1, 2, 3, 4), keepdim=False)  # (B,)
#     p = 1.0 - gamma
#     w = 1.0 / (delta_sq + c).pow(p)
#     loss = delta_sq
#     return (stopgrad(w) * loss).mean()


def adaptive_l2_loss(error, adaptive_p=1.0, c=1e-3, weighting="adaptive") -> tuple[torch.Tensor, torch.Tensor]:
    """
    Adaptive L2 loss for video data.
    Args:
        error: Tensor of shape (B, C, T, H, W)
        adaptive_p: Exponent for adaptive weighting (default 0.5)
        c: Small constant for numerical stability (default 1e-3)
        weighting: "adaptive" or "none"
    Returns:
        loss: Weighted loss (scalar)
        loss_mean_ref: Mean squared error (scalar)
    """
    # Compute per-sample squared error (sum over all but batch)
    loss_mid = torch.sum((error ** 2).reshape(error.shape[0], -1), dim=-1)  # shape from (B, C, T, H, W) to (B,)
    if weighting == "adaptive":
        weights = 1.0 / (loss_mid.detach() + c).pow(adaptive_p)
        loss = (weights * loss_mid).mean()
    else:
        loss = loss_mid.mean()
    loss_mean_ref = (error ** 2).mean()
    return loss, loss_mean_ref
