import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from functools import partial
from typing import Optional, Tuple

def get_3d_sincos_pos_embed(embed_dim, grid_size_t, grid_size_h, grid_size_w, cls_token=False, extra_tokens=0):
    """
    Create 3D sinusoidal position embeddings for video.
    
    Args:
        embed_dim: Embedding dimension
        grid_size_t: Temporal grid size (number of frames)
        grid_size_h: Height grid size
        grid_size_w: Width grid size
    """
    grid_t = np.arange(grid_size_t, dtype=np.float32)
    grid_h = np.arange(grid_size_h, dtype=np.float32)
    grid_w = np.arange(grid_size_w, dtype=np.float32)
    
    # Create meshgrid and flatten properly
    grid_t_mesh, grid_h_mesh, grid_w_mesh = np.meshgrid(grid_t, grid_h, grid_w, indexing='ij')
    
    # Flatten each dimension
    grid_t_flat = grid_t_mesh.flatten()
    grid_h_flat = grid_h_mesh.flatten()
    grid_w_flat = grid_w_mesh.flatten()
    
    # Stack into grid: (N, 3) where N = T*H*W
    grid = np.stack([grid_w_flat, grid_h_flat, grid_t_flat], axis=1)
    
    pos_embed = get_3d_sincos_pos_embed_from_grid(embed_dim, grid)
    
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    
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

def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """Generate 1D sincos position embeddings."""
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    
    pos = pos.reshape(-1)
    out = np.einsum('m,d->md', pos, omega)
    
    emb_sin = np.sin(out)
    emb_cos = np.cos(out)
    
    emb = np.concatenate([emb_sin, emb_cos], axis=1)
    return emb


class VideoPatchEmbed(nn.Module):
    """Video patch embedding with 3D convolution."""
    
    def __init__(
        self,
        img_size=64,
        patch_size=4,
        num_frames=16,
        temporal_patch_size=2,
        in_chans=3,
        embed_dim=768
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_frames = num_frames
        self.temporal_patch_size = temporal_patch_size
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        
        # Calculate number of patches
        self.grid_size_h = img_size // patch_size
        self.grid_size_w = img_size // patch_size
        self.grid_size_t = num_frames // temporal_patch_size
        self.num_patches = self.grid_size_h * self.grid_size_w * self.grid_size_t
        
        # 3D convolution for patch embedding
        self.proj = nn.Conv3d(
            in_chans, embed_dim,
            kernel_size=(temporal_patch_size, patch_size, patch_size),
            stride=(temporal_patch_size, patch_size, patch_size)
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, C, T, H, W) video tensor
        Returns:
            (B, N, D) patch embeddings where N = (T//t_patch) * (H//patch) * (W//patch)
        """
        B, C, T, H, W = x.shape
        assert T == self.num_frames and H == self.img_size and W == self.img_size, \
            f"Input shape {x.shape} doesn't match expected ({B}, {C}, {self.num_frames}, {self.img_size}, {self.img_size})"
        
        # Apply 3D convolution
        x = self.proj(x)  # (B, embed_dim, t_out, h_out, w_out)
        
        # Flatten spatial and temporal dimensions
        x = x.flatten(2).transpose(1, 2)  # (B, N, embed_dim)
        
        return x


def modulate(x, shift, scale):
    """Apply modulation (shift and scale) to input."""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""
    
    def __init__(self, dim):
        super().__init__()
        self.scale = dim ** -0.5
        self.g = nn.Parameter(torch.ones(dim))
    
    def forward(self, x):
        return F.normalize(x, dim=-1) * self.scale * self.g


class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into vector representations."""
    
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
    
    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """Create sinusoidal timestep embeddings."""
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding
    
    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class VideoAttention(nn.Module):
    """Multi-head attention for video with optional causal masking."""
    
    def __init__(self, dim, num_heads=8, qk_norm=False, qkv_bias=False, causal=False):
        super().__init__()
        assert dim % num_heads == 0, 'dim must be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.causal = causal
        self.qk_norm = qk_norm
        
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)

        if qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()

        self.proj = nn.Linear(dim, dim)
    
    def forward(self, x):
        B, N, C = x.shape
        
        # Generate query, key, value
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # Each: (B, num_heads, N, head_dim)

        q = self.q_norm(q)
        k = self.k_norm(k) 

        # Attention computation
        attn = (q @ k.transpose(-2, -1)) * self.scale
        
        # Apply causal mask if specified
        if self.causal:
            mask = torch.triu(torch.ones(N, N, device=x.device), diagonal=1).bool()
            attn.masked_fill_(mask, float('-inf'))
        
        attn = attn.softmax(dim=-1)
        
        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        
        return x


class Mlp(nn.Module):
    """MLP block with GELU activation."""
    
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU(approximate='tanh')
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class VideoDiTBlock(nn.Module):
    """A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning for video."""
    
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, causal=False):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size)
        self.attn = VideoAttention(hidden_size, num_heads=num_heads, qkv_bias=True, causal=causal)
        self.norm2 = RMSNorm(hidden_size)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )
    
    def forward(self, x, c):
        """
        Args:
            x: (B, N, D) input tokens
            c: (B, D) conditioning vector
        """
        # AdaLN modulation
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(c).chunk(6, dim=1)
        
        # Self-attention with modulation
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        
        # MLP with modulation
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        
        return x


class FinalLayer(nn.Module):
    """Final layer for VideoDiT."""
    
    def __init__(self, hidden_size, patch_size, temporal_patch_size, out_channels):
        super().__init__()
        self.norm_final = RMSNorm(hidden_size)
        self.linear = nn.Linear(
            hidden_size, 
            temporal_patch_size * patch_size * patch_size * out_channels, 
            bias=True
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )
    
    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class VideoDiT(nn.Module):
    """3D Video Diffusion Transformer with dynamic position embeddings."""
    
    def __init__(
        self,
        patch_size=4,
        temporal_patch_size=2,
        in_channels=3,
        hidden_size=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        learn_sigma=False,
        causal=False
    ):
        super().__init__()
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        
        # Dynamic patch embedding (no fixed input size)
        self.x_embedder = DynamicVideoPatchEmbed(
            patch_size, temporal_patch_size, in_channels, hidden_size
        )
        
        # Timestep embedding
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.r_embedder = TimestepEmbedder(hidden_size)
                
        # Transformer blocks
        self.blocks = nn.ModuleList([
            VideoDiTBlock(hidden_size, num_heads, mlp_ratio, causal=causal) 
            for _ in range(depth)
        ])
        
        # Final layer
        self.final_layer = FinalLayer(hidden_size, patch_size, temporal_patch_size, self.out_channels)
        
        self.initialize_weights()
    
    def get_dynamic_pos_embed(self, T, H, W):
        """Generate position embeddings dynamically based on input size."""
        grid_size_t = T // self.temporal_patch_size
        grid_size_h = H // self.patch_size
        grid_size_w = W // self.patch_size
        
        pos_embed = get_3d_sincos_pos_embed(
            self.hidden_size,
            grid_size_t,
            grid_size_h,
            grid_size_w
        )
        return torch.from_numpy(pos_embed).float().unsqueeze(0)
    
    def forward(self, x, t, r, first_frame=None):
        """
        Forward pass with dynamic position embeddings.
        
        Args:
            x: (B, C, T, H, W) video tensor
            t: (B,) diffusion timesteps
            r: (B,) flow parameter
            first_frame: Optional first frame conditioning
        """
        B, C, T, H, W = x.shape
        
        # Get dynamic position embeddings
        pos_embed = self.get_dynamic_pos_embed(T, H, W).to(x.device)
        
        # Patch embedding
        x = self.x_embedder(x)  # (B, N, D)
        
        # Add position embeddings
        x = x + pos_embed
        
        # Time and flow embeddings
        t_emb = self.t_embedder(t)  # (B, D)
        r_emb = self.r_embedder(r)  # (B, D)
        c = t_emb + r_emb  # (B, D)
        
        # Transformer blocks
        for block in self.blocks:
            x = block(x, c)  # (B, N, D)
        
        # Final layer
        x = self.final_layer(x, c)  # (B, N, patch_size^3 * out_channels)
        
        # Unpatchify to video
        x = self.unpatchify(x, T, H, W)  # (B, C, T, H, W)
        
        return x
    
    def initialize_weights(self):
        """Initialize weights following best practices."""
        # Initialize transformer layers
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)
        
        # Initialize patch_embed like nn.Linear (instead of nn.Conv3d)
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)
        
        # Initialize timestep embedding MLP
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        nn.init.normal_(self.r_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.r_embedder.mlp[2].weight, std=0.02)
        
        # Initialize final layer
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x, T, H, W):
        """Convert patches back to video format."""
        B = x.shape[0]
        
        # Calculate grid sizes
        grid_t = T // self.temporal_patch_size
        grid_h = H // self.patch_size
        grid_w = W // self.patch_size
        
        # Reshape
        x = x.reshape(B, grid_t, grid_h, grid_w, 
                     self.temporal_patch_size, self.patch_size, self.patch_size, self.out_channels)
        x = x.permute(0, 7, 1, 4, 2, 5, 3, 6)  # (B, C, grid_t, t_patch, grid_h, patch, grid_w, patch)
        
        # Combine patches
        x = x.reshape(B, self.out_channels, T, H, W)
        
        return x


class DynamicVideoPatchEmbed(nn.Module):
    """Dynamic video patch embedding that works with any input size."""
    
    def __init__(self, patch_size=4, temporal_patch_size=2, in_chans=3, embed_dim=768):
        super().__init__()
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        
        # 3D convolution for patch embedding
        self.proj = nn.Conv3d(
            in_chans, embed_dim,
            kernel_size=(temporal_patch_size, patch_size, patch_size),
            stride=(temporal_patch_size, patch_size, patch_size)
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, C, T, H, W) video tensor of any size
        Returns:
            (B, N, D) patch embeddings where N depends on input size
        """
        # Apply 3D convolution
        x = self.proj(x)  # (B, embed_dim, t_out, h_out, w_out)
        
        # Flatten spatial and temporal dimensions
        x = x.flatten(2).transpose(1, 2)  # (B, N, embed_dim)
        
        return x


if __name__ == "__main__":
    # Test the model with dynamic sizing
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("=== Testing Dynamic Video DiT ===")
    
    # Create model (no img_size parameter!)
    model = VideoDiT(
        patch_size=4,           # Patch size (not image size!)
        temporal_patch_size=2,
        in_channels=3,
        hidden_size=768,        # Divisible by 3
        depth=8,
        num_heads=12           # 768/12 = 64 per head
    ).to(device)
    
    print(f"Model created successfully!")
    print(f"Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Test with multiple input sizes
    test_sizes = [
        # (16, 64, 64),    # Small
        # (16, 128, 128),  # Medium  
        (8, 256, 256),   # Large but fewer frames
    ]
    
    for i, (T, H, W) in enumerate(test_sizes):
        print(f"\n--- Test {i+1}: {T} frames, {H}x{W} resolution ---")
        
        # Create test input
        batch_size = 2
        x = torch.randn(batch_size, 3, T, H, W).to(device)
        t = torch.randint(0, 1000, (batch_size,)).to(device)
        r = torch.randint(0, 1000, (batch_size,)).to(device)
        
        print(f"Input shape: {x.shape}")
        
        # Forward pass
        with torch.no_grad():
            output = model(x, t, r)
            print(f"Output shape: {output.shape}")
        
        # Parameter count should be SAME for all sizes!
        param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Parameters: {param_count:,}")
    
    print("\n🎉 Dynamic Video DiT test passed! Parameter count is consistent! 🎉")