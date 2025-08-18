import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from vidmf.utils.utils import modulate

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


# ==================== Patch Embedding ====================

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


class AppearancePatchEmbed(nn.Module):
    """2D patch embedding for appearance frame."""
    
    def __init__(self, patch_size=4, in_chans=3, embed_dim=768):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) appearance frame
        Returns:
            (B, N, D) patch embeddings where N = (H//patch_size) * (W//patch_size)
        """
        x = self.proj(x)  # (B, embed_dim, H', W')
        x = x.flatten(2).transpose(1, 2)  # (B, N, embed_dim)
        return x


# ==================== RoPE Implementation ====================

def rotate_half(x):
    """Rotate half of the hidden dimensions of the input."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    """Apply rotary position embedding to query and key tensors."""
    q_rot = q * cos + rotate_half(q) * sin
    k_rot = k * cos + rotate_half(k) * sin
    return q_rot, k_rot


class RoPE3D(nn.Module):
    """
    3D Rotational Position Embeddings (RoPE) for video data.
    
    Based on the rotary embedding approach with support for:
    - 3D position encoding (width, height, time)
    - Temporal component zeroing for reference tokens (OmniHuman approach)
    - Proper rotary transformations instead of additive embeddings
    
    Reference: https://github.com/lucidrains/rotary-embedding-torch
    """
    
    def __init__(
        self, 
        dim, 
        max_seq_len=10000, 
        base=10000,
        zero_reference_temporal=False
    ):
        super().__init__()
        assert dim % 6 == 0, "Dimension must be divisible by 6 for 3D RoPE (2 dimensions per axis)"
        
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        self.zero_reference_temporal = zero_reference_temporal
        
        # Split dimensions for each axis (w, h, t)
        self.dim_per_axis = dim // 3  # Each axis gets equal dimensions
        assert self.dim_per_axis % 2 == 0, "Dimension per axis must be even for rotation pairs"
        
        # Create inverse frequency for each dimension
        self.inv_freq = self._create_inv_freq(self.dim_per_axis)
        self.register_buffer('_inv_freq', self.inv_freq, persistent=False)
    
    def _create_inv_freq(self, dim):
        """Create inverse frequencies for rotary embedding."""
        # Use the standard RoPE frequency formula
        freq_seq = torch.arange(0, dim, 2, dtype=torch.float32)
        inv_freq = 1.0 / (self.base ** (freq_seq / dim))
        return inv_freq
    
    def _compute_freqs(self, positions, inv_freq):
        """Compute frequencies for given positions."""
        # positions: (seq_len,), inv_freq: (dim//2,)
        freqs = torch.einsum('i,j->ij', positions.float(), inv_freq)  # (seq_len, dim//2)
        # Create cos and sin
        cos = freqs.cos()  # (seq_len, dim//2)
        sin = freqs.sin()  # (seq_len, dim//2)
        
        # Duplicate to match rotation pairs
        cos = torch.cat([cos, cos], dim=-1)  # (seq_len, dim)
        sin = torch.cat([sin, sin], dim=-1)  # (seq_len, dim)
        
        return cos, sin
    
    def forward(self, x, pos_3d, reference_mask=None):
        """
        Apply 3D rotary position embeddings to input tensor.
        
        Args:
            x: (B, N, D) input tensor
            pos_3d: (N, 3) positions [w, h, t] for each token
            reference_mask: (N,) boolean mask where True indicates reference tokens
        
        Returns:
            x: (B, N, D) tensor with rotary position embeddings applied
        """
        B, N, D = x.shape
        device = x.device
        
        # Extract positions for each dimension
        pos_w = pos_3d[:, 0]  # (N,)
        pos_h = pos_3d[:, 1]  # (N,)
        pos_t = pos_3d[:, 2]  # (N,)
        
        # Zero temporal positions for reference tokens if enabled
        if self.zero_reference_temporal and reference_mask is not None:
            pos_t = pos_t * (~reference_mask).float()
        
        # Move inverse frequency to device
        inv_freq = self._inv_freq.to(device)
        
        # Compute rotary embeddings for each dimension
        cos_w, sin_w = self._compute_freqs(pos_w, inv_freq)  # (N, dim_per_axis)
        cos_h, sin_h = self._compute_freqs(pos_h, inv_freq)  # (N, dim_per_axis)
        cos_t, sin_t = self._compute_freqs(pos_t, inv_freq)  # (N, dim_per_axis)
        
        # Concatenate along feature dimension
        cos_all = torch.cat([cos_w, cos_h, cos_t], dim=-1)  # (N, D)
        sin_all = torch.cat([sin_w, sin_h, sin_t], dim=-1)  # (N, D)
        
        # Expand for batch dimension
        cos_all = cos_all.unsqueeze(0).expand(B, -1, -1)  # (B, N, D)
        sin_all = sin_all.unsqueeze(0).expand(B, -1, -1)  # (B, N, D)
        
        # Apply rotary position embedding
        x_rot = x * cos_all + rotate_half(x) * sin_all
        
        return x_rot
    
    def apply_to_qk(self, q, k, pos_3d, reference_mask=None):
        """
        Apply rotary position embeddings to query and key tensors.
        
        This is the preferred method for attention mechanisms.
        
        Args:
            q: (B, H, N, D_head) query tensor
            k: (B, H, N, D_head) key tensor  
            pos_3d: (N, 3) positions [w, h, t] for each token
            reference_mask: (N,) boolean mask where True indicates reference tokens
        
        Returns:
            q_rot, k_rot: Rotated query and key tensors
        """
        B, H, N, D_head = q.shape
        device = q.device
        
        # Check dimension compatibility
        total_dim = H * D_head
        assert total_dim == self.dim, f"Total dimension {total_dim} doesn't match RoPE dim {self.dim}"
        
        # Extract positions for each dimension
        pos_w = pos_3d[:, 0]  # (N,)
        pos_h = pos_3d[:, 1]  # (N,)
        pos_t = pos_3d[:, 2]  # (N,)
        
        # Zero temporal positions for reference tokens if enabled
        if self.zero_reference_temporal and reference_mask is not None:
            pos_t = pos_t * (~reference_mask).float()
        
        # Move inverse frequency to device
        inv_freq = self._inv_freq.to(device)
        
        # Compute rotary embeddings for each dimension
        cos_w, sin_w = self._compute_freqs(pos_w, inv_freq)  # (N, dim_per_axis)
        cos_h, sin_h = self._compute_freqs(pos_h, inv_freq)  # (N, dim_per_axis)
        cos_t, sin_t = self._compute_freqs(pos_t, inv_freq)  # (N, dim_per_axis)
        
        # Concatenate along feature dimension
        cos_all = torch.cat([cos_w, cos_h, cos_t], dim=-1)  # (N, D)
        sin_all = torch.cat([sin_w, sin_h, sin_t], dim=-1)  # (N, D)
        
        # Reshape to match attention heads
        cos_all = cos_all.view(N, H, D_head).transpose(0, 1)  # (H, N, D_head)
        sin_all = sin_all.view(N, H, D_head).transpose(0, 1)  # (H, N, D_head)
        
        # Expand for batch dimension
        cos_all = cos_all.unsqueeze(0).expand(B, -1, -1, -1)  # (B, H, N, D_head)
        sin_all = sin_all.unsqueeze(0).expand(B, -1, -1, -1)  # (B, H, N, D_head)
        
        # Apply rotary position embedding
        q_rot = q * cos_all + rotate_half(q) * sin_all
        k_rot = k * cos_all + rotate_half(k) * sin_all
        
        return q_rot, k_rot


# class VideoAttentionWithRoPE(nn.Module):
#     """
#     Multi-head attention for video with proper RoPE integration.
#     """
    
#     def __init__(self, dim, num_heads=8, qkv_bias=False, causal=False, use_rope=True):
#         super().__init__()
#         assert dim % num_heads == 0, 'dim must be divisible by num_heads'
#         self.num_heads = num_heads
#         self.head_dim = dim // num_heads
#         self.scale = self.head_dim ** -0.5
#         self.causal = causal
#         self.use_rope = use_rope
        
#         self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
#         self.proj = nn.Linear(dim, dim)
        
#         if use_rope:
#             self.rope = RoPE3D(dim, zero_reference_temporal=True)
    
#     def forward(self, x, pos_3d=None, reference_mask=None):
#         """
#         Args:
#             x: (B, N, C) input tokens
#             pos_3d: (N, 3) 3D positions for RoPE
#             reference_mask: (N,) mask for reference tokens
#         """
#         B, N, C = x.shape
        
#         # Generate query, key, value
#         qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
#         q, k, v = qkv.unbind(0)  # Each: (B, num_heads, N, head_dim)
        
#         # Apply RoPE if enabled
#         if self.use_rope and pos_3d is not None:
#             q, k = self.rope.apply_to_qk(q, k, pos_3d, reference_mask)
        
#         # Attention computation
#         attn = (q @ k.transpose(-2, -1)) * self.scale
        
#         # Apply causal mask if specified
#         if self.causal:
#             mask = torch.triu(torch.ones(N, N, device=x.device), diagonal=1).bool()
#             attn.masked_fill_(mask, float('-inf'))
        
#         attn = attn.softmax(dim=-1)
        
#         # Apply attention to values
#         x = (attn @ v).transpose(1, 2).reshape(B, N, C)
#         x = self.proj(x)
        
#         return x
    


class VideoAttention(nn.Module):
    """Multi-head attention for video with RoPE as default position embedding."""
    
    def __init__(self, dim, num_heads=8, qk_norm=True, qkv_bias=False):
        super().__init__()
        assert dim % num_heads == 0, 'dim must be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qk_norm = qk_norm
        
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)

        if qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()

        self.proj = nn.Linear(dim, dim)

        # RoPE is always used
        self.rope = RoPE3D(dim, zero_reference_temporal=True)
    
    def forward(self, x, pos_3d, reference_mask=None):
        """
        Args:
            x: (B, N, C) input tokens
            pos_3d: (N, 3) 3D positions for RoPE (required)
            reference_mask: (N,) mask for reference tokens
        """
        B, N, C = x.shape
        
        # Generate query, key, value
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # Each: (B, num_heads, N, head_dim)

        q = self.q_norm(q)
        k = self.k_norm(k) 

        # Always apply RoPE
        q, k = self.rope.apply_to_qk(q, k, pos_3d, reference_mask)

        # Attention computation
        attn = (q @ k.transpose(-2, -1)) * self.scale
        
        attn = attn.softmax(dim=-1)
        
        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        
        return x


if __name__ == "__main__":
    # Test the RoPE3D implementation
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("=== Testing 3D RoPE Implementation ===")
    
    # Test parameters
    batch_size = 2
    seq_len = 64
    dim = 384  # Must be divisible by 6
    
    # Create RoPE
    rope = RoPE3D(dim=dim, zero_reference_temporal=True).to(device)
    
    # Create test data
    x = torch.randn(batch_size, seq_len, dim).to(device)
    
    # Create 3D positions
    pos_3d = torch.randint(0, 16, (seq_len, 3)).to(device).float()
    
    # Create reference mask (first 16 tokens are reference)
    reference_mask = torch.zeros(seq_len, dtype=torch.bool).to(device)
    reference_mask[:16] = True
    
    print(f"Input shape: {x.shape}")
    print(f"Position shape: {pos_3d.shape}")
    print(f"Reference mask shape: {reference_mask.shape}")
    print(f"Reference tokens: {reference_mask.sum().item()}")
    
    # Test forward pass
    with torch.no_grad():
        output = rope(x, pos_3d, reference_mask)
        print(f"Output shape: {output.shape}")
        print(f"✓ Basic RoPE test passed!")
        
        # Test attention with RoPE
        attention = VideoAttention(dim=dim, num_heads=6).to(device)
        attn_output = attention(x, pos_3d, reference_mask)
        print(f"Attention output shape: {attn_output.shape}")
        print(f"✓ Attention with RoPE test passed!")
    
    print("\n🎉 3D RoPE implementation test completed! 🎉")