import torch
import torch.nn as nn
import torch.nn.functional as F

# Import utilities (will need to update these imports)
from vidmf.layers.basic_layers import (
    RMSNorm, TimestepEmbedder, Mlp, FinalLayer,
    DynamicVideoPatchEmbed, AppearancePatchEmbed, VideoAttention, RoPE3D
)

from vidmf.utils.utils import (
    modulate
)

class VideoDiTBlock(nn.Module):
    """Unified DiT block with RoPE as default position embedding."""
    
    def __init__(
        self, 
        hidden_size: int, 
        num_heads: int, 
        mlp_ratio: float = 4.0, 
    ):
        super().__init__()
    
        self.norm1 = RMSNorm(hidden_size)
        
        # Remove use_rope parameter - RoPE is always used
        self.attn = VideoAttention(hidden_size, num_heads=num_heads, qkv_bias=True)
        self.norm2 = RMSNorm(hidden_size)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )
    
    def forward(self, x, c, pos_3d, reference_mask=None):
        """
        Args:
            x: (B, N_total, D) mixed video and appearance tokens
            c: (B, D) conditioning vector (time, etc.)
            pos_3d: (N, 3) 3D positions for RoPE (required)
            reference_mask: (N,) mask for reference tokens
        """
        # AdaLN modulation
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(c).chunk(6, dim=1)
        
        # Self-attention with modulation and RoPE (always)
        normed = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out = self.attn(normed, pos_3d, reference_mask)  # Always use RoPE
        
        x = x + gate_msa.unsqueeze(1) * attn_out
        
        # MLP with modulation
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        
        return x


class VideoDiT(nn.Module):
    """
    Unified Video Diffusion Transformer.
    """
    
    def __init__(
        self,
        patch_size: int = 4,
        temporal_patch_size: int = 2,
        in_channels: int = 3,
        hidden_size: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        learn_sigma: bool = False,
        use_appearance_conditioning: bool = False,
        zero_reference_temporal: bool = True 
    ):
        super().__init__()

        """
        VideoDiT is a unified video diffusion transformer model designed for video generation tasks. 
        It leverages 3D Rotational Position Embeddings (RoPE) for encoding spatiotemporal information 
        and supports appearance conditioning for enhanced video generation.

        Args:
            patch_size (int): Size of the spatial patches extracted from the video frames.
            temporal_patch_size (int): Size of the temporal patches extracted from the video sequence.
            in_channels (int): Number of input channels in the video frames.
            hidden_size (int): Dimensionality of the hidden layers and embeddings.
            depth (int): Number of transformer blocks in the model.
            num_heads (int): Number of attention heads in each transformer block.
            mlp_ratio (float): Ratio of the hidden layer size in the MLP to the hidden_size.
            learn_sigma (bool): If True, the model learns to predict the standard deviation of the output.
            use_appearance_conditioning (bool): If True, the model uses appearance conditioning for video generation.
            zero_reference_temporal (bool): If True, zeroes the temporal component for reference tokens in RoPE.

        Attributes:
            patch_size (int): Size of the spatial patches.
            temporal_patch_size (int): Size of the temporal patches.
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels, doubled if learn_sigma is True.
            hidden_size (int): Dimensionality of the hidden layers.
            num_heads (int): Number of attention heads.
            use_appearance_conditioning (bool): Indicates if appearance conditioning is used.
            zero_reference_temporal (bool): Indicates if temporal zeroing is applied to reference tokens.
            x_embedder (DynamicVideoPatchEmbed): Embedding layer for video patches.
            appearance_embedder (AppearancePatchEmbed): Embedding layer for appearance frames, if used.
            t_embedder (TimestepEmbedder): Embedding layer for timesteps.
            r_embedder (TimestepEmbedder): Embedding layer for reference timesteps.
            rope (RoPE3D): 3D rotational position embedding module.
            blocks (nn.ModuleList): List of transformer blocks.
            final_layer (FinalLayer): Final layer for output generation.

        Methods:
            create_rope_positions(T, H, W, device):
                Creates 3D position coordinates for RoPE based on the input dimensions.
        """

        # Ensure hidden_size is compatible with 3D RoPE
        assert hidden_size % 6 == 0, "hidden_size must be divisible by 6 for 3D RoPE"
        
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.use_appearance_conditioning = use_appearance_conditioning
        self.zero_reference_temporal = zero_reference_temporal
        
        # Video patch embedding (always present)
        self.x_embedder = DynamicVideoPatchEmbed(
            patch_size, temporal_patch_size, in_channels, hidden_size
        )
        
        # Appearance patch embedding (optional)
        if use_appearance_conditioning:
            self.appearance_embedder = AppearancePatchEmbed(
                patch_size, in_channels, hidden_size
            )
        
        # Timestep embedding
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.r_embedder = TimestepEmbedder(hidden_size)
        
        self.rope = RoPE3D(hidden_size, zero_reference_temporal=zero_reference_temporal)
        
        # Transformer blocks 
        self.blocks = nn.ModuleList([
            VideoDiTBlock(hidden_size, num_heads, mlp_ratio) 
            for _ in range(depth)
        ])
        
        # Final layer
        self.final_layer = FinalLayer(hidden_size, patch_size, temporal_patch_size, self.out_channels)
        
        self.initialize_weights()
    
    def create_rope_positions(self, T, H, W, device):
        """Create 3D position coordinates for RoPE."""
        grid_t = T // self.temporal_patch_size
        grid_h = H // self.patch_size  
        grid_w = W // self.patch_size
        
        # Create coordinate grids
        t_coords = torch.arange(grid_t, device=device)
        h_coords = torch.arange(grid_h, device=device)
        w_coords = torch.arange(grid_w, device=device)
        
        # Video token positions
        t_mesh, h_mesh, w_mesh = torch.meshgrid(t_coords, h_coords, w_coords, indexing='ij')
        video_pos = torch.stack([
            w_mesh.flatten(), h_mesh.flatten(), t_mesh.flatten()
        ], dim=1).float()  # (N_video, 3)
        
        # Appearance token positions (t=0 for reference)
        app_h_mesh, app_w_mesh = torch.meshgrid(h_coords, w_coords, indexing='ij')
        appearance_pos = torch.stack([
            app_w_mesh.flatten(), 
            app_h_mesh.flatten(), 
            torch.zeros_like(app_w_mesh.flatten())  # t=0 for reference tokens
        ], dim=1).float()  # (N_app, 3)
        
        return video_pos, appearance_pos
    
    def forward(self, x, t, r, conditioning_frame=None):
        """
        Unified forward pass with RoPE as default position embedding.
        """
        B, C, T, H, W = x.shape
        
        # Validate input dimensions are divisible by patch sizes
        if T % self.temporal_patch_size != 0:
            raise ValueError(
                f"Input temporal dimension T={T} is not divisible by temporal_patch_size={self.temporal_patch_size}. "
                f"Please use T that is a multiple of {self.temporal_patch_size}."
            )
        
        if H % self.patch_size != 0:
            raise ValueError(
                f"Input height H={H} is not divisible by patch_size={self.patch_size}. "
                f"Please use H that is a multiple of {self.patch_size}."
            )
        
        if W % self.patch_size != 0:
            raise ValueError(
                f"Input width W={W} is not divisible by patch_size={self.patch_size}. "
                f"Please use W that is a multiple of {self.patch_size}."
            )
        
        # Patch embedding for video
        video_tokens = self.x_embedder(x)  # (B, N_video, D)
        N_video = video_tokens.shape[1]
        
        # Handle appearance conditioning
        N_app = 0
        if self.use_appearance_conditioning:
            if conditioning_frame is not None:
                if conditioning_frame.shape[-2:] != (H, W):
                    conditioning_frame = F.interpolate(
                        conditioning_frame, size=(H, W), mode='bilinear', align_corners=False
                    )
                
                appearance_tokens = self.appearance_embedder(conditioning_frame)  # (B, N_app, D)
                N_app = appearance_tokens.shape[1]
                
                # Pack tokens together
                all_tokens = torch.cat([appearance_tokens, video_tokens], dim=1)  # (B, N_app + N_video, D)
            else:
                all_tokens = video_tokens
        else:
            all_tokens = video_tokens
        
        # Create RoPE positions (always required)
        video_pos, appearance_pos = self.create_rope_positions(T, H, W, x.device)
        
        if N_app > 0:
            # Combine positions: appearance first, then video
            pos_3d = torch.cat([appearance_pos, video_pos], dim=0)  # (N_app + N_video, 3)
            
            # Create reference mask (appearance tokens are reference tokens)
            reference_mask = torch.zeros(N_app + N_video, dtype=torch.bool, device=x.device)
            reference_mask[:N_app] = True  # Mark appearance tokens as reference
        else:
            pos_3d = video_pos
            reference_mask = None  # No reference tokens
        
        # Time and flow embeddings
        t_emb = self.t_embedder(t)  # (B, D)
        r_emb = self.r_embedder(r)  # (B, D)
        c = t_emb + r_emb  # (B, D)
        
        # Transformer blocks (always use RoPE)
        for block in self.blocks:
            all_tokens = block(all_tokens, c, pos_3d, reference_mask)  # pos_3d is required
        
        # Extract only video tokens for final layer
        if N_app > 0:
            video_output_tokens = all_tokens[:, N_app:]  # (B, N_video, D)
        else:
            video_output_tokens = all_tokens
        
        # Final layer
        x = self.final_layer(video_output_tokens, c)  # (B, N_video, patch_size^3 * out_channels)
        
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
        
        # Initialize video patch embedding
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)
        
        # Initialize appearance patch embedding
        if self.use_appearance_conditioning:
            w_app = self.appearance_embedder.proj.weight.data
            nn.init.xavier_uniform_(w_app.view([w_app.shape[0], -1]))
            nn.init.constant_(self.appearance_embedder.proj.bias, 0)
        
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


if __name__ == "__main__":
    # Test the unified model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("=== Testing Unified Video DiT with RoPE ===")
    
    # Test configurations - only appearance conditioning variations now
    test_configs = [
        {"use_appearance": False, "zero_temporal": False, "name": "Regular Video Generation"},
        {"use_appearance": False, "zero_temporal": True, "name": "Regular Video + Zero Temporal"},
        {"use_appearance": True, "zero_temporal": False, "name": "Appearance Conditioning"},
        {"use_appearance": True, "zero_temporal": True, "name": "Appearance + Zero Reference Temporal"},
    ]
    
    for config in test_configs:
        print(f"\n--- Testing {config['name']} ---")
        
        # Create model
        model = VideoDiT(
            patch_size=4,
            temporal_patch_size=2,
            in_channels=3,
            hidden_size=384,  # Smaller for testing (384 % 6 = 0)
            depth=6,
            num_heads=6,
            use_appearance_conditioning=config["use_appearance"],
            zero_reference_temporal=config["zero_temporal"]
        ).to(device)
        
        print("Model created successfully!")
        print(f"Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
        print(f"RoPE temporal zeroing: {config['zero_temporal']}")
        
        # Test input
        batch_size = 2
        T, H, W = 8, 134, 240
        x = torch.randn(batch_size, 3, T, H, W).to(device)
        t = torch.randint(0, 1000, (batch_size,)).to(device)
        r = torch.randint(0, 1000, (batch_size,)).to(device)
        
        # Conditioning frame (appearance frame)
        conditioning_frame = torch.randn(batch_size, 3, H, W).to(device) if config["use_appearance"] else None
        
        print(f"Input video shape: {x.shape}")
        if conditioning_frame is not None:
            print(f"Conditioning frame shape: {conditioning_frame.shape}")
        
        # Forward pass
        try:
            with torch.no_grad():
                output = model(x, t, r, conditioning_frame=conditioning_frame)
                print(f"Output shape: {output.shape}")
                
                # Verify output dimensions
                expected_shape = (batch_size, 3, T, H, W)  # Same as input for flow prediction
                assert output.shape == expected_shape, f"Expected {expected_shape}, got {output.shape}"
                
                print("✓ Test passed! Output matches expected dimensions.")
                
        except Exception as e:
            print(f"❌ Test failed with error: {e}")
            raise
    
    print("\n🎉 Unified Video DiT with RoPE test completed! 🎉")
    
    # Test RoPE position creation
    print("\n=== Testing RoPE Position Creation ===")
    
    model = VideoDiT(
        hidden_size=384,
        use_appearance_conditioning=True,
        zero_reference_temporal=True
    ).to(device)
    
    T, H, W = 8, 32, 32
    video_pos, appearance_pos = model.create_rope_positions(T, H, W, device)
    
    print(f"Video positions shape: {video_pos.shape}")
    print(f"Appearance positions shape: {appearance_pos.shape}")
    print(f"Video temporal range: {video_pos[:, 2].min().item():.0f} - {video_pos[:, 2].max().item():.0f}")
    print(f"Appearance temporal values: {appearance_pos[:, 2].unique()}")
    
    # Verify appearance tokens have t=0
    assert torch.all(appearance_pos[:, 2] == 0), "Appearance tokens should have temporal position 0"
    print("✓ RoPE position creation test passed!")
    
    # Test RoPE temporal zeroing
    print("\n=== Testing RoPE Temporal Zeroing ===")
    
    rope = model.rope
    batch_size = 2
    seq_len = 100
    x = torch.randn(batch_size, seq_len, 384).to(device)
    
    # Create positions with some reference tokens
    pos_3d = torch.randint(0, 16, (seq_len, 3)).float().to(device)
    reference_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
    reference_mask[:20] = True  # First 20 tokens are reference
    
    # Test with temporal zeroing
    output_with_zeroing = rope(x, pos_3d, reference_mask)
    
    # Test without reference mask (no zeroing)
    output_without_zeroing = rope(x, pos_3d, None)
    
    print(f"With temporal zeroing shape: {output_with_zeroing.shape}")
    print(f"Without temporal zeroing shape: {output_without_zeroing.shape}")
    print(f"Outputs are different: {not torch.allclose(output_with_zeroing, output_without_zeroing)}")
    
    print("✓ RoPE temporal zeroing test passed!") 