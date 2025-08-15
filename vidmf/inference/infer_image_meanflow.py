# Standard library imports
import os
import argparse
import math
from tqdm import tqdm

# Third-party imports
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from timm.models.vision_transformer import PatchEmbed, Mlp, Attention
from torchvision.utils import save_image

# =================================================================================
# NOTE: The classes below (Normalizer, MeanFlow, DiT components, MFDiT) are 
# duplicated from the training script. Consider refactoring to import from 
# vidmf.models instead to maintain consistency and avoid code duplication.
# =================================================================================


class Normalizer:
    def __init__(self, mode="minmax", mean=None, std=None):
        assert mode in ["minmax", "mean_std"]
        self.mode, self.mean, self.std = mode, mean, std
        if mode == "mean_std":
            self.mean = torch.tensor(mean).view(1, -1, 1, 1)
            self.std = torch.tensor(std).view(1, -1, 1, 1)

    def norm(self, x):
        if self.mode == "minmax":
            return x * 2 - 1
        return (x - self.mean.to(x.device)) / self.std.to(x.device)

    def unnorm(self, x):
        if self.mode == "minmax":
            return ((x.clip(-1, 1)) + 1) * 0.5
        return x * self.std.to(x.device) + self.mean.to(x.device)


class MeanFlow:
    def __init__(
        self, num_classes=10, normalizer=["minmax", None, None], cfg_scale=4.0
    ):
        self.num_classes = num_classes
        self.normer = Normalizer(
            mode=normalizer[0], mean=normalizer[1], std=normalizer[2]
        )
        self.w = cfg_scale

    @torch.no_grad()
    def sample(self, model, c, sample_steps=5, device="cuda"):
        model.eval()
        z = torch.randn(c.shape[0], 3, 32, 32, device=device)
        t_vals = torch.linspace(1.0, 0.0, sample_steps + 1, device=device)
        for i in tqdm(range(sample_steps), desc="Sampling", leave=False, ncols=80):
            t = torch.full((z.size(0),), t_vals[i], device=device)
            r = torch.full((z.size(0),), t_vals[i + 1], device=device)
            t_, r_ = t.view(-1, 1, 1, 1), r.view(-1, 1, 1, 1)
            uncond = torch.full_like(c, self.num_classes)
            u_cond = model(z, t, r, c)
            u_uncond = model(z, t, r, uncond)
            v = u_uncond + self.w * (u_cond - u_uncond)
            z = z - (t_ - r_) * v
        return self.normer.unnorm(z)


def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    grid_h, grid_w = np.arange(grid_size, dtype=np.float32), np.arange(
        grid_size, dtype=np.float32
    )
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0)
    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate(
            [np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0
        )
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    emb_h, emb_w = get_1d_sincos_pos_embed_from_grid(
        embed_dim // 2, grid[0]
    ), get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def modulate(x, scale, shift):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale, self.g = dim**0.5, nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.scale * self.g


class TimestepEmbedder(nn.Module):
    def __init__(self, dim, nfreq=256):
        super().__init__()
        self.mlp, self.nfreq = (
            nn.Sequential(nn.Linear(nfreq, dim), nn.SiLU(), nn.Linear(dim, dim)),
            nfreq,
        )

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(half, dtype=torch.float32) / half
        ).to(t.device)
        args = t[:, None].float() * freqs[None]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    def forward(self, t):
        return self.mlp(self.timestep_embedding(t * 1000, self.nfreq))


class LabelEmbedder(nn.Module):
    def __init__(self, num_classes, dim):
        super().__init__()
        self.embedding = nn.Embedding(num_classes + 1, dim)

    def forward(self, labels):
        return self.embedding(labels)


class DiTBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1, self.attn, self.norm2, self.mlp, self.adaLN_modulation = (
            RMSNorm(dim),
            Attention(dim, num_heads=num_heads, qkv_bias=True),
            RMSNorm(dim),
            Mlp(
                in_features=dim,
                hidden_features=int(dim * mlp_ratio),
                act_layer=lambda: nn.GELU(approximate="tanh"),
            ),
            nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim)),
        )
        self.attn.fused_attn = False

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        x = x + gate_msa.unsqueeze(1) * self.attn(
            modulate(self.norm1(x), scale_msa, shift_msa)
        )
        x = x + gate_mlp.unsqueeze(1) * self.mlp(
            modulate(self.norm2(x), scale_mlp, shift_mlp)
        )
        return x


class FinalLayer(nn.Module):
    def __init__(self, dim, patch_size, out_dim):
        super().__init__()
        self.norm_final, self.linear, self.adaLN_modulation = (
            RMSNorm(dim),
            nn.Linear(dim, patch_size * patch_size * out_dim),
            nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim)),
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x)


class MFDiT(nn.Module):
    def __init__(
        self,
        input_size=32,
        patch_size=2,
        in_channels=3,
        dim=768,
        depth=12,
        num_heads=12,
        num_classes=10,
    ):
        super().__init__()
        (
            self.in_channels,
            self.out_channels,
            self.patch_size,
            self.num_heads,
            self.num_classes,
        ) = (in_channels, in_channels, patch_size, num_heads, num_classes)
        (
            self.x_embedder,
            self.t_embedder,
            self.r_embedder,
            self.y_embedder,
            self.pos_embed,
            self.blocks,
            self.final_layer,
        ) = (
            PatchEmbed(input_size, patch_size, in_channels, dim),
            TimestepEmbedder(dim),
            TimestepEmbedder(dim),
            LabelEmbedder(num_classes, dim) if num_classes is not None else None,
            nn.Parameter(
                torch.zeros(1, (input_size // patch_size) ** 2, dim),
                requires_grad=False,
            ),
            nn.ModuleList([DiTBlock(dim, num_heads) for _ in range(depth)]),
            FinalLayer(dim, patch_size, self.out_channels),
        )
        self.initialize_weights()

    def initialize_weights(self):
        self.apply(
            lambda m: isinstance(m, nn.Linear)
            and (
                torch.nn.init.xavier_uniform_(m.weight),
                m.bias is not None and nn.init.constant_(m.bias, 0),
            )
        )
        pos_embed = get_2d_sincos_pos_embed(
            self.pos_embed.shape[-1], int(self.x_embedder.num_patches**0.5)
        )
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        if self.y_embedder:
            nn.init.normal_(self.y_embedder.embedding.weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        c, p, h = (
            self.out_channels,
            self.x_embedder.patch_size[0],
            int(x.shape[1] ** 0.5),
        )
        x = x.reshape(x.shape[0], h, h, p, p, c)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(x.shape[0], c, h * p, h * p)

    def forward(self, x, t, r, y=None):
        x = self.x_embedder(x) + self.pos_embed
        c = self.t_embedder(t) + self.r_embedder(r)
        if self.y_embedder:
            c = c + self.y_embedder(y)
        for block in self.blocks:
            x = block(x, c)
        x = self.final_layer(x, c)
        return self.unpatchify(x)


# --- Inference Script ---
def main():
    parser = argparse.ArgumentParser(
        description="Generate images using a trained MeanFlow DiT model."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the model checkpoint file.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=10,
        help="Number of samples to generate per class.",
    )
    parser.add_argument(
        "--steps", type=int, default=20, help="Number of sampling steps."
    )
    parser.add_argument(
        "--cfg_scale", type=float, default=4.0, help="Classifier-Free Guidance scale."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="inference_results",
        help="Directory to save generated images.",
    )
    args = parser.parse_args()

    # Configuration
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    IMG_SIZE, PATCH_SIZE, IN_CHANNELS, NUM_CLASSES = 32, 4, 3, 10
    MODEL_DIM, MODEL_DEPTH, MODEL_HEADS = 384, 12, 6

    os.makedirs(args.output_dir, exist_ok=True)

    # Load Model
    model = MFDiT(
        input_size=IMG_SIZE,
        patch_size=PATCH_SIZE,
        in_channels=IN_CHANNELS,
        dim=MODEL_DIM,
        depth=MODEL_DEPTH,
        num_heads=MODEL_HEADS,
        num_classes=NUM_CLASSES,
    ).to(DEVICE)

    print(f"Loading checkpoint from: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=DEVICE, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    print("Checkpoint loaded successfully.")

    # Setup MeanFlow for sampling
    mean_flow = MeanFlow(
        num_classes=NUM_CLASSES,
        normalizer=["minmax", None, None],
        cfg_scale=args.cfg_scale,
    )

    # Generate images
    print(
        f"Generating {args.num_samples} samples for each of the {NUM_CLASSES} classes..."
    )
    labels_to_sample = torch.arange(NUM_CLASSES, device=DEVICE).repeat(args.num_samples)

    generated_images = mean_flow.sample(
        model, labels_to_sample, sample_steps=args.steps, device=DEVICE
    )

    # Save the grid of images
    output_filename = f"generated_samples_s{args.steps}_w{args.cfg_scale}.png"
    save_path = os.path.join(args.output_dir, output_filename)
    save_image(generated_images, save_path, nrow=args.num_samples)
    print(f"Saved generated image grid to {save_path}")


if __name__ == "__main__":
    main()
