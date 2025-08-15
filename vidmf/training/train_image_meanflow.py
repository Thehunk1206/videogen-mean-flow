# Standard library imports
import os
import argparse
import math
from functools import partial

# Third-party imports
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision.utils import save_image
import numpy as np
from timm.models.vision_transformer import PatchEmbed, Mlp, Attention
from tqdm import tqdm

# Remove hardcoded CUDA device setting - should be configurable
# os.environ["CUDA_VISIBLE_DEVICES"] = "7"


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


def stopgrad(x):
    return x.detach()


def adaptive_l2_loss(error, gamma=0.5, c=1e-3):
    delta_sq = torch.mean(error**2, dim=(1, 2, 3), keepdim=False)
    p = 1.0 - gamma
    w = 1.0 / (delta_sq + c).pow(p)
    loss = delta_sq
    return (stopgrad(w) * loss).mean()


class MeanFlow:
    def __init__(
        self,
        num_classes=10,
        normalizer=["minmax", None, None],
        flow_ratio=0.50,
        time_dist=["lognorm", -0.4, 1.0],
        cfg_ratio=0.10,
        cfg_scale=4.0,
    ):
        (
            self.num_classes,
            self.normer,
            self.flow_ratio,
            self.time_dist,
            self.cfg_ratio,
            self.w,
        ) = (
            num_classes,
            Normalizer(mode=normalizer[0], mean=normalizer[1], std=normalizer[2]),
            flow_ratio,
            time_dist,
            cfg_ratio,
            cfg_scale,
        )

    def sample_t_r(self, batch_size, device):
        if self.time_dist[0] == "lognorm":
            mu, sigma = self.time_dist[-2], self.time_dist[-1]
            samples = 1 / (
                1
                + np.exp(
                    -(np.random.randn(batch_size, 2).astype(np.float32) * sigma + mu)
                )
            )
        else:
            samples = np.random.rand(batch_size, 2).astype(np.float32)
        t, r = np.maximum(samples[:, 0], samples[:, 1]), np.minimum(
            samples[:, 0], samples[:, 1]
        )
        indices = np.random.permutation(batch_size)[: int(self.flow_ratio * batch_size)]
        r[indices] = t[indices]
        return torch.tensor(t, device=device), torch.tensor(r, device=device)

    def loss(self, model, x, c=None):
        b, _, _, _ = x.shape
        device = x.device
        t, r = self.sample_t_r(b, device)
        t_, r_ = t.view(b, 1, 1, 1), r.view(b, 1, 1, 1)
        e = torch.randn_like(x)
        x_norm = self.normer.norm(x)
        z = (1 - t_) * x_norm + t_ * e
        v = e - x_norm
        if c is not None:
            uncond = torch.full_like(c, self.num_classes)
            cfg_mask = torch.rand(c.shape, device=device) < self.cfg_ratio
            c = torch.where(cfg_mask, uncond, c)
            with torch.no_grad():
                u_t = model(z, t, t, uncond)
            v_hat = self.w * v + (1 - self.w) * u_t
        else:
            v_hat = v
        model_partial = partial(model, y=c)

        def model_fn(z, t, r):
            return model_partial(z, t, r)

        u, dudt = torch.autograd.functional.jvp(
            model_fn,
            (z, t, r),
            (v_hat, torch.ones_like(t), torch.zeros_like(r)),
            create_graph=True,
        )
        u_tgt = v_hat - (t_ - r_) * dudt
        error = u - stopgrad(u_tgt)
        loss = adaptive_l2_loss(error)
        mse_val = (stopgrad(error) ** 2).mean()
        return loss, mse_val

    @torch.no_grad()
    def sample(self, model, c, sample_steps=1, device="cuda"):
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
        model.train()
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


# --- Checkpointing Functions ---
def save_checkpoint(model, optimizer, scheduler, epoch, loss, checkpoint_dir):
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)

    checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch}.pth")

    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "loss": loss,
    }

    torch.save(state, checkpoint_path)
    print(f"Saved checkpoint to {checkpoint_path}")

    # Save the latest model for easy access
    latest_path = os.path.join(checkpoint_dir, "checkpoint_latest.pth")
    torch.save(state, latest_path)


def load_checkpoint(model, optimizer, scheduler, checkpoint_path, device):
    if not os.path.exists(checkpoint_path):
        print(f"No checkpoint found at {checkpoint_path}, starting from scratch.")
        return 0, 0.0  # start_epoch, initial_loss

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    start_epoch = checkpoint["epoch"] + 1
    loss = checkpoint["loss"]

    print(
        f"Loaded checkpoint from {checkpoint_path}. Resuming from epoch {start_epoch}."
    )
    return start_epoch, loss


# --- Main Training Script ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train a DiT model with MeanFlow on CIFAR-10."
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to the checkpoint to resume from.",
    )
    args = parser.parse_args()

    # Configuration
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    IMG_SIZE, PATCH_SIZE, IN_CHANNELS, NUM_CLASSES = 32, 4, 3, 10
    MODEL_DIM, MODEL_DEPTH, MODEL_HEADS = 384, 12, 6
    NUM_EPOCHS, LEARNING_RATE, BATCH_SIZE = 2500, 1e-4, 256
    SAMPLE_STEPS, CFG_SCALE = 2, 2.0

    # Directories
    RESULTS_DIR = "cifar10_dit_results"
    CHECKPOINT_DIR = "cifar10_dit_checkpoints"
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # Dataset
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    # Model and MeanFlow setup
    model = MFDiT(
        input_size=IMG_SIZE,
        patch_size=PATCH_SIZE,
        in_channels=IN_CHANNELS,
        dim=MODEL_DIM,
        depth=MODEL_DEPTH,
        num_heads=MODEL_HEADS,
        num_classes=NUM_CLASSES,
    ).to(DEVICE)
    mean_flow = MeanFlow(
        num_classes=NUM_CLASSES, normalizer=["minmax", None, None], cfg_scale=CFG_SCALE
    )
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=len(train_loader) * NUM_EPOCHS
    )

    # Load from checkpoint if provided
    start_epoch = 0
    if args.resume:
        start_epoch, _ = load_checkpoint(
            model, optimizer, scheduler, args.resume, DEVICE
        )

    print(
        f"Model has {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable parameters."
    )
    print(f"Training on {DEVICE} from epoch {start_epoch} to {NUM_EPOCHS}...")

    for epoch in range(start_epoch, NUM_EPOCHS):
        moving_avg_loss = 0.0
        pbar = tqdm(
            enumerate(train_loader),
            total=len(train_loader),
            desc=f"Epoch {epoch+1}/{NUM_EPOCHS}",
        )
        for i, (images, labels) in pbar:
            optimizer.zero_grad(set_to_none=True)
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            loss, mse_val = mean_flow.loss(model, images, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            moving_avg_loss = (
                0.9 * moving_avg_loss + 0.1 * mse_val.item()
                if i > 0
                else mse_val.item()
            )
            pbar.set_postfix(avg_loss=f"{moving_avg_loss:.4f}")

        # Sampling
        if (epoch + 1) % 10 == 0 or epoch == NUM_EPOCHS - 1:
            print(f"\n--- Sampling at end of epoch {epoch+1} ---")
            labels_to_sample = torch.arange(NUM_CLASSES, device=DEVICE).repeat(10)
            generated_images = mean_flow.sample(
                model, labels_to_sample, sample_steps=SAMPLE_STEPS, device=DEVICE
            )
            save_path = os.path.join(RESULTS_DIR, f"epoch_{epoch+1:03d}.png")
            save_image(generated_images, save_path, nrow=10)
            print(f"Saved sample grid to {save_path}")

        # Checkpointing
        if (epoch + 1) % 20 == 0 or epoch == NUM_EPOCHS - 1:
            save_checkpoint(
                model, optimizer, scheduler, epoch, moving_avg_loss, CHECKPOINT_DIR
            )

    print("Training finished!")
