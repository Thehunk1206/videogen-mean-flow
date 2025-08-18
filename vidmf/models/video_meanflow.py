import torch
import torch.nn.functional as F
import numpy as np
from functools import partial
from tqdm import tqdm


def stopgrad(x):
    """Stop gradient computation."""
    return x.detach()


def adaptive_l2_loss(error, gamma=0.5, c=1e-3):
    """Adaptive L2 loss function."""
    # For video: error shape is (B, C, T, H, W)
    delta_sq = torch.mean(error**2, dim=(1, 2, 3, 4), keepdim=False)  # (B,)
    p = 1.0 - gamma
    w = 1.0 / (delta_sq + c).pow(p)
    loss = delta_sq
    return (stopgrad(w) * loss).mean()


class VideoNormalizer:
    """Video normalization utility."""
    
    def __init__(self, mode="minmax", mean=None, std=None):
        assert mode in ["minmax", "mean_std"]
        self.mode = mode
        self.mean = mean
        self.std = std
        
        if mode == "mean_std" and mean is not None and std is not None:
            # For video: (1, C, 1, 1, 1) to broadcast over (B, C, T, H, W)
            self.mean = torch.tensor(mean).view(1, -1, 1, 1, 1)
            self.std = torch.tensor(std).view(1, -1, 1, 1, 1)
    
    def norm(self, x):
        """Normalize video to [-1, 1] or standardize."""
        if self.mode == "minmax":
            return x * 2 - 1  # [0, 1] -> [-1, 1]
        elif self.mode == "mean_std":
            return (x - self.mean.to(x.device)) / self.std.to(x.device)
        return x
    
    def unnorm(self, x):
        """Unnormalize video back to [0, 1] or destandardize."""
        if self.mode == "minmax":
            return ((x.clip(-1, 1)) + 1) * 0.5  # [-1, 1] -> [0, 1]
        elif self.mode == "mean_std":
            return x * self.std.to(x.device) + self.mean.to(x.device)
        return x


class VideoMeanFlow:
    """
    MeanFlow for video generation with first frame conditioning.
    Adapted from the original MeanFlow for video data.
    """
    
    def __init__(
        self,
        normalizer=["minmax", None, None],
        flow_ratio=0.50,
        time_dist=["lognorm", -0.4, 1.0],
        use_first_frame_conditioning=True,
        cfg_scale=1.0  # NEW: Add CFG scale parameter
    ):
        """
        Args:
            normalizer: Normalization settings [mode, mean, std]
            flow_ratio: Ratio of samples to use flow (vs pure noise)
            time_dist: Time distribution settings [type, param1, param2]
            use_first_frame_conditioning: Whether to use first frame as conditioning
            cfg_scale: Classifier-free guidance scale
        """
        self.normer = VideoNormalizer(
            mode=normalizer[0], 
            mean=normalizer[1], 
            std=normalizer[2]
        )
        self.flow_ratio = flow_ratio
        self.time_dist = time_dist
        self.use_first_frame_conditioning = use_first_frame_conditioning
        self.cfg_scale = cfg_scale  # NEW: Store CFG scale
    def sample_t_r(self, batch_size, device):
        """Sample time variables t and r for training."""
        if self.time_dist[0] == "lognorm":
            mu, sigma = self.time_dist[-2], self.time_dist[-1]
            samples = 1 / (
                1 + np.exp(
                    -(np.random.randn(batch_size, 2).astype(np.float32) * sigma + mu)
                )
            )
        else:
            samples = np.random.rand(batch_size, 2).astype(np.float32)
        
        t, r = np.maximum(samples[:, 0], samples[:, 1]), np.minimum(
            samples[:, 0], samples[:, 1]
        )
        
        # Apply flow ratio
        indices = np.random.permutation(batch_size)[: int(self.flow_ratio * batch_size)]
        r[indices] = t[indices]
        
        return torch.tensor(t, device=device), torch.tensor(r, device=device)
    
    def loss(self, model, videos, first_frames=None):
        """
        Compute MeanFlow loss for video data.
        
        Args:
            model: Video DiT model
            videos: (B, C, T, H, W) video sequences
            first_frames: (B, C, H, W) conditioning frames (optional)
        
        Returns:
            loss: Training loss
            mse_val: MSE value for monitoring
        """
        B, C, T, H, W = videos.shape
        device = videos.device
        
        # Sample time variables
        t, r = self.sample_t_r(B, device)
        t_ = t.view(B, 1, 1, 1, 1)  # For broadcasting over (B, C, T, H, W)
        r_ = r.view(B, 1, 1, 1, 1)
        
        # Normalize videos
        videos_norm = self.normer.norm(videos)
        
        # Sample noise
        e = torch.randn_like(videos_norm)
        
        # Create noisy videos: z = (1-t) * x + t * e
        z = (1 - t_) * videos_norm + t_ * e
        
        # Target velocity: v = e - x
        v = e - videos_norm
        
        # First frame conditioning
        conditioning_kwargs = {}
        if self.use_first_frame_conditioning and first_frames is not None:
            conditioning_kwargs['first_frame'] = first_frames
        
        # Model forward pass with jacobian-vector product
        model_partial = partial(model, **conditioning_kwargs)
        
        def model_fn(z, t, r):
            return model_partial(z, t, r)
        
        # Compute model output and its derivative w.r.t. time
        u, dudt = torch.autograd.functional.jvp(
            model_fn,
            (z, t, r),
            (v, torch.ones_like(t), torch.zeros_like(r)),
            create_graph=True,
        )
        
        # Target for the model: u_target = v - (t - r) * du/dt
        u_tgt = v - (t_ - r_) * dudt
        
        # Compute error and loss
        error = u - stopgrad(u_tgt)
        loss = adaptive_l2_loss(error)
        mse_val = (stopgrad(error) ** 2).mean()
        
        return loss, mse_val
    
    @torch.no_grad()
    def sample(
        self, 
        model, 
        first_frame, 
        num_frames=16, 
        sample_steps=50, 
        device="cuda",
        guidance_scale=None  # NEW: Optional override for guidance scale
    ):
        """
        Sample video sequences given a first frame with CFG support.
        
        Args:
            model: Trained video DiT model
            first_frame: (B, C, H, W) conditioning first frame
            num_frames: Number of frames to generate
            sample_steps: Number of sampling steps
            device: Device to run on
            guidance_scale: Guidance scale override (uses self.cfg_scale if None)
        
        Returns:
            Generated video: (B, C, T, H, W)
        """
        model.eval()
        
        B, C, H, W = first_frame.shape
        
        # Use provided guidance_scale or fall back to instance default
        cfg_scale = guidance_scale if guidance_scale is not None else self.cfg_scale
        
        # Initialize with noise
        z = torch.randn(B, C, num_frames, H, W, device=device)
        
        # If using first frame conditioning, set the first frame
        if self.use_first_frame_conditioning:
            # Set first frame to the normalized conditioning frame
            first_frame_norm = self.normer.norm(first_frame.unsqueeze(2))  # (B, C, 1, H, W)
            z[:, :, 0:1] = first_frame_norm.squeeze(2).unsqueeze(2)
        
        # Time schedule
        t_vals = torch.linspace(1.0, 0.0, sample_steps + 1, device=device)
        
        # Sampling loop
        for i in tqdm(range(sample_steps), desc="Sampling video", leave=False, ncols=80):
            t = torch.full((B,), t_vals[i], device=device)
            r = torch.full((B,), t_vals[i + 1], device=device)
            
            t_ = t.view(B, 1, 1, 1, 1)
            r_ = r.view(B, 1, 1, 1, 1)
            
            # NEW: CFG Implementation
            if cfg_scale > 1.0 and self.use_first_frame_conditioning:
                # Conditional prediction
                v_cond = model(z, t, r, first_frame=first_frame)
                
                # Unconditional prediction (no first frame)
                v_uncond = model(z, t, r, first_frame=None)
                
                # Apply classifier-free guidance
                v = v_uncond + cfg_scale * (v_cond - v_uncond)
            else:
                # Standard conditional or unconditional sampling
                conditioning_kwargs = {}
                if self.use_first_frame_conditioning:
                    conditioning_kwargs['first_frame'] = first_frame
                
                v = model(z, t, r, **conditioning_kwargs)
            
            # Update z: z = z - (t - r) * v
            z = z - (t_ - r_) * v
            
            # Keep first frame fixed if using conditioning
            if self.use_first_frame_conditioning:
                z[:, :, 0:1] = first_frame_norm.squeeze(2).unsqueeze(2)
        
        model.train()
        
        # Unnormalize and return
        return self.normer.unnorm(z)
    
    @torch.no_grad()
    def interpolate(
        self,
        model,
        first_frame,
        last_frame,
        num_frames=16,
        sample_steps=50,
        device="cuda"
    ):
        """
        Interpolate between first and last frame.
        
        Args:
            model: Trained video DiT model
            first_frame: (B, C, H, W) first frame
            last_frame: (B, C, H, W) last frame
            num_frames: Number of frames to generate
            sample_steps: Number of sampling steps
            device: Device to run on
        
        Returns:
            Interpolated video: (B, C, T, H, W)
        """
        model.eval()
        
        B, C, H, W = first_frame.shape
        
        # Initialize with noise
        z = torch.randn(B, C, num_frames, H, W, device=device)
        
        # Set first and last frames
        first_frame_norm = self.normer.norm(first_frame.unsqueeze(2))
        last_frame_norm = self.normer.norm(last_frame.unsqueeze(2))
        
        z[:, :, 0:1] = first_frame_norm.squeeze(2).unsqueeze(2)
        z[:, :, -1:] = last_frame_norm.squeeze(2).unsqueeze(2)
        
        # Time schedule
        t_vals = torch.linspace(1.0, 0.0, sample_steps + 1, device=device)
        
        # Sampling loop
        for i in tqdm(range(sample_steps), desc="Interpolating video", leave=False, ncols=80):
            t = torch.full((B,), t_vals[i], device=device)
            r = torch.full((B,), t_vals[i + 1], device=device)
            
            t_ = t.view(B, 1, 1, 1, 1)
            r_ = r.view(B, 1, 1, 1, 1)
            
            # Model prediction
            v = model(z, t, r, first_frame=first_frame)
            
            # Update z
            z = z - (t_ - r_) * v
            
            # Keep first and last frames fixed
            z[:, :, 0:1] = first_frame_norm.squeeze(2).unsqueeze(2)
            z[:, :, -1:] = last_frame_norm.squeeze(2).unsqueeze(2)
        
        model.train()
        
        return self.normer.unnorm(z)


if __name__ == "__main__":
    # Test VideoMeanFlow
    from vidmf.models.video_dit import VideoDiT
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create model and flow
    model = VideoDiT(
        patch_size=4,
        temporal_patch_size=2,
        in_channels=3,
        hidden_size=384,
        depth=6,
        num_heads=6
    ).to(device)
    
    video_flow = VideoMeanFlow()
    
    # Test loss computation
    batch_size = 2
    videos = torch.rand(batch_size, 3, 16, 64, 64).to(device)
    first_frames = torch.rand(batch_size, 3, 64, 64).to(device)
    
    loss, mse_val = video_flow.loss(model, videos, first_frames)
    print(f"Loss: {loss.item():.6f}, MSE: {mse_val.item():.6f}")
    
    # Test sampling
    with torch.no_grad():
        generated_video = video_flow.sample(
            model, 
            first_frames, 
            num_frames=16, 
            sample_steps=10, 
            device=device
        )
        print(f"Generated video shape: {generated_video.shape}")
    
    print("VideoMeanFlow test passed!") 