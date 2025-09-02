from typing import Optional, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from functools import partial
from tqdm import tqdm

from vidmf.models.video_dit import VideoDiT
from vidmf.utils.utils import stopgrad, adaptive_l2_loss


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
            mean = self.mean.to(x.device, dtype=x.dtype)
            std = self.std.to(x.device, dtype=x.dtype)
            return (x - mean) / std
        return x

    def unnorm(self, x):
        """Unnormalize video back to [0, 1] or destandardize while preserving dtype."""
        if self.mode == "minmax":
            # FIXED: Ensure constants match input dtype
            one = torch.tensor(1.0, dtype=x.dtype, device=x.device)
            half = torch.tensor(0.5, dtype=x.dtype, device=x.device)
            return (x.clamp(-1, 1) + one) * half  # [-1, 1] -> [0, 1]
        elif self.mode == "mean_std":
            mean = self.mean.to(x.device, dtype=x.dtype)
            std = self.std.to(x.device, dtype=x.dtype)
            return x * std + mean
        return x


class VideoMeanFlow:
    """
    MeanFlow for video generation with improved CFG training.
    """

    def __init__(
        self,
        normalizer: list = ["minmax", None, None],
        # Time sampling parameters
        time_sampler: str = "logit_normal",  # "uniform" or "logit_normal"
        time_mu: float = -0.4,  # Mean for logit normal
        time_sigma: float = 1.0,  # Std for logit normal
        ratio_r_not_equal_t: float = 0.5,  # Proportion where r != t
        # CFG training parameters
        cfg_omega: float = 0.5,  # ω: weight for sample conditional v_t
        cfg_kappa: float = 0.3,  # κ: weight for conditional output
        cfg_drop_prob: float = 0.1,  # p_drop: probability of dropping conditioning
        use_improved_cfg: bool = True,  # Enable improved CFG training
    ):
        """
        Args:
            normalizer: Normalization settings [mode, mean, std]
            time_sampler: Time sampling method ("uniform" or "logit_normal")
            time_mu: Mean for logit normal distribution
            time_sigma: Standard deviation for logit normal distribution
            ratio_r_not_equal_t: Proportion of samples where r != t (0.5 means 50% have r != t)
            cfg_omega: ω weight for sample conditional v_t in improved CFG
            cfg_kappa: κ weight for conditional output in improved CFG
            cfg_drop_prob: Probability of dropping conditioning during training
            use_improved_cfg: Enable improved CFG training from Appendix B.1
        """
        self.normer = VideoNormalizer(
            mode=normalizer[0], mean=normalizer[1], std=normalizer[2]
        )

        # Time sampling parameters
        self.time_sampler = time_sampler
        self.time_mu = time_mu
        self.time_sigma = time_sigma
        self.ratio_r_not_equal_t = ratio_r_not_equal_t
        # Improved CFG parameters
        self.cfg_omega = cfg_omega
        self.cfg_kappa = cfg_kappa
        self.cfg_drop_prob = cfg_drop_prob
        self.use_improved_cfg = use_improved_cfg

        # Validate parameters
        assert time_sampler in [
            "uniform",
            "logit_normal",
        ], f"Unknown time sampler: {time_sampler}"
        assert 0 <= ratio_r_not_equal_t <= 1, "ratio_r_not_equal_t must be in [0, 1]"

        if self.use_improved_cfg:
            assert 0 <= cfg_omega <= 1, "cfg_omega must be in [0, 1]"
            assert 0 <= cfg_kappa <= 1, "cfg_kappa must be in [0, 1]"
            assert cfg_omega + cfg_kappa <= 1, "cfg_omega + cfg_kappa must be <= 1"
            print(
                f"Improved CFG enabled: ω={cfg_omega}, κ={cfg_kappa}, p_drop={cfg_drop_prob}"
            )

        print(
            f"Time sampler: {time_sampler}, ratio_r_not_equal_t: {ratio_r_not_equal_t}"
        )

    def sample_time_steps(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample time steps (r, t) according to the configured sampler."""
        # Step1: Sample two time points
        if self.time_sampler == "uniform":
            time_samples = torch.rand(batch_size, 2, device=device)
        elif self.time_sampler == "logit_normal":
            normal_samples = torch.randn(batch_size, 2, device=device)
            normal_samples = normal_samples * self.time_sigma + self.time_mu
            time_samples = torch.sigmoid(normal_samples)
        else:
            raise ValueError(f"Unknown time sampler: {self.time_sampler}")

        # Step2: Ensure t > r by sorting
        sorted_samples, _ = torch.sort(time_samples, dim=1)
        r, t = sorted_samples[:, 0], sorted_samples[:, 1]

        # Step3: Control the proportion of r=t samples
        fraction_equal = (
            1.0 - self.ratio_r_not_equal_t
        )  # e.g., 0.5 means 50% of samples have r=t
        # Create a mask for samples where r should equal t
        equal_mask = torch.rand(batch_size, device=device) < fraction_equal
        # Apply the mask: where equal_mask is True, set r=t (replace)
        r = torch.where(equal_mask, t, r)

        return r, t

    def loss(
        self,
        model: Union[VideoDiT, nn.Module],
        videos: torch.Tensor,
        conditioning_frames: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute MeanFlow loss with improved CFG training - FULLY EFFICIENT VERSION.
        """
        assert videos.ndim == 5, "videos must be of shape (B, C, T, H, W)"

        B, C, T, H, W = videos.shape
        device = videos.device
        model_dtype = next(model.parameters()).dtype  # Get model's dtype

        # Sample time variables
        r, t = self.sample_time_steps(B, device)
        time_diff = (t - r).view(B, 1, 1, 1, 1) # Expand to match videos shape

        # Ensure time tensors match model dtype
        r = r.to(dtype=model_dtype)
        t = t.to(dtype=model_dtype)
        time_diff = time_diff.to(dtype=model_dtype)

        # Normalize and create noisy videos
        videos_norm = self.normer.norm(videos) 
        e = torch.randn_like(videos_norm)
        z = (1 - t.view(B, 1, 1, 1, 1)) * videos_norm + t.view(B, 1, 1, 1, 1) * e 
        v_sample = e - videos_norm

        # Get model prediction
        conditioning_kwargs = {}
        if conditioning_frames is not None:
            conditioning_kwargs["conditioning_frame"] = conditioning_frames.to(
                dtype=model_dtype
            )

        u = model(z, r, t, **conditioning_kwargs)

        if (
            self.use_improved_cfg
            and conditioning_frames is not None
        ):
            # Create dropout mask
            unconditional_mask = torch.rand(B, device=device) < self.cfg_drop_prob
            cfg_mask = ~unconditional_mask

            if cfg_mask.any():
                cfg_indices = torch.where(cfg_mask)[0]
                no_cfg_indices = torch.where(~cfg_mask)[0]

                u_target = torch.zeros_like(v_sample)  # This will have the right dtype

                # CFG samples - VECTORIZED approach
                if len(cfg_indices) > 0:
                    cfg_z = z[cfg_indices] 
                    cfg_t = t[cfg_indices] 
                    cfg_r = r[cfg_indices]
                    cfg_v_sample = v_sample[cfg_indices] 
                    cfg_time_diff = time_diff[cfg_indices] 
                    cfg_conditioning = conditioning_frames[cfg_indices].to(
                        dtype=model_dtype
                    ) # Ensure dtype matches before assignment

                    # a dummy conditioning frame for the unconditional prediction
                    un_cond_conditioning = torch.full_like(cfg_conditioning, fill_value=0.0, device=device, dtype=model_dtype)

                    # Compute predictions for cfg samples in batch
                    with torch.no_grad():
                        # Conditional prediction: u_cfg(z, t, t | c)
                        cfg_u_cond_diag = model(
                            cfg_z, cfg_t, cfg_t, conditioning_frame=cfg_conditioning
                        )

                        # Unconditional prediction: u_cfg(z, t, t)
                        cfg_u_uncond_diag = model(
                            cfg_z, cfg_t, cfg_t, conditioning_frame=un_cond_conditioning
                        )

                    # Compute v_tilde (Eq. 21 in paper) 
                    cfg_v_tilde = (
                        self.cfg_omega * cfg_v_sample
                        + self.cfg_kappa * cfg_u_cond_diag
                        + (1 - self.cfg_omega - self.cfg_kappa) * cfg_u_uncond_diag
                    )

                    # JVP for CFG samples
                    def fn_cfg(z_arg, r_arg, t_arg):
                        return model(
                            z_arg, r_arg, t_arg, conditioning_frame=cfg_conditioning
                        )

                    primals_cfg = (cfg_z, cfg_r, cfg_t) # ->  (z, r, t)
                    tangents_cfg = (
                        cfg_v_tilde,
                        torch.zeros_like(cfg_r),
                        torch.ones_like(cfg_t),
                    ) # ->  (v_tilde, 0, 1)
                    _, cfg_dudt = torch.autograd.functional.jvp(
                        fn_cfg, primals_cfg, tangents_cfg, create_graph=True
                    )

                    cfg_u_target = cfg_v_tilde - cfg_time_diff * cfg_dudt

                    # Ensure dtype matches before assignment
                    cfg_u_target = cfg_u_target.to(dtype=u_target.dtype)
                    u_target[cfg_indices] = cfg_u_target

                # Non-CFG samples (unconditional)
                if len(no_cfg_indices) > 0:
                    no_cfg_z = z[no_cfg_indices]
                    no_cfg_r = r[no_cfg_indices]
                    no_cfg_t = t[no_cfg_indices]
                    no_cfg_v_sample = v_sample[no_cfg_indices]
                    no_cfg_time_diff = time_diff[no_cfg_indices]
                    
                    # Create unconditional conditioning with correct batch size for no_cfg samples
                    no_cfg_batch_size = len(no_cfg_indices)
                    if conditioning_frames is not None:
                        # Get the shape from the first conditioning frame
                        cond_shape = conditioning_frames.shape[1:]  # (C, H, W)
                        no_cfg_un_cond_conditioning = torch.zeros(
                            (no_cfg_batch_size, *cond_shape), 
                            device=device, 
                            dtype=model_dtype
                        )
                    else:
                        no_cfg_un_cond_conditioning = None

                    def fn_no_cfg(z_arg, r_arg, t_arg):
                        return model(z_arg, r_arg, t_arg, conditioning_frame=no_cfg_un_cond_conditioning)

                    primals_no_cfg = (no_cfg_z, no_cfg_r, no_cfg_t)
                    tangents_no_cfg = (
                        no_cfg_v_sample,
                        torch.zeros_like(no_cfg_r),
                        torch.ones_like(no_cfg_t),
                    )
                    _, no_cfg_dudt = torch.autograd.functional.jvp(
                        fn_no_cfg, primals_no_cfg, tangents_no_cfg, create_graph=True
                    )

                    no_cfg_u_target = no_cfg_v_sample - no_cfg_time_diff * no_cfg_dudt

                    # Ensure dtype matches before assignment
                    no_cfg_u_target = no_cfg_u_target.to(dtype=u_target.dtype)
                    u_target[no_cfg_indices] = no_cfg_u_target
            else:
                # All samples are unconditional (cfg_mask is all False)
                primals = (z, r, t)
                tangents = (v_sample, torch.zeros_like(r), torch.ones_like(t))

                def fn_standard(z_arg, r_arg, t_arg):
                    return model(z_arg, r_arg, t_arg, **conditioning_kwargs)

                _, dudt = torch.autograd.functional.jvp(
                    fn_standard, primals, tangents, create_graph=True
                )
                u_target = v_sample - time_diff * dudt
        else:
            # Standard training without CFG (CFG disabled or no conditioning frames)
            primals = (z, r, t)
            tangents = (v_sample, torch.zeros_like(r), torch.ones_like(t))

            def fn_standard(z_arg, r_arg, t_arg):
                return model(z_arg, r_arg, t_arg, **conditioning_kwargs)

            _, dudt = torch.autograd.functional.jvp(
                fn_standard, primals, tangents, create_graph=True
            )
            u_target = v_sample - time_diff * dudt

        # Ensure final dtype consistency
        u_target = u_target.to(dtype=u.dtype)

        # Compute loss
        error = u - stopgrad(u_target)
        loss = adaptive_l2_loss(error)
        mse_val = (error ** 2).mean()

        return loss, mse_val

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        conditioning_frame: Optional[torch.Tensor] = None,
        num_frames: int = 16,
        height: int = 128,
        width: int = 128,
        batch_size: int = 1,
        sample_steps: int = 1,
        device: str = "cuda",
        cfg_scale: float = 1.0,
    ) -> torch.Tensor:
        """MeanFlow sampler with CFG support."""
        
        model.eval()
        model_dtype = next(model.parameters()).dtype
        B = batch_size
        C = 3  # Default RGB channels

        # === PREPROCESSING ===
        # Handle conditioning frame once
        conditioning_frame_norm = None
        dummy_conditioning = None
        
        if conditioning_frame is not None:
            conditioning_frame = self._prepare_conditioning_frame(
                conditioning_frame, B, height, width, device, model_dtype
            )
            C = conditioning_frame.shape[1]  # Update channels
            
            # Keep conditioning frame as 4D for the model
            # Don't add temporal dimension here since VideoDiT expects (B, C, H, W)
            dummy_conditioning = torch.zeros_like(conditioning_frame, device=device, dtype=model_dtype)

        # CFG setup
        do_cfg = conditioning_frame is not None and cfg_scale > 1.0

        # === INITIALIZATION ===
        # Initialize with noise
        z = torch.randn(B, C, num_frames, height, width, device=device, dtype=model_dtype)
        
        # Set first frame if conditioning (normalize here when setting)
        if conditioning_frame is not None:
            conditioning_frame_norm = self.normer.norm(conditioning_frame)
            # z[:, :, 0:1] = conditioning_frame_norm.squeeze(2).unsqueeze(2)  # Remove and re-add temporal

        # === SAMPLING ===
        if sample_steps == 1:
            # Single-step sampling
            print("Using single-step MeanFlow sampling")
            r = torch.zeros(B, device=device, dtype=model_dtype)
            t = torch.ones(B, device=device, dtype=model_dtype)
            
            u = self._predict_velocity(model, z, r, t, conditioning_frame_norm, dummy_conditioning, do_cfg, cfg_scale)
            x0 = z - u
            
        else:
            # Multi-step sampling
            print(f"Using multi-step MeanFlow sampling with {sample_steps} steps")
            time_steps = torch.linspace(1.0, 0.0, sample_steps + 1, device=device, dtype=model_dtype)
            
            for i in tqdm(range(sample_steps), desc="Sampling steps", leave=True, ncols=80):
                t_cur, t_next = time_steps[i], time_steps[i + 1]
                t = torch.full((B,), t_cur, device=device, dtype=model_dtype)
                r = torch.full((B,), t_next, device=device, dtype=model_dtype)
                
                u = self._predict_velocity(model, z, r, t, conditioning_frame_norm, dummy_conditioning, do_cfg, cfg_scale)
                z = z - (t_cur - t_next) * u
    
            x0 = z

        # === POSTPROCESSING ===
        # Keep first frame fixed after generating the video
        if conditioning_frame_norm is not None:
            x0[:, :, 0:1] = conditioning_frame_norm.squeeze(2).unsqueeze(2)

        model.train()
        return self.normer.unnorm(x0).to(dtype=model_dtype)

    def _prepare_conditioning_frame(
        self,
        conditioning_frame: torch.Tensor,
        B: int,
        H: int,
        W: int,
        device: torch.device,
        model_dtype: torch.dtype
    ) -> torch.Tensor:
        """Prepare conditioning frame with proper dimensions and device."""
        # Handle dimensions
        if conditioning_frame.dim() == 3:  # (C, H, W)
            conditioning_frame = conditioning_frame.unsqueeze(0)  # (1, C, H, W)
        
        cond_B = conditioning_frame.shape[0]
        
        # Handle batch size mismatch
        if cond_B != B:
            if cond_B == 1 and B > 1:
                conditioning_frame = conditioning_frame.repeat(B, 1, 1, 1)
            elif cond_B > B:
                conditioning_frame = conditioning_frame[:B]
            else:
                indices = torch.arange(B) % cond_B
                conditioning_frame = conditioning_frame[indices]
        
        # Resize if needed
        if conditioning_frame.shape[-2:] != (H, W):
            conditioning_frame = F.interpolate(
                conditioning_frame, size=(H, W), 
                mode='bilinear', align_corners=False
            )
                
        return conditioning_frame.to(device=device, dtype=model_dtype)

    def _predict_velocity(
        self, 
        model: nn.Module, 
        z: torch.Tensor, 
        r: torch.Tensor, 
        t: torch.Tensor, 
        conditioning_frame: Optional[torch.Tensor], 
        dummy_conditioning: Optional[torch.Tensor], 
        do_cfg: bool, 
        cfg_scale: float
    ) -> torch.Tensor:
        """Unified velocity prediction with optional CFG."""
        if do_cfg:
            # CFG prediction
            u_cond = model(z, r, t, conditioning_frame=conditioning_frame)
            u_uncond = model(z, r, t, conditioning_frame=dummy_conditioning)
            return u_uncond + cfg_scale * (u_cond - u_uncond)
        else:
            # Standard prediction
            kwargs = {"conditioning_frame": conditioning_frame} if conditioning_frame is not None else {}
            return model(z, r, t, **kwargs)

if __name__ == "__main__":
    # Simple test for VideoMeanFlow class
    print("=== VideoMeanFlow Test ===")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Initialize VideoMeanFlow
    flow = VideoMeanFlow(
        normalizer=["minmax", None, None],
        time_sampler="uniform",
        ratio_r_not_equal_t=0.5,
        use_improved_cfg=True,
        cfg_drop_prob=0.1
    )
    
    # Create real VideoDiT model
    model = VideoDiT(
        patch_size=4,
        temporal_patch_size=2,
        in_channels=3,
        hidden_size=384,  # Small for testing
        depth=4,          # Few layers for speed
        num_heads=6,
        use_appearance_conditioning=True,
        zero_reference_temporal=True
    ).to(device)
    
    print(f"✓ VideoDiT model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    print("\n--- Test 1: Loss function without conditioning ---")
    # Test data
    B, C, T, H, W = 2, 3, 8, 32, 32
    videos = torch.rand(B, C, T, H, W, device=device)
    
    try:
        loss, mse = flow.loss(model, videos)
        print(f"✓ Unconditional loss: {loss.item():.4f}, MSE: {mse.item():.4f}")
    except Exception as e:
        print(f"✗ Unconditional loss failed: {e}")
    
    print("\n--- Test 2: Loss function with conditioning ---")
    conditioning_frames = torch.rand(B, C, H, W, device=device)
    
    try:
        loss, mse = flow.loss(model, videos, conditioning_frames)
        print(f"✓ Conditional loss: {loss.item():.4f}, MSE: {mse.item():.4f}")
    except Exception as e:
        print(f"✗ Conditional loss failed: {e}")
    
    print("\n--- Test 3: Unconditional sampling ---")
    try:
        samples = flow.sample(
            model=model,
            conditioning_frame=None,
            num_frames=8,
            height=32,
            width=32,
            batch_size=2,
            sample_steps=1,
            device=device,
            cfg_scale=1.0
        )
        print(f"✓ Unconditional sampling: {samples.shape}")
        print(f"  Output range: [{samples.min():.3f}, {samples.max():.3f}]")
    except Exception as e:
        print(f"✗ Unconditional sampling failed: {e}")
    
    print("\n--- Test 4: Conditional sampling ---")
    conditioning_frame = torch.rand(1, C, H, W, device=device)
    
    try:
        samples = flow.sample(
            model=model,
            conditioning_frame=conditioning_frame,
            num_frames=8,
            height=32,
            width=32,
            batch_size=2,
            sample_steps=1,
            device=device,
            cfg_scale=2.0  # CFG scale > 1
        )
        print(f"✓ Conditional sampling: {samples.shape}")
        print(f"  Output range: [{samples.min():.3f}, {samples.max():.3f}]")
    except Exception as e:
        print(f"✗ Conditional sampling failed: {e}")
    
    print("\n--- Test 5: Multi-step sampling ---")
    try:
        samples = flow.sample(
            model=model,
            conditioning_frame=conditioning_frame,
            num_frames=8,
            height=32,
            width=32,
            batch_size=1,
            sample_steps=3,  # Multi-step
            device=device,
            cfg_scale=1.5
        )
        print(f"✓ Multi-step sampling: {samples.shape}")
        print(f"  Output range: [{samples.min():.3f}, {samples.max():.3f}]")
    except Exception as e:
        print(f"✗ Multi-step sampling failed: {e}")
    
    print("\n--- Test 6: Time sampling ---")
    try:
        r, t = flow.sample_time_steps(batch_size=5, device=device)
        print(f"✓ Time sampling: r.shape={r.shape}, t.shape={t.shape}")
        print(f"  r range: [{r.min():.3f}, {r.max():.3f}]")
        print(f"  t range: [{t.min():.3f}, {t.max():.3f}]")
        print(f"  All t >= r: {(t >= r).all().item()}")
    except Exception as e:
        print(f"✗ Time sampling failed: {e}")
    
    print("\n=== All Tests Completed ===")