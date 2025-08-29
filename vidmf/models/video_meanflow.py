from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from functools import partial
from tqdm import tqdm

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
        # Conditioning parameters
        use_first_frame_conditioning: bool = False,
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
            use_first_frame_conditioning: Whether to use first frame as conditioning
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

        self.use_first_frame_conditioning = use_first_frame_conditioning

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

    def sample_time_steps(self, batch_size, device):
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

    def loss(self, model, videos, conditioning_frames=None):
        """
        Compute MeanFlow loss with improved CFG training - FULLY EFFICIENT VERSION.
        """
        B, C, T, H, W = videos.shape
        device = videos.device
        model_dtype = next(model.parameters()).dtype  # Get model's dtype

        # Sample time variables
        r, t = self.sample_time_steps(B, device)
        time_diff = (t - r).view(B, 1, 1, 1, 1)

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
        if self.use_first_frame_conditioning and conditioning_frames is not None:
            conditioning_kwargs["conditioning_frame"] = conditioning_frames.to(
                dtype=model_dtype
            )

        u = model(z, r, t, **conditioning_kwargs)

        if (
            self.use_improved_cfg
            and self.use_first_frame_conditioning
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
                    cfg_v_sample = v_sample[cfg_indices]
                    cfg_time_diff = time_diff[cfg_indices]
                    cfg_conditioning = conditioning_frames[cfg_indices].to(
                        dtype=model_dtype
                    )

                    # Compute diagonal predictions in batch
                    with torch.no_grad():
                        # Conditional diagonal: u_cfg(z, t, t | c)
                        cfg_u_cond_diag = model(
                            cfg_z, cfg_t, cfg_t, conditioning_frame=cfg_conditioning
                        )

                        # Unconditional diagonal: u_cfg(z, t, t)
                        cfg_u_uncond_diag = model(
                            cfg_z, cfg_t, cfg_t, conditioning_frame=None
                        )

                    # Compute v_tilde (Eq. 21) - ensure dtype consistency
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

                    cfg_r = r[cfg_indices]
                    primals_cfg = (cfg_z, cfg_r, cfg_t)
                    tangents_cfg = (
                        cfg_v_tilde,
                        torch.zeros_like(cfg_r),
                        torch.ones_like(cfg_t),
                    )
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

                    def fn_no_cfg(z_arg, r_arg, t_arg):
                        return model(z_arg, r_arg, t_arg, conditioning_frame=None)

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
                # Standard JVP when no CFG samples
                primals = (z, r, t)
                tangents = (v_sample, torch.zeros_like(r), torch.ones_like(t))

                def fn_standard(z_arg, r_arg, t_arg):
                    return model(z_arg, r_arg, t_arg, **conditioning_kwargs)

                _, dudt = torch.autograd.functional.jvp(
                    fn_standard, primals, tangents, create_graph=True
                )
                u_target = v_sample - time_diff * dudt
        else:
            # Standard training without CFG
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
        mse_val = (stopgrad(error) ** 2).mean()

        return loss, mse_val

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        conditioning_frame: Optional[torch.Tensor] = None,
        num_frames: int = 16,
        height: int = 128,
        width: int = 128,
        sample_steps: int = 1,  # Changed default to 1 for single-step
        device: str = "cuda",
        cfg_scale: float = 1.0,  # Add CFG scale for sampling
    ) -> torch.Tensor:
        """
        MeanFlow sampler supporting both single-step and multi-step generation.

        Based on Eq.(12): z_r = z_t - (t-r)u(z_t, r, t)
        For single-step: z_0 = z_1 - u(z_1, 0, 1)
        For multi-step: iteratively apply Eq.(12) with intermediate steps

        Args:
            model: Trained video DiT model
            conditioning_frame: (B, C, H, W) conditioning first frame, if None, then it will be sampled from the model
            num_frames: Number of frames to generate
            sample_steps: Number of sampling steps (1 for single-step, >1 for multi-step)
            device: Device to run on
            cfg_scale: Classifier-free guidance scale for sampling

        Returns:
            Generated video: (B, C, T, H, W)
        """
        model.eval()

        B, C, H, W = conditioning_frame.shape
        model_dtype = next(model.parameters()).dtype

        # Initialize with noise (this is z_1 in pixel space)
        z = torch.randn(B, C, num_frames, H, W, device=device, dtype=model_dtype)

        # Set first frame if using conditioning
        conditioning_frame_norm = None
        if self.use_first_frame_conditioning:
            conditioning_frame_norm = self.normer.norm(
                conditioning_frame.unsqueeze(2).to(dtype=model_dtype)
            )
            z[:, :, 0:1] = conditioning_frame_norm.squeeze(2).unsqueeze(2)

        # Prepare for CFG if needed
        do_cfg = (
            self.use_first_frame_conditioning
            and conditioning_frame is not None
            and cfg_scale > 1.0
        )

        if sample_steps == 1:
            # Single-step sampling: x_0 = x_1 - u(x_1, 0, 1)
            print("Using single-step MeanFlow sampling")

            r = torch.zeros(B, device=device, dtype=model_dtype)
            t = torch.ones(B, device=device, dtype=model_dtype)

            if do_cfg:
                # CFG for single-step
                z_combined = torch.cat([z, z], dim=0)
                r_combined = torch.cat([r, r], dim=0)
                t_combined = torch.cat([t, t], dim=0)

                # Conditional and unconditional predictions
                conditioning_cond = torch.cat(
                    [
                        conditioning_frame.to(dtype=model_dtype),
                        conditioning_frame.to(dtype=model_dtype),
                    ],
                    dim=0,
                )

                u_cond = model(
                    z_combined[:B],
                    r_combined[:B],
                    t_combined[:B],
                    conditioning_frame=conditioning_cond[:B],
                )
                u_uncond = model(
                    z_combined[B:],
                    r_combined[B:],
                    t_combined[B:],
                    conditioning_frame=None,
                )

                # Apply CFG
                u = u_uncond + cfg_scale * (u_cond - u_uncond)
            else:
                # Standard conditional or unconditional prediction
                conditioning_kwargs = {}
                if self.use_first_frame_conditioning:
                    conditioning_kwargs["conditioning_frame"] = conditioning_frame.to(
                        dtype=model_dtype
                    )

                u = model(z, r, t, **conditioning_kwargs)

            # Single-step update: x_0 = x_1 - u(x_1, 0, 1)
            x0 = z - u

            # Keep first frame fixed if using conditioning
            if self.use_first_frame_conditioning:
                x0[:, :, 0:1] = conditioning_frame_norm.squeeze(2).unsqueeze(2)

        else:
            # Multi-step sampling: iteratively apply Eq.(12)
            print(f"Using multi-step MeanFlow sampling with {sample_steps} steps")

            # Time schedule from 1 to 0
            time_steps = torch.linspace(
                1.0, 0.0, sample_steps + 1, device=device, dtype=model_dtype
            )

            for i in tqdm(
                range(sample_steps), desc="Sampling steps", leave=True, ncols=80
            ):
                t_cur = time_steps[i]
                t_next = time_steps[i + 1]

                t = torch.full((B,), t_cur, device=device, dtype=model_dtype)
                r = torch.full((B,), t_next, device=device, dtype=model_dtype)

                if do_cfg:
                    # CFG for multi-step
                    z_combined = torch.cat([z, z], dim=0)
                    r_combined = torch.cat([r, r], dim=0)
                    t_combined = torch.cat([t, t], dim=0)

                    # Conditional and unconditional predictions
                    conditioning_cond = conditioning_frame.to(dtype=model_dtype)

                    u_cond = model(z, r, t, conditioning_frame=conditioning_cond)
                    u_uncond = model(z, r, t, conditioning_frame=None)

                    # Apply CFG
                    u = u_uncond + cfg_scale * (u_cond - u_uncond)
                else:
                    # Standard prediction
                    conditioning_kwargs = {}
                    if self.use_first_frame_conditioning:
                        conditioning_kwargs["conditioning_frame"] = (
                            conditioning_frame.to(dtype=model_dtype)
                        )

                    u = model(z, r, t, **conditioning_kwargs)

                # Update z: z_r = z_t - (t-r)*u(z_t, r, t)
                z = z - (t_cur - t_next) * u

                # Keep first frame fixed if using conditioning
                if self.use_first_frame_conditioning:
                    z[:, :, 0:1] = conditioning_frame_norm.squeeze(2).unsqueeze(2)

            x0 = z

        model.train()

        # Unnormalize and return
        output = self.normer.unnorm(x0)
        return output.to(dtype=model_dtype)


if __name__ == "__main__":
    # Test VideoMeanFlow with improved CFG and efficient time sampling
    import time
    from vidmf.models.video_dit import VideoDiT

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = True  # device.type == "cuda"  # Enable FP16 only on CUDA

    print("=== VideoMeanFlow Test with Improved CFG ===")
    print(f"Device: {device}")
    print(f"FP16 enabled: {use_fp16}")

    # GPU memory profiling function
    def print_gpu_memory(stage=""):
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3  # GB
            reserved = torch.cuda.memory_reserved() / 1024**3  # GB
            print(
                f"[{stage}] GPU Memory - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB"
            )

    # Clear GPU cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    print_gpu_memory("Initial")

    # Test configurations
    test_configs = [
        {
            "name": "Standard Training (No CFG)",
            "use_improved_cfg": False,
            "cfg_omega": 0.0,
            "cfg_kappa": 0.0,
            "cfg_drop_prob": 0.0,
        },
        {
            "name": "Improved CFG Training",
            "use_improved_cfg": True,
            "cfg_omega": 0.5,
            "cfg_kappa": 0.3,
            "cfg_drop_prob": 0.1,
        },
        {
            "name": "High CFG Training",
            "use_improved_cfg": True,
            "cfg_omega": 0.3,
            "cfg_kappa": 0.5,
            "cfg_drop_prob": 0.2,
        },
    ]

    for config_idx, config in enumerate(test_configs):
        print(f"\n{'='*60}")
        print(f"Testing Configuration {config_idx + 1}: {config['name']}")
        print(f"{'='*60}")

        # Create model (reuse for all configs)
        if config_idx == 0:
            print("\n--- Creating Model ---")
            model = VideoDiT(
                patch_size=4,  # Larger patches for efficiency
                temporal_patch_size=2,  # Larger temporal patches
                in_channels=3,
                hidden_size=768,  # Must be divisible by 6 for 3D RoPE
                depth=12,  # Slightly smaller for testing
                num_heads=12,  # 384 / 6 = 64 dim per head
                use_appearance_conditioning=True,
                zero_reference_temporal=True,
            ).to(device)

            # Convert to FP16 if enabled
            if use_fp16:
                model = model.half()
                print("✓ Model converted to FP16")

            # Count parameters
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(
                p.numel() for p in model.parameters() if p.requires_grad
            )
            model_size_mb = total_params * (2 if use_fp16 else 4) / (1024**2)

            print(f"Model Parameters:")
            print(f"  Total: {total_params:,}")
            print(f"  Trainable: {trainable_params:,}")
            print(
                f"  Model size: {model_size_mb:.1f}MB ({2 if use_fp16 else 4} bytes per param)"
            )

            print_gpu_memory("After model creation")

        # Create VideoMeanFlow with current config
        print(f"\n--- Creating VideoMeanFlow ---")
        video_flow = VideoMeanFlow(
            normalizer=["minmax", None, None],
            # Time sampling parameters
            time_sampler="logit_normal",
            time_mu=-0.4,
            time_sigma=1.0,
            ratio_r_not_equal_t=0.5,
            # Conditioning
            use_first_frame_conditioning=True,
            # CFG parameters
            cfg_omega=config["cfg_omega"],
            cfg_kappa=config["cfg_kappa"],
            cfg_drop_prob=config["cfg_drop_prob"],
            use_improved_cfg=config["use_improved_cfg"],
        )

        # Test data (use compatible dimensions)
        print(f"\n--- Creating Test Data ---")
        batch_size = 1
        T, H, W = 80, 64, 64  # Compatible with patch sizes (8, 4)

        # Create test data with proper dtype
        dtype = torch.float16 if use_fp16 else torch.float32
        videos = torch.rand(batch_size, 3, T, H, W, dtype=dtype, device=device)
        conditioning_frames = torch.rand(
            batch_size, 3, H, W, dtype=dtype, device=device
        )

        print(f"Video shape: {videos.shape}")
        print(f"Conditioning frame shape: {conditioning_frames.shape}")
        print(f"Data dtype: {videos.dtype}")

        print_gpu_memory("After data creation")

        # # Test loss computation with timing
        # print(f"\n--- Testing Loss Computation ---")
        # model.train()

        # # Warmup run
        # if use_fp16:
        #     with torch.amp.autocast(device_type=device.type):
        #         _ = video_flow.loss(model, videos, conditioning_frames)
        # else:
        #     _ = video_flow.loss(model, videos, conditioning_frames)

        # torch.cuda.synchronize() if torch.cuda.is_available() else None

        # # Timed run
        # start_time = time.time()

        # if use_fp16:
        #     with torch.amp.autocast(device_type=device.type):
        #         loss, mse_val = video_flow.loss(model, videos, conditioning_frames)
        # else:
        #     loss, mse_val = video_flow.loss(model, videos, conditioning_frames)

        # torch.cuda.synchronize() if torch.cuda.is_available() else None
        # loss_time = time.time() - start_time

        # print(f"Loss: {loss.item():.6f}")
        # print(f"MSE: {mse_val.item():.6f}")
        # print(f"Loss computation time: {loss_time:.3f}s")

        # print_gpu_memory("After loss computation")

        # Test sampling methods (only for first config to save time)
        if config_idx == 0:
            print(f"\n--- Testing Sampling Methods ---")
            model.eval()

            sampling_configs = [
                {"steps": 1, "name": "Single-step", "cfg": 1.0},
                {"steps": 5, "name": "Multi-step (5)", "cfg": 1.0},
                {"steps": 1, "name": "Single-step + CFG", "cfg": 2.0},
                {"steps": 5, "name": "Multi-step (5) + CFG", "cfg": 2.0},
            ]

            for sample_config in sampling_configs:
                print(f"\n  Testing {sample_config['name']} sampling:")

                start_time = time.time()

                with torch.no_grad():
                    if use_fp16:
                        with torch.amp.autocast(device_type=device.type):
                            generated_video = video_flow.sample(
                                model,
                                conditioning_frames,
                                num_frames=T,
                                sample_steps=sample_config["steps"],
                                cfg_scale=sample_config["cfg"],
                                device=device,
                            )
                    else:
                        generated_video = video_flow.sample(
                            model,
                            conditioning_frames,
                            num_frames=T,
                            sample_steps=sample_config["steps"],
                            cfg_scale=sample_config["cfg"],
                            device=device,
                        )

                sampling_time = time.time() - start_time

                print(f"    Generated shape: {generated_video.shape}")
                print(f"    Sampling time: {sampling_time:.3f}s")
                print(f"    Time per frame: {sampling_time/T:.3f}s")
                if sample_config["steps"] > 1:
                    print(
                        f"    Time per step: {sampling_time/sample_config['steps']:.3f}s"
                    )

        # Reset memory stats for next config
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    # Final memory report
    if torch.cuda.is_available():
        peak_memory = torch.cuda.max_memory_allocated() / 1024**3
        print(f"\n{'='*60}")
        print(f"Final Memory Report")
        print(f"{'='*60}")
        print(f"Model size: {model_size_mb:.1f}MB")
        print(f"Peak memory usage: {peak_memory:.2f}GB")
        print(f"Memory overhead: {(peak_memory*1024 - model_size_mb):.0f}MB")
        print(f"Memory efficiency: {model_size_mb/(peak_memory*1024)*100:.1f}%")

    # Test time sampling methods
    print(f"\n{'='*60}")
    print(f"Testing Time Sampling Methods")
    print(f"{'='*60}")

    samplers = [
        {"name": "Uniform", "sampler": "uniform"},
        {"name": "Logit Normal", "sampler": "logit_normal"},
    ]

    for sampler_config in samplers:
        print(f"\n--- {sampler_config['name']} Sampling ---")

        test_flow = VideoMeanFlow(
            time_sampler=sampler_config["sampler"],
            time_mu=-0.4,
            time_sigma=1.0,
            ratio_r_not_equal_t=0.5,
            use_first_frame_conditioning=False,
            use_improved_cfg=False,
        )

        # Sample some time steps
        r_samples, t_samples = test_flow.sample_time_steps(1000, device)

        print(f"r range: [{r_samples.min():.3f}, {r_samples.max():.3f}]")
        print(f"t range: [{t_samples.min():.3f}, {t_samples.max():.3f}]")
        print(f"r = t ratio: {(r_samples == t_samples).float().mean():.3f}")
        print(f"r < t ratio: {(r_samples < t_samples).float().mean():.3f}")

    print(f"\n🎉 VideoMeanFlow comprehensive test completed! 🎉")
