"""
Video MeanFlow Inference Script
Comprehensive inference pipeline for video generation with single-step and multi-step sampling.
"""

import argparse
import warnings
from pathlib import Path
from typing import Optional, Union, List
import time
from datetime import datetime

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import yaml
from tqdm import tqdm

# Core imports
from vidmf.models.video_dit import VideoDiT
from vidmf.models.video_meanflow import VideoMeanFlow
from vidmf.config.config_classes import VideoMeanFlowConfig
from vidmf.utils.checkpoint import CheckpointManager
from vidmf.utils.ema import EMAModel

# Video processing
try:
    import imageio
    HAS_VIDEO_LIBS = True
except ImportError:
    HAS_VIDEO_LIBS = False
    print("Warning: imageio and cv2 not available. Video saving may be limited.")

warnings.filterwarnings("ignore", category=UserWarning)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


class VideoMeanFlowInference:
    """Video MeanFlow Inference Pipeline."""
    
    def __init__(
        self,
        model_path: str,
        config_path: Optional[str] = None,
        device: str = "cuda",
        use_ema: bool = True,
        torch_dtype: str = "float32"
    ):
        """
        Initialize inference pipeline.
        
        Args:
            model_path: Path to model checkpoint
            config_path: Path to config file (optional, will try to find automatically)
            device: Device to run inference on
            use_ema: Whether to use EMA weights if available
            torch_dtype: Data type for inference ("float32", "float16", "bfloat16")
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.use_ema = use_ema
        self.torch_dtype = getattr(torch, torch_dtype)
        
        print("🚀 Initializing Video MeanFlow Inference")
        print(f"   Device: {self.device}")
        print(f"   Dtype: {torch_dtype}")
        print(f"   Model: {model_path}")
        
        # Load configuration
        self.config = self._load_config(model_path, config_path)
        
        # Create and load model
        self.model = self._create_model()
        self._load_checkpoint(model_path)
        
        # Create MeanFlow
        self.video_flow = self._create_meanflow()
        
        print("✅ Inference pipeline initialized successfully!")
    
    def _load_config(self, model_path: str, config_path: Optional[str]) -> VideoMeanFlowConfig:
        """Load configuration from file."""
        if config_path is None:
            # Try to find config in same directory as checkpoint
            model_dir = Path(model_path).parent
            potential_configs = [
                model_dir / "config.yaml",
                model_dir.parent / "config.yaml",  # Go up one level
                model_dir / "experiment_config.yaml"
            ]
            
            config_path = None
            for potential_config in potential_configs:
                if potential_config.exists():
                    config_path = potential_config
                    break
            
            if config_path is None:
                raise FileNotFoundError(
                    f"Could not find config file. Tried: {potential_configs}\n"
                    "Please specify --config explicitly."
                )
        
        print(f"📋 Loading config from: {config_path}")
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        return VideoMeanFlowConfig.from_dict(config_dict)
    
    def _create_model(self) -> VideoDiT:
        """Create VideoDiT model from config."""
        model = VideoDiT(
            patch_size=self.config.model.patch_size,
            temporal_patch_size=self.config.model.temporal_patch_size,
            in_channels=self.config.model.in_channels,
            hidden_size=self.config.model.hidden_size,
            depth=self.config.model.depth,
            num_heads=self.config.model.num_heads,
            mlp_ratio=self.config.model.mlp_ratio,
            learn_sigma=self.config.model.learn_sigma,
            use_appearance_conditioning=self.config.model.use_appearance_conditioning,
            zero_reference_temporal=self.config.model.use_appearance_conditioning,
        )
        
        # Move to device and set dtype
        model = model.to(device=self.device, dtype=self.torch_dtype)
        model.eval()
        
        total_params = sum(p.numel() for p in model.parameters())
        print(f"🏗️ Model created: {total_params:,} parameters")
        
        return model
    
    def _create_meanflow(self) -> VideoMeanFlow:
        """Create VideoMeanFlow from config."""
        cfg = self.config.meanflow
        
        video_flow = VideoMeanFlow(
            normalizer=cfg.normalizer,
            time_sampler=cfg.time_sampler,
            time_mu=cfg.time_mu,
            time_sigma=cfg.time_sigma,
            ratio_r_not_equal_t=cfg.ratio_r_not_equal_t,
            cfg_omega=cfg.cfg_omega,
            cfg_kappa=cfg.cfg_kappa,
            cfg_drop_prob=cfg.cfg_drop_prob,
            use_improved_cfg=cfg.use_improved_cfg,
        )
        
        print(f"🌊 MeanFlow created: {cfg.normalizer} normalization")
        return video_flow
    
    def _load_checkpoint(self, checkpoint_path: str):
        """Load model weights from checkpoint."""
        print(f"📦 Loading checkpoint: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Handle different checkpoint formats
        if 'model' in checkpoint:
            model_state = checkpoint['model']
        elif 'model_state_dict' in checkpoint:
            model_state = checkpoint['model_state_dict']
        else:
            model_state = checkpoint
        
        # Try to load EMA weights if requested and available
        if self.use_ema and 'ema' in checkpoint and checkpoint['ema'] is not None:
            print("📈 Loading EMA weights...")
            try:
                # Handle EMA state dict
                ema_state = checkpoint['ema']
                if isinstance(ema_state, dict) and 'averaged_model' in ema_state:
                    ema_model_state = ema_state['averaged_model']
                else:
                    ema_model_state = ema_state
                
                self.model.load_state_dict(ema_model_state, strict=False)
                print("✅ EMA weights loaded successfully")
            except Exception as e:
                print(f"⚠️ Failed to load EMA weights: {e}")
                print("🔄 Falling back to regular model weights...")
                self.model.load_state_dict(model_state, strict=False)
        else:
            print("📊 Loading regular model weights...")
            self.model.load_state_dict(model_state, strict=False)
        
        # Print checkpoint info if available
        if isinstance(checkpoint, dict):
            if 'steps' in checkpoint:
                print(f"   Training steps: {checkpoint['steps']}")
            if 'loss' in checkpoint:
                print(f"   Final loss: {checkpoint['loss']:.4f}")
    
    def load_conditioning_image(self, image_path: str, target_size: tuple = None) -> torch.Tensor:
        """Load and preprocess conditioning image."""
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Conditioning image not found: {image_path}")
        
        # Load image
        image = Image.open(image_path).convert('RGB')
        
        # Resize if target size specified
        if target_size is not None:
            image = image.resize(target_size, Image.LANCZOS)
        
        # Convert to tensor [C, H, W] and normalize to [0, 1]
        image_tensor = torch.from_numpy(np.array(image)).float() / 255.0
        image_tensor = image_tensor.permute(2, 0, 1)  # HWC -> CHW
        
        return image_tensor.to(device=self.device, dtype=self.torch_dtype)
    
    def generate_video(
        self,
        conditioning_image: Optional[Union[str, torch.Tensor]] = None,
        num_frames: int = 16,
        height: int = 256,
        width: int = 256,
        num_samples: int = 1,
        sample_steps: int = 1,
        cfg_scale: float = 7.5,
        seed: Optional[int] = None,
        verbose: bool = True
    ) -> torch.Tensor:
        """
        Generate video samples.
        
        Args:
            conditioning_image: Path to conditioning image or tensor
            num_frames: Number of frames to generate
            height: Video height
            width: Video width  
            num_samples: Number of samples to generate
            sample_steps: Number of sampling steps (1 for single-step)
            cfg_scale: Classifier-free guidance scale
            seed: Random seed for reproducibility
            verbose: Whether to show progress
            
        Returns:
            Generated video tensor of shape [num_samples, 3, num_frames, height, width]
        """
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        
        # Prepare conditioning
        conditioning_frame = None
        if conditioning_image is not None:
            if isinstance(conditioning_image, str):
                conditioning_frame = self.load_conditioning_image(
                    conditioning_image, target_size=(width, height)
                )
            else:
                conditioning_frame = conditioning_image.to(
                    device=self.device, dtype=self.torch_dtype
                )
            
            # Add batch dimension if needed
            if conditioning_frame.dim() == 3:
                conditioning_frame = conditioning_frame.unsqueeze(0)
            
            # Repeat for multiple samples
            if conditioning_frame.shape[0] == 1 and num_samples > 1:
                conditioning_frame = conditioning_frame.repeat(num_samples, 1, 1, 1)
        
        if verbose:
            print(f"🎬 Generating {num_samples} video(s):")
            print(f"   Frames: {num_frames}")
            print(f"   Resolution: {width}x{height}")
            print(f"   Sample steps: {sample_steps}")
            print(f"   CFG scale: {cfg_scale}")
            print(f"   Conditioning: {'Yes' if conditioning_frame is not None else 'No'}")
            if seed is not None:
                print(f"   Seed: {seed}")
        
        start_time = time.time()
        
        with torch.no_grad():
            with torch.amp.autocast_mode.autocast(device_type=self.device.type):
                generated_videos = self.video_flow.sample(
                    model=self.model,
                    conditioning_frame=conditioning_frame,
                    num_frames=num_frames,
                    height=height,
                    width=width,
                    batch_size=num_samples,
                    sample_steps=sample_steps,
                    device=self.device,
                    cfg_scale=cfg_scale,
                )
        
        generation_time = time.time() - start_time
        
        if verbose:
            print(f"✅ Generation completed in {generation_time:.2f}s")
            print(f"   Output shape: {generated_videos.shape}")
            print(f"   Value range: [{generated_videos.min():.3f}, {generated_videos.max():.3f}]")
        
        return generated_videos

    
    def _create_video_grid(self, videos: np.ndarray, grid_size: tuple = None) -> np.ndarray:
        
        """Create a grid of videos for visualization."""
        
        B, T, H, W, C = videos.shape
        
        if grid_size is None:
            # Auto-determine grid size
            cols = int(np.ceil(np.sqrt(B)))
            rows = int(np.ceil(B / cols))
        else:
            rows, cols = grid_size
        
        # Create grid for each frame
        grid_frames = []
        for t in range(T):
            # Create empty grid frame
            grid_frame = np.zeros((rows * H, cols * W, C), dtype=np.uint8)
            
            # Fill grid with videos
            for i in range(B):
                row = i // cols
                col = i % cols
                if row < rows and col < cols:
                    y_start, y_end = row * H, (row + 1) * H
                    x_start, x_end = col * W, (col + 1) * W
                    grid_frame[y_start:y_end, x_start:x_end] = videos[i, t]
            
            grid_frames.append(grid_frame)
        
        return np.array(grid_frames)
    
    def save_videos(
        self,
        videos: torch.Tensor,
        output_dir: str,
        fps: int = 8,
        save_format: str = "mp4",
        prefix: str = "generated",
        save_grid: bool = False,
        grid_size: tuple = None
    ):
        """Save generated videos to files."""
        if not HAS_VIDEO_LIBS and save_format in ["mp4", "avi"]:
            print("⚠️ Video libraries not available. Saving as image sequences.")
            save_format = "gif"
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Convert to numpy and ensure correct format [B, T, H, W, C]
        videos_np = videos.cpu().float().numpy()
        videos_np = np.transpose(videos_np, (0, 2, 3, 4, 1))  # B, C, T, H, W -> B, T, H, W, C
        videos_np = np.clip(videos_np * 255, 0, 255).astype(np.uint8)
        
        for i, video in enumerate(videos_np):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            if save_format == "gif":
                output_path = output_dir / f"{prefix}_{i:03d}_{timestamp}.gif"
                imageio.mimsave(output_path, video, fps=fps, loop=0)
                
            elif save_format in ["mp4", "avi"]:
                output_path = output_dir / f"{prefix}_{i:03d}_{timestamp}.{save_format}"
                
                # Use imageio for video writing
                writer = imageio.get_writer(
                    output_path, 
                    fps=fps,
                    codec='libx264' if save_format == 'mp4' else 'mpeg4'
                )
                for frame in video:
                    writer.append_data(frame)
                writer.close()
                
            elif save_format == "frames":
                frame_dir = output_dir / f"{prefix}_{i:03d}_{timestamp}"
                frame_dir.mkdir(exist_ok=True)
                
                for j, frame in enumerate(video):
                    frame_path = frame_dir / f"frame_{j:04d}.png"
                    Image.fromarray(frame).save(frame_path)
                output_path = frame_dir
            
            else:
                raise ValueError(f"Unsupported save format: {save_format}")
            
            print(f"💾 Saved: {output_path}")
        
        if save_grid and len(videos_np) > 1:
            # Create and save grid video
            grid_video = self._create_video_grid(videos_np, grid_size)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            if save_format == "gif":
                grid_path = output_dir / f"{prefix}_grid_{timestamp}.gif"
                imageio.mimsave(grid_path, grid_video, fps=fps, loop=0)
            elif save_format in ["mp4", "avi"]:
                grid_path = output_dir / f"{prefix}_grid_{timestamp}.{save_format}"
                writer = imageio.get_writer(grid_path, fps=fps, codec='libx264' if save_format == 'mp4' else 'mpeg4')
                for frame in grid_video:
                    writer.append_data(frame)
                writer.close()
    
            print(f"📺 Grid saved: {grid_path}")
    
    def batch_generate(
        self,
        num_videos: int,
        conditioning_images: Optional[List[str]] = None,
        output_dir: str = "outputs",
        batch_size: int = 4,
        **generation_kwargs
    ):
        """Generate multiple videos in batches."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"🎬 Batch generation: {num_videos} videos")
        print(f"   Batch size: {batch_size}")
        print(f"   Output dir: {output_dir}")
        
        total_batches = (num_videos + batch_size - 1) // batch_size
        
        for batch_idx in range(total_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, num_videos)
            current_batch_size = end_idx - start_idx
            
            print(f"\n📦 Batch {batch_idx + 1}/{total_batches} (samples {start_idx + 1}-{end_idx})")
            
            # Get conditioning for this batch if provided
            batch_conditioning = None
            if conditioning_images:
                if len(conditioning_images) == 1:
                    # Same conditioning for all
                    batch_conditioning = conditioning_images[0]
                else:
                    # Different conditioning for each sample
                    batch_conditioning = conditioning_images[start_idx:end_idx]
                    if len(batch_conditioning) == 1:
                        batch_conditioning = batch_conditioning[0]
            
            # Generate videos
            videos = self.generate_video(
                conditioning_image=batch_conditioning,
                num_samples=current_batch_size,
                **generation_kwargs
            )
            
            # Save videos
            self.save_videos(
                videos,
                output_dir,
                prefix=f"batch_{batch_idx:03d}",
                **{k: v for k, v in generation_kwargs.items() 
                   if k in ['fps', 'save_format']}
            )


def main():
    """Main inference script."""
    parser = argparse.ArgumentParser(description="Video MeanFlow Inference")
    
    # Model and config
    parser.add_argument("--model", type=str, required=True, 
                       help="Path to model checkpoint")
    parser.add_argument("--config", type=str, default=None,
                       help="Path to config file (auto-detect if not specified)")
    
    # Generation parameters
    parser.add_argument("--conditioning-image", type=str, default=None,
                       help="Path to conditioning image")
    parser.add_argument("--num-frames", type=int, default=16,
                       help="Number of frames to generate")
    parser.add_argument("--height", type=int, default=256,
                       help="Video height")
    parser.add_argument("--width", type=int, default=256,
                       help="Video width")
    parser.add_argument("--num-samples", type=int, default=1,
                       help="Number of samples to generate")
    parser.add_argument("--sample-steps", type=int, default=1,
                       help="Number of sampling steps (1 for single-step)")
    parser.add_argument("--cfg-scale", type=float, default=1.0,
                       help="Classifier-free guidance scale")
    parser.add_argument("--seed", type=int, default=None,
                       help="Random seed for reproducibility")
    
    # Technical parameters
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to run inference on")
    parser.add_argument("--dtype", type=str, default="float32",
                       choices=["float32", "float16", "bfloat16"],
                       help="Data type for inference")
    parser.add_argument("--use-ema", action="store_true", default=True,
                       help="Use EMA weights if available")
    parser.add_argument("--no-ema", action="store_false", dest="use_ema",
                       help="Don't use EMA weights")
    
    # Output parameters
    parser.add_argument("--output-dir", type=str, default="outputs",
                       help="Output directory")
    parser.add_argument("--fps", type=int, default=8,
                       help="Frames per second for video output")
    parser.add_argument("--save-format", type=str, default="mp4",
                       choices=["mp4", "avi", "gif", "frames"],
                       help="Output format")
    parser.add_argument("--prefix", type=str, default="generated",
                       help="Filename prefix")
    
    # Batch generation
    parser.add_argument("--batch-size", type=int, default=4,
                       help="Batch size for generation")
    parser.add_argument("--num-videos", type=int, default=None,
                       help="Generate multiple videos in batches")
    
    parser.add_argument("--save-grid", action="store_true", 
                   help="Save videos as grid layout")
    parser.add_argument("--grid-size", type=int, nargs=2, default=None,
                    help="Grid size as rows cols (auto if not specified)")

    args = parser.parse_args()
    
    # Initialize inference pipeline
    try:
        inference = VideoMeanFlowInference(
            model_path=args.model,
            config_path=args.config,
            device=args.device,
            use_ema=args.use_ema,
            torch_dtype=args.dtype
        )
    except Exception as e:
        print(f"❌ Failed to initialize inference pipeline: {e}")
        return
    
    # Generate videos
    try:
        if args.num_videos is not None and args.num_videos > args.num_samples:
            # Batch generation mode
            inference.batch_generate(
                num_videos=args.num_videos,
                conditioning_images=[args.conditioning_image] if args.conditioning_image else None,
                output_dir=args.output_dir,
                batch_size=args.batch_size,
                num_frames=args.num_frames,
                height=args.height,
                width=args.width,
                sample_steps=args.sample_steps,
                cfg_scale=args.cfg_scale,
                seed=args.seed,
                fps=args.fps,
                save_format=args.save_format
            )
        else:
            # Single batch generation
            videos = inference.generate_video(
                conditioning_image=args.conditioning_image,
                num_frames=args.num_frames,
                height=args.height,
                width=args.width,
                num_samples=args.num_samples,
                sample_steps=args.sample_steps,
                cfg_scale=args.cfg_scale,
                seed=args.seed,
                verbose=True
            )
            
            # Save videos
            inference.save_videos(
                videos,
                output_dir=args.output_dir,
                fps=args.fps,
                save_format=args.save_format,
                prefix=args.prefix,
                save_grid=args.save_grid,
                grid_size=tuple(args.grid_size) if args.grid_size else None
            )
        
        print("\n✅ Inference completed successfully!")
        
    except Exception as e:
        print(f"❌ Inference failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()