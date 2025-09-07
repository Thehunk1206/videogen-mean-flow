"""
Configuration dataclasses for Video MeanFlow training.
"""

from dataclasses import dataclass, field
from typing import List, Literal, Optional, Union
from pathlib import Path


@dataclass
class ExperimentConfig:
    """Experiment configuration."""

    name: str
    output_dir: str
    seed: int = 42
    resume_from: Optional[str] = None  # Path to checkpoint step, "latest", "best", or checkpoint dir
    auto_resume: bool = True  # Automatically find and resume from latest checkpoint


@dataclass
class DataConfig:
    """Data configuration."""

    video_dir: str
    sequence_length: int
    frame_size: int
    num_workers: int = 4
    pin_memory: bool = True
    augment: bool = True
    horizontal_flip_prob: float = 0.5
    validate_videos: bool = True
    cache_file: Optional[str] = None
    max_stride: int = 8


@dataclass
class ModelConfig:
    """Model configuration."""
    
    # Required fields first (no defaults)
    patch_size: int
    temporal_patch_size: int
    hidden_size: int
    depth: int
    num_heads: int
    
    # Optional fields with defaults
    in_channels: int = 3
    mlp_ratio: float = 4.0
    learn_sigma: bool = False
    use_appearance_conditioning: bool = True
    zero_reference_temporal: bool = True


@dataclass
class MeanFlowConfig:
    """MeanFlow configuration."""
    
    # Required fields first (no defaults)
    normalizer: List[Union[str, None]]
    
    # Optional fields with defaults
    time_sampler: Literal["logit_normal", "uniform"] = "logit_normal"
    time_mu: float = -0.4
    time_sigma: float = 1.0
    ratio_r_not_equal_t: float = 0.5
    cfg_omega: float = 0.5
    cfg_kappa: float = 0.3
    cfg_drop_prob: float = 0.1
    use_improved_cfg: bool = True


@dataclass
class TrainingConfig:
    """Training configuration."""
    
    # Required fields first (no defaults)
    batch_size: int
    num_epochs: int
    
    # Optional fields with defaults
    mixed_precision: Literal["no", "fp16", "bf16"] = "bf16"
    gradient_accumulation_steps: int = 1
    gradient_checkpointing: bool = False
    max_grad_norm: float = 1.0

    # Optimizer settings
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.999
    optimizer_type: str = "adamw"

    # Scheduler settings
    scheduler_type: Literal["cosine", "linear"] = "cosine"
    warmup_steps: int = 1000
    min_lr_ratio: float = 0.1


@dataclass
class EMAConfig:
    """EMA configuration."""

    enabled: bool = True
    decay: float = 0.999
    update_every: int = 1


@dataclass
class SamplingConfig:
    """Sampling configuration."""

    num_samples: int = 4
    batch_size: int = 1
    sample_steps: int = 1
    cfg_scale: float = 1.0
    save_format: Literal["mp4", "gif", "frames"] = "mp4"  # mp4, gif, frames
    fps: int = 8
    device: str = "cuda"


@dataclass
class LoggingConfig:
    """Logging configuration."""

    log_interval: int = 100
    save_interval: int = 10
    sample_interval: int = 20
    keep_last_n_checkpoints: int = 5


@dataclass
class VideoMeanFlowConfig:
    """Main configuration class containing all sub-configurations."""

    experiment: ExperimentConfig
    data: DataConfig
    model: ModelConfig
    meanflow: MeanFlowConfig
    training: TrainingConfig
    ema: EMAConfig
    sampling: SamplingConfig
    logging: LoggingConfig

    @classmethod
    def from_dict(cls, config_dict: dict) -> "VideoMeanFlowConfig":
        """Create config from dictionary (loaded from YAML)."""
        return cls(
            experiment=ExperimentConfig(**config_dict["experiment"]),
            data=DataConfig(**config_dict["data"]),
            model=ModelConfig(**config_dict["model"]),
            meanflow=MeanFlowConfig(**config_dict["meanflow"]),
            training=TrainingConfig(**config_dict["training"]),
            ema=EMAConfig(**config_dict["ema"]),
            sampling=SamplingConfig(**config_dict["sampling"]),
            logging=LoggingConfig(**config_dict["logging"]),
        )

    def to_dict(self) -> dict:
        """Convert config back to dictionary."""
        from dataclasses import asdict

        return asdict(self)


def create_default_config() -> VideoMeanFlowConfig:
    """Create a default configuration."""
    return VideoMeanFlowConfig(
        experiment=ExperimentConfig(
            name="video_meanflow_default", output_dir="./experiments", seed=42
        ),
        data=DataConfig(
            video_dir="/path/to/videos",
            sequence_length=16,
            frame_size=128,
            num_workers=4,
            pin_memory=True,
            augment=True,
            horizontal_flip_prob=0.5,
            validate_videos=True,
            cache_file=None,
            max_stride=8,
        ),
        model=ModelConfig(
            patch_size=4,
            temporal_patch_size=2,
            in_channels=3,
            hidden_size=768,
            depth=12,
            num_heads=12,
            mlp_ratio=4.0,
            learn_sigma=False,
            use_appearance_conditioning=True,
        ),
        meanflow=MeanFlowConfig(
            normalizer=["minmax", None, None],
            time_sampler="logit_normal",
            time_mu=-0.4,
            time_sigma=1.0,
            ratio_r_not_equal_t=0.5,
            use_first_frame_conditioning=True,
            cfg_omega=0.5,
            cfg_kappa=0.3,
            cfg_drop_prob=0.1,
            use_improved_cfg=True,
        ),
        training=TrainingConfig(
            batch_size=8,
            num_epochs=1000,
            mixed_precision="bf16",
            gradient_accumulation_steps=1,
            gradient_checkpointing=False,
            max_grad_norm=1.0,
            learning_rate=1e-4,
            weight_decay=1e-4,
            beta1=0.9,
            beta2=0.999,
        ),
        ema=EMAConfig(enabled=True, decay=0.999, update_every=1),
        sampling=SamplingConfig(
            num_samples=4,
            batch_size=1,
            sample_steps=1,
            cfg_scale=1.0,
            save_format="mp4",
            fps=8,
        ),
        logging=LoggingConfig(
            log_interval=100,
            save_interval=10,
            sample_interval=20,
            keep_last_n_checkpoints=5,
        ),
    )
