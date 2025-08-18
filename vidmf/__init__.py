"""
Video MeanFlow Pipeline

A complete video generation pipeline using MeanFlow on DiT architecture.
"""

from vidmf.models.video_dit_legacy import VideoDiT
from vidmf.models.video_meanflow import VideoMeanFlow
from vidmf.data.video_dataset import VideoDataset, create_dataloader

__version__ = "0.1.0"
__all__ = [
    "VideoDiT",
    "VideoMeanFlow", 
    "VideoDataset",
    "create_dataloader",
]
