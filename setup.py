#!/usr/bin/env python3

import os
import platform
from pathlib import Path
from setuptools import setup

OS = platform.system().lower()
ARCH = platform.machine().lower()

# Read the contents of README file
this_directory = Path(__file__).parent
try:
    long_description = (this_directory / "README.md").read_text()
except FileNotFoundError:
    long_description = "Video MeanFlow Pipeline - A complete video generation pipeline using MeanFlow on DiT architecture."


def get_requirements_filepath(device: str) -> str:
    root_dirpath = os.path.dirname(__file__)
    filepath = os.path.join(
        root_dirpath, "requirements", f"{OS}/{ARCH}/{device}/all.txt"
    )
    if not os.path.exists(filepath):
        raise RuntimeError(
            f"Unable to find requirements filepath for os={OS}, arch={ARCH}, {device=}"
        )
    return filepath


def get_requirements(filepath) -> list[str]:
    lines = []
    with open(filepath) as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#") and not line.startswith("--"):
                if (
                    "==" in line
                    or ">=" in line
                    or "<=" in line
                    or ">" in line
                    or "<" in line
                ):
                    lines.append(line)
    return lines


def get_base_requirements() -> list[str]:
    """Get base requirements without device-specific torch dependencies."""
    base_requirements = [
        "numpy>=1.21.0,<2.0.0",
        "tqdm>=4.64.0",
        "Pillow>=9.0.0",
        "imageio>=2.22.0",
        "torchcodec==0.2.0",
        "timm>=0.6.0",
        "opencv-python>=4.6.0",
    ]
    return base_requirements


def get_extras_require() -> dict[str, list[str]]:
    extras_require = {}

    # Development dependencies
    extras_require["dev"] = [
        "pytest>=7.0.0",
        "pytest-cov>=4.0.0",
    ]

    # Try to add device-specific requirements if available
    try:
        extras_require["cpu"] = get_requirements(
            get_requirements_filepath(device="cpu")
        )
    except RuntimeError:
        # Fallback for CPU if compiled requirements don't exist
        extras_require["cpu"] = get_base_requirements() + [
            "torch>=2.6.0",
            "torchvision>=0.21.0",
        ]

    if OS == "linux":
        try:
            extras_require["cu124"] = get_requirements(
                get_requirements_filepath(device="cu124")
            )
        except RuntimeError:
            # Fallback for CUDA if compiled requirements don't exist
            extras_require["cu124"] = get_base_requirements() + [
                "torch>=2.6.0",
                "torchvision>=0.21.0",
            ]

    # Optional dependencies
    extras_require["optional"] = [
        "bitsandbytes>=0.35.0",
        "wandb>=0.13.0",
        "accelerate>=0.15.0",
        "matplotlib>=3.5.0",
    ]

    # All dependencies (dev + optional)
    extras_require["all"] = extras_require["dev"] + extras_require["optional"]

    return extras_require


# =======================================
name = "vidmf"
version = "0.1.0"

setup(
    name=name,
    version=version,
    author="Video MeanFlow Team",
    description="A complete video generation pipeline using MeanFlow on DiT architecture",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=["vidmf"],
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Researchers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Multimedia :: Video",
    ],
    python_requires=">=3.8",
    install_requires=get_base_requirements(),
    extras_require=get_extras_require(),
    author_email="khantauhid313@gmail.com",
    entry_points={
        "console_scripts": [
            "vidmf-train=vidmf.training.train_video_meanflow:main",
            "vidmf-train-ddp=vidmf.training.train_video_meanflow_ddp:main",
            "vidmf-infer=vidmf.inference.infer_video_meanflow:main",
        ],
    },
)
