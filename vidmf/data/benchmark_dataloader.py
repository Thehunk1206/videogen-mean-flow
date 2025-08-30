"""
Video DataLoader Benchmarking Module

Comprehensive benchmarking tools for video data loading performance,
including CPU/GPU transfer analysis, worker optimization, and detailed metrics.
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
from loguru import logger

# Import video dataset components
from vidmf.data.video_dataset import VideoDataset, create_dataloader


def benchmark_dataloader(
    dataloader,
    num_batches: int = 10,
    warmup_batches: int = 2,
    device: str = "cpu",
    test_gpu_transfer: bool = False
) -> Dict[str, Any]:
    """
    Benchmark dataloader performance with detailed metrics.
    
    Args:
        dataloader: PyTorch DataLoader to benchmark
        num_batches: Number of batches to measure (excluding warmup)
        warmup_batches: Number of warmup batches to ignore
        device: Device for GPU transfer testing ("cpu" or "cuda")
        test_gpu_transfer: Whether to include GPU transfer time in measurements
        
    Returns:
        Dictionary with performance metrics:
        - avg_batch_time: Average time per batch
        - min_batch_time: Minimum batch time
        - max_batch_time: Maximum batch time  
        - std_batch_time: Standard deviation of batch times
        - total_time: Total benchmark time
        - fps: Frames per second throughput
        - videos_per_sec: Videos per second throughput
        - total_frames: Total frames processed
        - total_videos: Total videos processed
        - batch_times: List of individual batch times
        - avg_gpu_transfer_time: Average GPU transfer time (if applicable)
    """
    print(f"   📊 Running benchmark with {num_batches} batches (+ {warmup_batches} warmup)")
    if test_gpu_transfer:
        print(f"   🚀 Including GPU transfer time")
    
    batch_times = []
    gpu_transfer_times = []
    total_frames = 0
    total_videos = 0
    
    # Warmup iterations
    print("   🔥 Warming up...")
    for i in range(warmup_batches):
        start_time = time.time()
        batch = next(iter(dataloader))
        
        if test_gpu_transfer and device != "cpu":
            torch.cuda.synchronize()  # Ensure GPU operations complete
            gpu_start = time.time()
            batch_gpu = {
                'frames': batch['frames'].to(device, non_blocking=True),
                'first_frames': batch['first_frames'].to(device, non_blocking=True)
            }
            torch.cuda.synchronize()
            gpu_time = time.time() - gpu_start
        
        warmup_time = time.time() - start_time
        print(f"      Warmup batch {i+1}: {warmup_time:.3f}s")
    
    # Actual benchmark iterations
    print("   📈 Benchmarking...")
    overall_start = time.time()
    
    for i in range(num_batches):
        batch_start = time.time()
        batch = next(iter(dataloader))
        data_load_time = time.time() - batch_start
        
        gpu_transfer_time = 0
        if test_gpu_transfer and device != "cpu":
            torch.cuda.synchronize()
            gpu_start = time.time()
            batch_gpu = {
                'frames': batch['frames'].to(device, non_blocking=True),
                'first_frames': batch['first_frames'].to(device, non_blocking=True)
            }
            torch.cuda.synchronize()
            gpu_transfer_time = time.time() - gpu_start
            gpu_transfer_times.append(gpu_transfer_time)
        
        total_batch_time = data_load_time + gpu_transfer_time
        batch_times.append(total_batch_time)
        
        # Count frames and videos in this batch
        batch_size = batch['frames'].shape[0]
        frames_per_video = batch['frames'].shape[2]
        total_videos += batch_size
        total_frames += batch_size * frames_per_video
        
        if test_gpu_transfer and gpu_transfer_time > 0:
            print(f"      Batch {i+1}/{num_batches}: {total_batch_time:.3f}s (load: {data_load_time:.3f}s, GPU: {gpu_transfer_time:.3f}s)")
        else:
            print(f"      Batch {i+1}/{num_batches}: {total_batch_time:.3f}s")
    
    overall_time = time.time() - overall_start
    
    # Calculate statistics
    avg_batch_time = sum(batch_times) / len(batch_times)
    min_batch_time = min(batch_times)
    max_batch_time = max(batch_times)
    std_batch_time = (sum([(t - avg_batch_time)**2 for t in batch_times]) / len(batch_times))**0.5
    
    fps = total_frames / overall_time
    videos_per_sec = total_videos / overall_time
    
    result = {
        'avg_batch_time': avg_batch_time,
        'min_batch_time': min_batch_time,
        'max_batch_time': max_batch_time,
        'std_batch_time': std_batch_time,
        'total_time': overall_time,
        'fps': fps,
        'videos_per_sec': videos_per_sec,
        'total_frames': total_frames,
        'total_videos': total_videos,
        'batch_times': batch_times
    }
    
    if gpu_transfer_times:
        avg_gpu_time = sum(gpu_transfer_times) / len(gpu_transfer_times)
        result['avg_gpu_transfer_time'] = avg_gpu_time
        result['gpu_transfer_times'] = gpu_transfer_times
        
    return result


def benchmark_worker_configs(
    video_dir: str,
    batch_size: int = 4,
    num_frames: int = 32,
    frame_size: Tuple[int, int] = (256, 256),
    worker_configs: Optional[List[int]] = None,
    num_batches: int = 6,
    warmup_batches: int = 1,
    test_gpu: bool = True,
    **dataset_kwargs  # Only VideoDataset parameters
) -> Tuple[Dict[int, Dict], Dict[int, Dict]]:
    """
    Benchmark different worker configurations for both CPU and GPU scenarios.
    
    Args:
        video_dir: Path to video directory
        batch_size: Batch size for DataLoader
        num_frames: Number of frames per video
        frame_size: Frame dimensions (height, width)
        worker_configs: List of worker counts to test
        num_batches: Number of batches to benchmark per config
        warmup_batches: Number of warmup batches per config
        test_gpu: Whether to test GPU transfer performance
        **dataset_kwargs: Additional arguments for VideoDataset (NOT DataLoader)
        
    Returns:
        Tuple of (cpu_results, gpu_results) dictionaries
    """
    if worker_configs is None:
        worker_configs = [0, 1, 2, 4, 8] if torch.cuda.is_available() else [0, 1, 2, 4]
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("\n🔍 Why More Workers Can Be Slower:")
    print("   • Process overhead: Creating/managing multiple processes has cost")
    print("   • I/O bottleneck: Video decoding often limited by disk/decoder, not CPU")
    print("   • Memory bandwidth: Multiple workers may saturate memory bus")
    print("   • Small batches: Coordination overhead dominates with small workloads")
    print("   • GIL effects: Python coordination overhead even with multiprocessing")
    
    print("\n📋 Testing CPU-only Performance:")
    print("="*90)
    cpu_results = {}
    
    for num_workers in worker_configs:
        print(f"\n   🔧 Testing with {num_workers} workers (CPU only)...")
        
        # Create dataset first
        dataset = VideoDataset(
            video_dir=video_dir,
            num_frames=num_frames,
            frame_size=frame_size,
            **dataset_kwargs
        )
        
        # Create DataLoader with specific parameters
        from torch.utils.data import DataLoader
        from vidmf.data.video_dataset import collate_fn
        
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=False,  # Test without pin_memory first
            drop_last=True,
            collate_fn=collate_fn,
        )
        
        try:
            cpu_results[num_workers] = benchmark_dataloader(
                dataloader, num_batches=num_batches, warmup_batches=warmup_batches, 
                device="cpu", test_gpu_transfer=False
            )
        except Exception as e:
            print(f"      ❌ Failed with {num_workers} workers: {e}")
            continue
    
    gpu_results = {}
    if torch.cuda.is_available() and test_gpu:
        print("\n📋 Testing GPU Transfer Performance (pin_memory=True):")
        print("="*90)
        
        for num_workers in worker_configs:
            print(f"\n   🔧 Testing with {num_workers} workers (CPU→GPU transfer)...")
            
            # Create dataset first
            dataset = VideoDataset(
                video_dir=video_dir,
                num_frames=num_frames,
                frame_size=frame_size,
                **dataset_kwargs
            )
            
            # Create DataLoader with specific parameters
            dataloader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=True,  # Enable pinned memory for faster GPU transfer
                drop_last=True,
                collate_fn=collate_fn,
            )
            
            try:
                gpu_results[num_workers] = benchmark_dataloader(
                    dataloader, num_batches=num_batches, warmup_batches=warmup_batches,
                    device=device, test_gpu_transfer=True
                )
            except Exception as e:
                print(f"      ❌ Failed with {num_workers} workers: {e}")
                continue
    
    return cpu_results, gpu_results


def print_benchmark_results(
    cpu_results: Dict[int, Dict],
    gpu_results: Dict[int, Dict] = None
) -> Tuple[int, int]:
    """
    Print comprehensive benchmark results in a formatted table.
    
    Args:
        cpu_results: Results from CPU-only benchmarking
        gpu_results: Results from GPU transfer benchmarking (optional)
        
    Returns:
        Tuple of (best_cpu_workers, best_gpu_workers)
    """
    print("\n📊 Performance Comparison:")
    print("="*120)
    print(f"{'Workers':<8} {'CPU-Only':<25} {'GPU Transfer':<25} {'GPU Speedup':<15} {'Transfer Time':<15}")
    print(f"{'':8} {'(Avg/FPS)':<25} {'(Avg/FPS)':<25} {'Factor':<15} {'(ms)':<15}")
    print("-"*120)
    
    best_cpu_fps = 0
    best_gpu_fps = 0
    best_cpu_workers = 0
    best_gpu_workers = 0
    
    worker_configs = sorted(set(list(cpu_results.keys()) + (list(gpu_results.keys()) if gpu_results else [])))
    
    for num_workers in worker_configs:
        cpu_line = ""
        gpu_line = ""
        speedup_line = ""
        transfer_line = ""
        
        if num_workers in cpu_results:
            cpu_stats = cpu_results[num_workers]
            cpu_line = f"{cpu_stats['avg_batch_time']:.3f}s/{cpu_stats['fps']:.0f}"
            if cpu_stats['fps'] > best_cpu_fps:
                best_cpu_fps = cpu_stats['fps']
                best_cpu_workers = num_workers
        
        if gpu_results and num_workers in gpu_results:
            gpu_stats = gpu_results[num_workers]
            gpu_line = f"{gpu_stats['avg_batch_time']:.3f}s/{gpu_stats['fps']:.0f}"
            if gpu_stats['fps'] > best_gpu_fps:
                best_gpu_fps = gpu_stats['fps']
                best_gpu_workers = num_workers
                
            if num_workers in cpu_results:
                speedup = gpu_stats['fps'] / cpu_results[num_workers]['fps']
                speedup_line = f"{speedup:.2f}x"
                
            if 'avg_gpu_transfer_time' in gpu_stats:
                transfer_line = f"{gpu_stats['avg_gpu_transfer_time']*1000:.1f}ms"
        
        print(f"{num_workers:<8} {cpu_line:<25} {gpu_line:<25} {speedup_line:<15} {transfer_line:<15}")
    
    print("-"*120)
    print(f"🏆 Best CPU: {best_cpu_workers} workers at {best_cpu_fps:.0f} FPS")
    if gpu_results:
        print(f"🏆 Best GPU: {best_gpu_workers} workers at {best_gpu_fps:.0f} FPS")
        if best_gpu_fps > 0 and best_cpu_fps > 0:
            overall_speedup = best_gpu_fps / best_cpu_fps
            print(f"🚀 Overall GPU speedup: {overall_speedup:.2f}x")
    
    return best_cpu_workers, best_gpu_workers


def analyze_performance(
    cpu_results: Dict[int, Dict],
    gpu_results: Dict[int, Dict] = None,
    best_cpu_workers: int = 0,
    best_gpu_workers: int = 0
):
    """
    Provide performance analysis and recommendations.
    
    Args:
        cpu_results: Results from CPU-only benchmarking
        gpu_results: Results from GPU transfer benchmarking (optional)
        best_cpu_workers: Optimal number of CPU workers
        best_gpu_workers: Optimal number of GPU workers
    """
    print("\n💡 Performance Analysis:")
    if best_cpu_workers == 0:
        print("   • Single-threaded (0 workers) is fastest - indicates I/O bound workload")
        print("   • Video decoding is likely the bottleneck, not data processing")
        print("   • Consider: SSD storage, faster video codec, or pre-decoded frames")
    else:
        print(f"   • Optimal worker count: {best_cpu_workers} workers")
        print("   • Workload benefits from some parallelization")
    
    if gpu_results:
        print(f"   • GPU transfer adds overhead but may enable faster downstream processing")
        print(f"   • Consider async GPU transfer or pre-loading for training pipelines")
    
    # Memory usage info (if psutil is available)
    try:
        import psutil
        process = psutil.Process()
        memory_info = process.memory_info()
        print(f"\n💾 Memory Usage:")
        print(f"   • RSS: {memory_info.rss / 1024**2:.1f} MB")
        print(f"   • VMS: {memory_info.vms / 1024**2:.1f} MB")
    except ImportError:
        print(f"\n💾 Memory Usage: Install psutil for memory monitoring")


def benchmark_single_samples(
    dataset: VideoDataset,
    num_samples: int = 5
) -> Tuple[List[float], float]:
    """
    Benchmark individual sample loading times.
    
    Args:
        dataset: VideoDataset instance
        num_samples: Number of samples to benchmark
        
    Returns:
        Tuple of (sample_times, average_time)
    """
    print("\n⚡ Testing Sample Loading")
    sample_times = []
    
    num_samples = min(num_samples, len(dataset))
    for i in range(num_samples):
        start_time = time.time()
        sample = dataset[i]
        sample_time = time.time() - start_time
        sample_times.append(sample_time)
        print(f"✓ Sample {i+1}: {sample_time:.3f}s, shape: {sample['frames'].shape}")
    
    avg_time = np.mean(sample_times)
    print(f"✓ Average loading time: {avg_time:.3f}s")
    
    return sample_times, avg_time


def create_visualization(
    dataloader,
    output_file: str = "video_dataset_frames_grid.png",
    num_batches: int = 4,
    frames_per_batch: int = 32
) -> str:
    """
    Create a visualization grid of video frames from the dataloader.
    
    Args:
        dataloader: PyTorch DataLoader
        output_file: Output filename for the visualization
        num_batches: Number of batches (columns) to visualize
        frames_per_batch: Number of frames (rows) per batch
        
    Returns:
        Path to the saved visualization file
    """
    print("\n🎨 Creating Visualization")
    
    # Create grid: rows = frames, columns = batches
    fig, axes = plt.subplots(
        frames_per_batch, num_batches, figsize=(num_batches * 3, frames_per_batch * 3)
    )
    fig.suptitle(
        f"Video Frames: {frames_per_batch} frames from {num_batches} different batches",
        fontsize=14,
    )
    
    # Handle single batch case
    if num_batches == 1:
        axes = axes.reshape(-1, 1)
    
    # Get frames from different batches
    for batch_idx in range(num_batches):
        try:
            batch = next(iter(dataloader))
            frames = batch["frames"]  # (B, C, T, H, W)
            
            # Take first sample from batch
            video_frames = frames[0]  # (C, T, H, W)
            
            for frame_idx in range(frames_per_batch):
                if frame_idx < video_frames.shape[1]:  # Check if frame exists (T dimension)
                    # Get frame: (C, H, W)
                    frame = video_frames[:, frame_idx, :, :]
                    
                    # Convert to numpy for display
                    frame_np = frame.permute(1, 2, 0).numpy()
                    frame_np = np.clip(frame_np, 0, 1)
                    
                    axes[frame_idx, batch_idx].imshow(frame_np)
                    axes[frame_idx, batch_idx].set_title(f"B{batch_idx+1} F{frame_idx+1}")
                    axes[frame_idx, batch_idx].axis("off")
                else:
                    # No more frames available
                    axes[frame_idx, batch_idx].axis("off")
        
        except StopIteration:
            # No more batches available
            for frame_idx in range(frames_per_batch):
                axes[frame_idx, batch_idx].axis("off")
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    print(f"✓ Saved frames grid ({frames_per_batch}x{num_batches}) to {output_file}")
    
    return output_file


def run_comprehensive_benchmark(
    video_dir: str,
    batch_size: int = 4,
    num_frames: int = 32,
    frame_size: Tuple[int, int] = (256, 256),
    worker_configs: Optional[List[int]] = None,
    create_viz: bool = True,
    output_dir: str = ".",
    **dataset_kwargs  # Only VideoDataset parameters
) -> Dict[str, Any]:
    """
    Run a comprehensive benchmark of the video dataset and dataloader.
    
    Args:
        video_dir: Path to video directory
        batch_size: Batch size for DataLoader
        num_frames: Number of frames per video
        frame_size: Frame dimensions (height, width)
        worker_configs: List of worker counts to test
        create_viz: Whether to create visualization
        output_dir: Directory for output files
        **dataset_kwargs: Additional arguments for VideoDataset (NOT DataLoader)
        
    Returns:
        Dictionary with all benchmark results and metadata
    """
    print("🚀 Comprehensive Video DataLoader Benchmark")
    print("=" * 60)
    
    # Check GPU availability
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Device: {device}")
    if torch.cuda.is_available():
        print(f"🔧 GPU: {torch.cuda.get_device_name()}")
        print(f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # Test 1: Dataset Creation
    print("\n📊 Testing Dataset Creation")
    start_time = time.time()
    dataset = VideoDataset(
        video_dir=video_dir,
        num_frames=num_frames,
        frame_size=frame_size,
        validate_videos=False,
        return_first_frame=True,
        **dataset_kwargs
    )
    creation_time = time.time() - start_time
    
    print(f"✓ Dataset created in {creation_time:.2f}s")
    print(f"✓ Found {len(dataset)} valid videos")
    
    # Test 2: Sample Loading
    sample_times, avg_sample_time = benchmark_single_samples(dataset, num_samples=5)
    
    # Test 3: Worker Configuration Benchmarking
    cpu_results, gpu_results = benchmark_worker_configs(
        video_dir=video_dir,
        batch_size=batch_size,
        num_frames=num_frames,
        frame_size=frame_size,
        worker_configs=worker_configs,
        return_first_frame=True,
        **dataset_kwargs
    )
    
    # Print results
    best_cpu_workers, best_gpu_workers = print_benchmark_results(cpu_results, gpu_results)
    
    # Analysis
    analyze_performance(cpu_results, gpu_results, best_cpu_workers, best_gpu_workers)
    
    # Test 4: Visualization (optional)
    viz_file = None
    if create_viz:
        print("\n🔄 Loading Batch for Visualization")
        
        # Create dataset for visualization
        viz_dataset = VideoDataset(
            video_dir=video_dir,
            num_frames=num_frames,
            frame_size=frame_size,
            return_first_frame=True,
            **dataset_kwargs
        )
        
        # Create DataLoader for visualization
        from torch.utils.data import DataLoader
        from vidmf.data.video_dataset import collate_fn
        
        dataloader = DataLoader(
            viz_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=best_cpu_workers,
            pin_memory=False,
            drop_last=True,
            collate_fn=collate_fn,
        )
        
        viz_file = create_visualization(
            dataloader,
            output_file=os.path.join(output_dir, "video_dataset_frames_grid.png"),
            frames_per_batch=min(num_frames, 32)
        )
    
    # Summary
    print("\n📋 Benchmark Summary")
    print("=" * 60)
    print(f"✓ Videos found: {len(dataset)}")
    print(f"✓ Dataset creation time: {creation_time:.2f}s")
    print(f"✓ Average sample time: {avg_sample_time:.3f}s")
    print(f"✓ Best CPU config: {best_cpu_workers} workers")
    if gpu_results:
        print(f"✓ Best GPU config: {best_gpu_workers} workers")
    if viz_file:
        print(f"✓ Visualization saved: {viz_file}")
    
    print("\n🎉 Comprehensive benchmark completed!")
    
    return {
        'dataset_size': len(dataset),
        'creation_time': creation_time,
        'sample_times': sample_times,
        'avg_sample_time': avg_sample_time,
        'cpu_results': cpu_results,
        'gpu_results': gpu_results,
        'best_cpu_workers': best_cpu_workers,
        'best_gpu_workers': best_gpu_workers,
        'visualization_file': viz_file,
        'config': {
            'video_dir': video_dir,
            'batch_size': batch_size,
            'num_frames': num_frames,
            'frame_size': frame_size,
            'device': str(device)
        }
    }


def main():
    """
    Main function to run benchmark with default configuration.
    Can be called from command line or imported.
    """
    # Default configuration
    video_dir = "/disk1/flow_based_research/celebVQ/256x256"
    
    if not Path(video_dir).exists():
        print(f"❌ Video directory not found: {video_dir}")
        print("Please update the video_dir path or provide a valid path.")
        return
    
    # Run comprehensive benchmark
    results = run_comprehensive_benchmark(
        video_dir=video_dir,
        batch_size=8,
        num_frames=64,
        frame_size=(128, 128),
        worker_configs=[0],
        create_viz=True,
        augment=True
    )
    
    return results


if __name__ == "__main__":
    main()

