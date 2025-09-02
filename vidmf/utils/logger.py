"""
Logging utilities for video training with Accelerate support.
"""

import os
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional

try:
    from accelerate.logging import get_logger
    from accelerate import Accelerator

    HAS_ACCELERATE = True
except ImportError:
    HAS_ACCELERATE = False


def setup_logger(
    name: str,
    log_dir: Path,
    accelerator: Optional["Accelerator"] = None,
    log_level: str = "INFO",
) -> logging.Logger:
    """
    Setup a logger with file and console output, compatible with Accelerate.
    
    Args:
        name: Logger name
        log_dir: Directory to save log files
        accelerator: Accelerate instance for distributed logging
        log_level: Logging level
        
    Returns:
        Configured logger instance
    """
    
    # Create log directory on main process
    if accelerator is None or accelerator.is_main_process:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)

    # Use accelerate logger if available
    if HAS_ACCELERATE and accelerator is not None:
        logger = get_logger(name, log_level=log_level)
        
        # Get the underlying logger to add handlers
        underlying_logger = logging.getLogger(name)
        
        # Only add handlers on main process to avoid duplicates
        if accelerator.is_main_process and not any(isinstance(h, logging.StreamHandler) for h in underlying_logger.handlers):
            
            # Console handler for terminal output
            console_handler = logging.StreamHandler()
            console_handler.setLevel(getattr(logging, log_level.upper()))
            
            # Create formatter
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            console_handler.setFormatter(formatter)
            underlying_logger.addHandler(console_handler)
            
            # File handler
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file = log_dir / f"{name}_{timestamp}.log"
            
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(getattr(logging, log_level.upper()))
            file_handler.setFormatter(formatter)
            underlying_logger.addHandler(file_handler)
            
    else:
        # Fallback to standard logging
        logger = logging.getLogger(name)
        logger.setLevel(getattr(logging, log_level.upper()))
        
        # Avoid duplicate handlers
        if not logger.handlers:
            # Console handler
            console_handler = logging.StreamHandler()
            console_handler.setLevel(getattr(logging, log_level.upper()))
            
            # Create formatter
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            console_handler.setFormatter(formatter)
            logger.addHandler(console_handler)
            
            # File handler
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file = log_dir / f"{name}_{timestamp}.log"
            
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(getattr(logging, log_level.upper()))
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
            
    return logger
