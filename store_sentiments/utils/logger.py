"""
Logging utilities for Store Sentiments application.

This module provides centralized logging configuration using loguru.
"""

import sys
from pathlib import Path
from typing import Optional

from loguru import logger

from store_sentiments.config import get_config


def setup_logger(
    log_file: Optional[Path] = None,
    level: Optional[str] = None,
    rotation: Optional[str] = None,
    retention: Optional[str] = None,
) -> None:
    """
    Set up application logging.

    Args:
        log_file: Path to log file (default from config)
        level: Log level (default from config)
        rotation: Log rotation policy (default from config)
        retention: Log retention policy (default from config)
    """
    config = get_config()

    # Remove default handler
    logger.remove()

    # Get settings from config or use provided values
    level = level or config.logging.level
    rotation = rotation or config.logging.rotation
    retention = retention or config.logging.retention

    # Add console handler with colors
    logger.add(
        sys.stderr,
        format=config.logging.format,
        level=level,
        colorize=True,
    )

    # Add file handler if log file specified
    if log_file is None:
        log_file = config.paths.logs_dir / "store_sentiments.log"

    logger.add(
        log_file,
        format=config.logging.format,
        level=level,
        rotation=rotation,
        retention=retention,
        compression="zip",
    )

    logger.info(f"Logging initialized - Level: {level}, File: {log_file}")


def get_logger(name: str):
    """
    Get a logger instance for a specific module.

    Args:
        name: Name of the module

    Returns:
        Logger instance
    """
    return logger.bind(name=name)
