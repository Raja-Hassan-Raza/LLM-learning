"""
Production-grade logging utilities for LLM experiments
"""

import logging
import json
from datetime import datetime
from pathlib import Path


def setup_logger(name: str, log_dir: str = "./logs") -> logging.Logger:
    """
    Setup a structured logger with file and console handlers.
    
    Args:
        name: Logger name (typically __name__)
        log_dir: Directory to save log files
    
    Returns:
        logging.Logger configured for both file and console output
    """
    Path(log_dir).mkdir(exist_ok=True)
    
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    
    # Console handler (INFO level)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(console_format)
    
    # File handler (DEBUG level)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    file_handler = logging.FileHandler(f"{log_dir}/llm_{timestamp}.log")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(console_format)
    
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    
    return logger


def log_metrics(logger: logging.Logger, metrics: dict, stage: str = "train"):
    """
    Log metrics in structured JSON format.
    
    Args:
        logger: logging.Logger instance
        metrics: Dictionary of metrics to log
        stage: "train", "eval", or "test"
    """
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "stage": stage,
        **metrics
    }
    logger.info(json.dumps(log_entry))
