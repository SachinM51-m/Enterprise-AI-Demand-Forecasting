import os
import logging
from pathlib import Path

def setup_logger(name: str = "demand_forecasting") -> logging.Logger:
    """
    Configure and return a standardized logger with both console and file output.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        
        # Create console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Create formatters
        formatter = logging.Formatter(
            '[%(asctime)s] %(levelname)s - %(name)s: %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        # Optional: Save logs to a file in the project directory
        try:
            log_dir = get_project_root() / "logs"
            log_dir.mkdir(exist_ok=True)
            file_handler = logging.FileHandler(log_dir / "system.log", encoding='utf-8')
            file_handler.setLevel(logging.INFO)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except Exception as e:
            # Fallback if logging to file fails due to directory permissions
            logger.warning(f"Could not initialize file logging: {e}")
            
    return logger

def get_project_root() -> Path:
    """
    Returns the absolute path to the project root directory.
    """
    # Since utils.py is in project_root/src, parent is project_root
    return Path(__file__).resolve().parent.parent

def get_data_dir() -> Path:
    """
    Returns the path to the data directory.
    """
    data_dir = get_project_root() / "data"
    data_dir.mkdir(exist_ok=True)
    return data_dir

def get_model_dir() -> Path:
    """
    Returns the path to the models directory.
    """
    model_dir = get_project_root() / "models"
    model_dir.mkdir(exist_ok=True)
    return model_dir
