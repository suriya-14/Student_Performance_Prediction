import os
import logging
import joblib
from typing import Any

def setup_logging(log_file_name: str = "pipeline.log") -> logging.Logger:
    """
    Sets up consolidated logging for console and file output.
    
    Args:
        log_file_name (str): Name of the log file.
        
    Returns:
        logging.Logger: Configured logger instance.
    """
    # Create logs directory if it does not exist
    os.makedirs("reports", exist_ok=True)
    log_path = os.path.join("reports", log_file_name)
    
    logger = logging.getLogger("StudentPerformancePrediction")
    
    # Avoid duplicate handlers if setup is called multiple times
    if logger.handlers:
        return logger
        
    logger.setLevel(logging.INFO)
    
    # Formatter for log messages
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s [%(filename)s:%(lineno)d] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # Console Handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File Handler
    file_handler = logging.FileHandler(log_path, encoding='utf-8')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    logger.info("Logging initialized. Logs will be written to %s", log_path)
    return logger

def save_artifact(obj: Any, file_path: str) -> None:
    """
    Saves a python object as a serialized joblib artifact.
    
    Args:
        obj (Any): The python object (model, scaler, dict) to save.
        file_path (str): File path where object should be saved.
    """
    dir_name = os.path.dirname(file_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    joblib.dump(obj, file_path)
    logger = logging.getLogger("StudentPerformancePrediction")
    logger.info("Successfully saved artifact to: %s", file_path)

def load_artifact(file_path: str) -> Any:
    """
    Loads a serialized joblib artifact.
    
    Args:
        file_path (str): File path of the serialized artifact.
        
    Returns:
        Any: The loaded python object.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Artifact not found at {file_path}")
    obj = joblib.load(file_path)
    logger = logging.getLogger("StudentPerformancePrediction")
    logger.info("Successfully loaded artifact from: %s", file_path)
    return obj
