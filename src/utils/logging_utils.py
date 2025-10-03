import logging
import yaml
import os
from datetime import datetime
from typing import Dict

def setup_logging(config: Dict) -> None:
    """Set up logging configuration.
    
    Args:
        config: Configuration dictionary containing logging settings
    """
    log_config = config.get('logging', {})
    log_level = getattr(logging, log_config.get('level', 'INFO'))
    log_format = log_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    log_file = log_config.get('file', 'logs/churn_prediction.log')
    
    # Create logs directory if it doesn't exist
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    # Set up logging configuration
    logging.basicConfig(
        level=log_level,
        format=log_format,
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

def load_config(config_path: str = 'config/default.yml') -> Dict:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to the configuration file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

class ModelLogger:
    """Logger for model training and prediction events."""
    
    def __init__(self, model_name: str):
        """Initialize logger for a specific model.
        
        Args:
            model_name: Name of the model to log for
        """
        self.logger = logging.getLogger(f"model.{model_name}")
        self.model_name = model_name
        
    def log_training_start(self, data_shape: tuple) -> None:
        """Log the start of model training.
        
        Args:
            data_shape: Shape of the training data
        """
        self.logger.info(
            f"Started training {self.model_name} with data shape: {data_shape}"
        )
        
    def log_training_end(self, metrics: Dict) -> None:
        """Log the end of model training with metrics.
        
        Args:
            metrics: Dictionary of training metrics
        """
        self.logger.info(
            f"Completed training {self.model_name}. Metrics: {metrics}"
        )
        
    def log_prediction(self, data_shape: tuple, prediction_count: int) -> None:
        """Log prediction events.
        
        Args:
            data_shape: Shape of the prediction data
            prediction_count: Number of predictions made
        """
        self.logger.info(
            f"Made {prediction_count} predictions with {self.model_name} "
            f"on data with shape: {data_shape}"
        )
        
    def log_error(self, error: Exception, context: str = None) -> None:
        """Log error events.
        
        Args:
            error: The exception that occurred
            context: Additional context about the error
        """
        message = f"Error in {self.model_name}"
        if context:
            message += f" during {context}"
        message += f": {str(error)}"
        self.logger.error(message, exc_info=True)
        
    def log_validation_results(self, is_valid: bool, messages: list) -> None:
        """Log data validation results.
        
        Args:
            is_valid: Whether the data passed validation
            messages: List of validation messages
        """
        if is_valid:
            self.logger.info("Data validation passed")
        else:
            self.logger.warning("Data validation failed:")
            for msg in messages:
                self.logger.warning(msg)