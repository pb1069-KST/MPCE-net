"""
MPCE-Net v1 - src/core/logger.py
Generated on: 20260203_083806

=== IMPLEMENTATION PROMPT ===

Implement basic logging system.
Functions:
- setup_logger(config): Create logger with file and console output
- log_metrics(metrics, step): Log training/evaluation metrics
- log_experiment_info(config, model): Log experiment details
Keep it simple - file logging + console output, optional tensorboard.


=== IMPLEMENTATION GUIDELINES ===
1. Follow the MPCE-Net v1 design document specifications
2. Ensure compatibility with the config system
3. Include proper error handling and logging
4. Add comprehensive docstrings and type hints
5. Keep it simple and focused
6. Test with dummy data first

=== DEPENDENCIES ===
- torch>=2.0.0
- numpy>=1.24.0
- pandas>=2.0.0
- Other dependencies as specified in requirements.txt

=== NEXT STEPS ===
1. Implement the core functionality based on the prompt
2. Add error handling and input validation
3. Test with simple examples
4. Add to main integration when ready
"""

# TODO: Implement the functionality described in the prompt above
"""
MPCE-Net v1 - Experiment Logging System
Provides comprehensive logging for experiments with file and console output.
"""

import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, Union, TextIO
import json

import numpy as np

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False


class MPCELogger:
    """
    Comprehensive logging system for MPCE-Net experiments.
    Supports console output, file logging, and optional TensorBoard.
    """

    def __init__(
        self,
        name: str = "mpce",
        log_dir: str = "outputs/experiments",
        level: str = "INFO",
        console_output: bool = True,
        file_output: bool = True,
        tensorboard: bool = False,
    ):
        """
        Initialize the MPCE logging system.

        Args:
            name: Logger name (usually experiment name)
            log_dir: Directory to save log files
            level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
            console_output: Enable console logging
            file_output: Enable file logging
            tensorboard: Enable TensorBoard logging
        """
        self.name = name
        self.log_dir = Path(log_dir)
        self.level = getattr(logging, level.upper())
        self.console_output = console_output
        self.file_output = file_output
        self.tensorboard = tensorboard and TENSORBOARD_AVAILABLE

        # Create log directory
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Initialize loggers
        self._setup_python_logger()
        self._setup_tensorboard_logger()

        # Metrics storage
        self.metrics_history = []
        self.step_counter = 0

    def _setup_python_logger(self):
        """Set up Python logging with file and console handlers."""
        self.logger = logging.getLogger(self.name)
        self.logger.setLevel(self.level)

        # Clear any existing handlers
        self.logger.handlers.clear()

        # Create formatter
        formatter = logging.Formatter(
            "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        # Console handler
        if self.console_output:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(self.level)
            console_handler.setFormatter(formatter)
            self.logger.addHandler(console_handler)

        # File handler
        if self.file_output:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file = self.log_dir / f"{self.name}_{timestamp}.log"
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(self.level)
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)

            self.log_file_path = log_file
            self.info(f"Log file created: {log_file}")

    def _setup_tensorboard_logger(self):
        """Set up TensorBoard logging if enabled."""
        if self.tensorboard:
            if not TENSORBOARD_AVAILABLE:
                self.warning("TensorBoard requested but not available")
                self.tensorboard = False
                self.tb_writer = None
            else:
                tb_dir = self.log_dir / "tensorboard"
                self.tb_writer = SummaryWriter(tb_dir)
                self.info(f"TensorBoard logging enabled: {tb_dir}")
        else:
            self.tb_writer = None

    def debug(self, message: str):
        """Log debug message."""
        self.logger.debug(message)

    def info(self, message: str):
        """Log info message."""
        self.logger.info(message)

    def warning(self, message: str):
        """Log warning message."""
        self.logger.warning(message)

    def error(self, message: str):
        """Log error message."""
        self.logger.error(message)

    def critical(self, message: str):
        """Log critical message."""
        self.logger.critical(message)

    def log_metrics(
        self,
        metrics: Dict[str, Union[float, int]],
        step: Optional[int] = None,
        prefix: str = "",
    ):
        """
        Log metrics to all configured outputs.

        Args:
            metrics: Dictionary of metric names and values
            step: Step number (auto-increment if None)
            prefix: Prefix for metric names (e.g., "train/", "test/")
        """
        if step is None:
            step = self.step_counter
            self.step_counter += 1

        # Format metrics for console/file logging
        metric_strs = []
        for name, value in metrics.items():
            full_name = f"{prefix}{name}" if prefix else name
            if isinstance(value, float):
                metric_strs.append(f"{full_name}: {value:.6f}")
            else:
                metric_strs.append(f"{full_name}: {value}")

        metrics_msg = f"Step {step} | " + " | ".join(metric_strs)
        self.info(metrics_msg)

        # Store metrics
        metric_entry = {
            "step": step,
            "timestamp": datetime.now().isoformat(),
            "metrics": {f"{prefix}{k}" if prefix else k: v for k, v in metrics.items()},
        }
        self.metrics_history.append(metric_entry)

        # TensorBoard logging
        if self.tb_writer is not None:
            for name, value in metrics.items():
                full_name = f"{prefix}{name}" if prefix else name
                if isinstance(value, (int, float)):
                    self.tb_writer.add_scalar(full_name, value, step)

    def log_experiment_info(
        self, config: Dict[str, Any], model_info: Optional[Dict[str, Any]] = None
    ):
        """
        Log experiment configuration and model information.

        Args:
            config: Experiment configuration
            model_info: Model information (parameters, architecture, etc.)
        """
        self.info("=" * 60)
        self.info("MPCE-Net Experiment Information")
        self.info("=" * 60)

        # Log basic experiment info
        if "experiment" in config:
            exp_config = config["experiment"]
            self.info(f"Experiment Name: {exp_config.get('name', 'unnamed')}")
            self.info(f"Version: {exp_config.get('version', 'unknown')}")
            self.info(f"Description: {exp_config.get('description', 'no description')}")
            self.info(f"Seed: {exp_config.get('seed', 'not set')}")
            self.info(f"Device: {exp_config.get('device', 'auto')}")

        # Log model configuration
        if "model" in config:
            model_config = config["model"]
            self.info("Model Configuration:")
            self.info(f"  Architecture: {model_config.get('name', 'MPCE-Net')}")
            self.info(f"  Perspectives (K): {model_config.get('K', 'not set')}")
            self.info(f"  Steps (T): {model_config.get('T', 'not set')}")

            if "selector" in model_config:
                selector = model_config["selector"]
                self.info(
                    f"  Selector: {selector.get('hidden_size')}h x {selector.get('num_layers')}L"
                )

            if "backbone" in model_config:
                backbone = model_config["backbone"]
                self.info(
                    f"  Backbone: {backbone.get('hidden_size')}h x {backbone.get('num_layers')}L"
                )

        # Log training configuration
        if "training" in config:
            train_config = config["training"]
            self.info("Training Configuration:")
            self.info(
                f"  Learning Rate: {train_config.get('learning_rate', 'not set')}"
            )
            self.info(
                f"  Batch Size: {config.get('data', {}).get('batch_size', 'not set')}"
            )
            self.info(f"  Max Epochs: {train_config.get('max_epochs', 'not set')}")
            self.info(f"  Optimizer: {train_config.get('optimizer', 'not set')}")

        # Log model information if provided
        if model_info:
            self.info("Model Information:")
            for key, value in model_info.items():
                self.info(f"  {key}: {value}")

        # Save configuration to file
        config_file = self.log_dir / f"{self.name}_config.json"
        try:
            with open(config_file, "w") as f:
                json.dump(config, f, indent=2, default=str)
            self.info(f"Configuration saved: {config_file}")
        except Exception as e:
            self.warning(f"Could not save configuration: {e}")

        self.info("=" * 60)

    def log_model_summary(self, model_summary: str):
        """
        Log model architecture summary.

        Args:
            model_summary: String representation of model architecture
        """
        self.info("Model Architecture Summary:")
        self.info("-" * 40)
        for line in model_summary.split("\n"):
            if line.strip():
                self.info(f"  {line}")
        self.info("-" * 40)

    def save_metrics(self, filename: Optional[str] = None):
        """
        Save metrics history to JSON file.

        Args:
            filename: Custom filename (auto-generated if None)
        """
        if not self.metrics_history:
            self.warning("No metrics to save")
            return

        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{self.name}_metrics_{timestamp}.json"

        metrics_file = self.log_dir / filename

        try:
            with open(metrics_file, "w") as f:
                # Convert numpy types to Python types for JSON serialization
                serializable_history = []
                for entry in self.metrics_history:
                    serializable_entry = {
                        "step": int(entry["step"]),
                        "timestamp": entry["timestamp"],
                        "metrics": {},
                    }

                    for key, value in entry["metrics"].items():
                        if isinstance(value, (np.integer, np.int64, np.int32)):
                            serializable_entry["metrics"][key] = int(value)
                        elif isinstance(value, (np.floating, np.float64, np.float32)):
                            serializable_entry["metrics"][key] = float(value)
                        else:
                            serializable_entry["metrics"][key] = value

                    serializable_history.append(serializable_entry)

                json.dump(serializable_history, f, indent=2)
            self.info(f"Metrics saved: {metrics_file}")
            return metrics_file
        except Exception as e:
            self.error(f"Could not save metrics: {e}")
            return None

    def close(self):
        """Clean up logging resources."""
        # Save metrics before closing
        self.save_metrics()

        # Close TensorBoard writer
        if self.tb_writer is not None:
            self.tb_writer.close()
            self.info("TensorBoard writer closed")

        # Close file handlers
        for handler in self.logger.handlers[:]:
            if isinstance(handler, logging.FileHandler):
                handler.close()
                self.logger.removeHandler(handler)

        self.info("Logger closed")


def setup_logger(
    config: Dict[str, Any], experiment_name: Optional[str] = None
) -> MPCELogger:
    """
    Set up MPCE logger from configuration.

    Args:
        config: Configuration dictionary
        experiment_name: Override experiment name

    Returns:
        Configured MPCELogger instance
    """
    # Extract logging configuration
    log_config = config.get("logging", {})

    # Determine experiment name
    if experiment_name is None:
        experiment_name = config.get("experiment", {}).get("name", "mpce_experiment")

    # Set up logger with configuration
    logger = MPCELogger(
        name=experiment_name,
        log_dir=config.get("experiment", {}).get("output_dir", "outputs/experiments"),
        level=log_config.get("level", "INFO"),
        console_output=log_config.get("log_to_console", True),
        file_output=log_config.get("log_to_file", True),
        tensorboard=log_config.get("use_tensorboard", False),
    )

    return logger


def get_logger(name: str = "mpce") -> logging.Logger:
    """
    Get Python logger by name.

    Args:
        name: Logger name

    Returns:
        Python logger instance
    """
    return logging.getLogger(name)


if __name__ == "__main__":
    # Basic functionality test
    print("Testing MPCE-Net logging system...")

    # Test basic logging
    logger = MPCELogger(name="test", log_dir="outputs/test_logs")

    logger.info("Testing basic logging functionality")
    logger.debug("This is a debug message")
    logger.warning("This is a warning message")
    logger.error("This is an error message")

    # Test metrics logging
    print("\nTesting metrics logging...")
    test_metrics = {
        "accuracy": 0.85,
        "loss": 0.234,
        "hit_time": 3.2,
        "coalition_size": 5,
    }
    logger.log_metrics(test_metrics, step=1, prefix="train/")
    logger.log_metrics({"val_accuracy": 0.82, "val_loss": 0.298}, step=1, prefix="val/")

    # Test experiment info logging
    print("\nTesting experiment info logging...")
    test_config = {
        "experiment": {
            "name": "test_experiment",
            "version": "1.0.0",
            "description": "Test logging system",
            "seed": 42,
            "device": "cpu",
        },
        "model": {
            "name": "MPCE-Net",
            "K": 4,
            "T": 8,
            "selector": {"hidden_size": 32, "num_layers": 5},
            "backbone": {"hidden_size": 64, "num_layers": 6},
        },
        "training": {"learning_rate": 1e-4, "optimizer": "adamw", "max_epochs": 100},
        "data": {"batch_size": 1024},
    }

    logger.log_experiment_info(test_config, {"total_parameters": 125000})

    # Test model summary logging
    print("\nTesting model summary logging...")
    model_summary = """MPCENet(
  (selector): Selector(32h x 5L)
  (backbone): Backbone(64h x 6L)  
  (subset_builder): SubsetBuilder(ST-TopK)
)
Total parameters: 125,000"""

    logger.log_model_summary(model_summary)

    # Test configuration-based setup
    print("\nTesting configuration-based setup...")
    config_logger = setup_logger(test_config, "config_test")
    config_logger.info("Configuration-based logger working!")

    # Close loggers
    logger.close()
    config_logger.close()

    print("\nLogging system test completed!")
    print("Check 'outputs/test_logs/' for generated log files")
