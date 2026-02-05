"""
MPCE-Net v1 - src/config/loader.py
Generated on: 20260203_083806

=== IMPLEMENTATION PROMPT ===

Implement configuration loading system.
Functions:
- load_config(config_path, overrides=None): Load YAML config with CLI overrides
- validate_config(config): Basic validation of required fields
- resolve_paths(config): Convert relative paths to absolute
- merge_configs(base_config, override_config): Merge configuration dicts
Support nested dictionary access and parameter overrides.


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
import yaml
import os
from pathlib import Path
from typing import Dict, Any, Optional, List, Union
import logging
from copy import deepcopy

logger = logging.getLogger(__name__)


def load_config(
    config_path: Union[str, Path], overrides: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Load YAML configuration file with optional CLI overrides.

    Args:
        config_path: Path to YAML config file
        overrides: Dictionary of override parameters (e.g., {"train.lr": 0.01})

    Returns:
        Loaded and processed configuration dictionary

    Example:
        >>> config = load_config("configs/base.yaml", {"train.lr": 0.01})
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    logger.info(f"Loading config from {config_path}")

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ValueError(f"Failed to parse YAML config: {e}")
    except Exception as e:
        raise RuntimeError(f"Failed to load config file: {e}")

    if config is None:
        config = {}

    # Apply CLI overrides
    if overrides:
        config = apply_overrides(config, overrides)

    # Resolve relative paths
    config = resolve_paths(config, config_path.parent)

    # Basic validation
    validate_config(config)

    logger.info("Config loaded and validated successfully")
    return config


def validate_config(config: Dict[str, Any]) -> None:
    """
    Basic validation of required configuration fields.

    Args:
        config: Configuration dictionary to validate

    Raises:
        ValueError: If required fields are missing or invalid
    """
    required_sections = ["experiment", "data", "model"]

    for section in required_sections:
        if section not in config:
            raise ValueError(f"Required config section '{section}' not found")

    # Validate experiment section
    exp_config = config["experiment"]
    if "name" not in exp_config or not exp_config["name"]:
        raise ValueError("experiment.name is required")

    # Validate data section
    data_config = config["data"]
    required_data_fields = ["input_dim", "num_classes"]
    for field in required_data_fields:
        if field not in data_config:
            raise ValueError(f"data.{field} is required")

    # Validate model section
    model_config = config["model"]
    required_model_fields = ["K", "T"]  # perspectives, steps
    for field in required_model_fields:
        if field not in model_config:
            raise ValueError(f"model.{field} is required")

    # Validate positive integers
    positive_int_fields = [
        ("data", "input_dim"),
        ("data", "num_classes"),
        ("model", "K"),
        ("model", "T"),
    ]

    for section, field in positive_int_fields:
        value = config[section][field]
        if not isinstance(value, int) or value <= 0:
            raise ValueError(
                f"{section}.{field} must be a positive integer, got {value}"
            )

    logger.debug("Config validation passed")


def resolve_paths(config: Dict[str, Any], base_path: Path) -> Dict[str, Any]:
    """
    Convert relative paths to absolute paths based on config file location.

    Args:
        config: Configuration dictionary
        base_path: Base directory for resolving relative paths

    Returns:
        Configuration with resolved paths
    """
    config = deepcopy(config)

    # Fields that contain file paths
    path_fields = [
        ("data", "train_path"),
        ("data", "test_path"),
        ("experiment", "output_dir"),
    ]

    for section_key, field_key in path_fields:
        if section_key in config and field_key in config[section_key]:
            path_value = config[section_key][field_key]
            if path_value and not os.path.isabs(path_value):
                # Convert relative path to absolute
                abs_path = (base_path / path_value).resolve()
                config[section_key][field_key] = str(abs_path)
                logger.debug(
                    f"Resolved {section_key}.{field_key}: {path_value} -> {abs_path}"
                )

    return config


def merge_configs(
    base_config: Dict[str, Any], override_config: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Merge two configuration dictionaries, with override_config taking precedence.

    Args:
        base_config: Base configuration dictionary
        override_config: Override configuration dictionary

    Returns:
        Merged configuration dictionary
    """
    merged = deepcopy(base_config)

    def _merge_recursive(base: Dict[str, Any], override: Dict[str, Any]) -> None:
        for key, value in override.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                _merge_recursive(base[key], value)
            else:
                base[key] = deepcopy(value)

    _merge_recursive(merged, override_config)
    return merged


def apply_overrides(
    config: Dict[str, Any], overrides: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Apply CLI-style overrides to configuration using dot notation.

    Args:
        config: Base configuration dictionary
        overrides: Override parameters (e.g., {"train.lr": 0.01, "model.K": 6})

    Returns:
        Configuration with overrides applied

    Example:
        >>> config = {"train": {"lr": 0.001}, "model": {"K": 4}}
        >>> overrides = {"train.lr": 0.01, "model.K": 6}
        >>> result = apply_overrides(config, overrides)
        >>> # result: {"train": {"lr": 0.01}, "model": {"K": 6}}
    """
    config = deepcopy(config)

    for key, value in overrides.items():
        keys = key.split(".")
        current = config

        # Navigate to the parent dictionary
        for k in keys[:-1]:
            if k not in current:
                current[k] = {}
            elif not isinstance(current[k], dict):
                raise ValueError(f"Cannot override {key}: {k} is not a dictionary")
            current = current[k]

        # Set the final value
        final_key = keys[-1]
        logger.info(f"Override: {key} = {value}")
        current[final_key] = value

    return config


def load_multiple_configs(
    config_paths: List[Union[str, Path]], overrides: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Load and merge multiple configuration files.

    Args:
        config_paths: List of config file paths (later files override earlier ones)
        overrides: CLI overrides to apply after merging

    Returns:
        Merged configuration dictionary
    """
    if not config_paths:
        raise ValueError("At least one config path is required")

    # Load first config as base
    merged_config = load_config(config_paths[0], overrides=None)

    # Merge additional configs
    for config_path in config_paths[1:]:
        additional_config = load_config(config_path, overrides=None)
        merged_config = merge_configs(merged_config, additional_config)

    # Apply final overrides
    if overrides:
        merged_config = apply_overrides(merged_config, overrides)

    # Final validation
    validate_config(merged_config)

    return merged_config
