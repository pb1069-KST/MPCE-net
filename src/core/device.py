"""
MPCE-Net v1 - src/core/device.py
Generated on: 20260203_083806

=== IMPLEMENTATION PROMPT ===

Implement device management for GPU/CPU.
Functions:
- setup_device(device_spec): Auto-detect or set specific device
- get_device_info(): Get current device information
- cleanup_gpu_memory(): Clear GPU cache when needed
Support both single GPU and CPU-only training.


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
MPCE-Net v1 - Device Management System
Provides GPU/CPU device management for experiments.
"""
"""
MPCE-Net v1 - Device Management System
Provides GPU/CPU device management for experiments.
"""

import os
import platform
import subprocess
from typing import Dict, Any, Optional, Union
import warnings

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    warnings.warn("PyTorch not available. Device management will be limited.")


def setup_device(device_spec: Optional[Union[str, int]] = None) -> str:
    """
    Set up and return the best available device for computation.

    Args:
        device_spec: Device specification. Options:
            - None/'auto': Auto-detect best device
            - 'cpu': Force CPU usage
            - 'cuda': Use default CUDA device (cuda:0)
            - 'cuda:0', 'cuda:1', etc.: Use specific CUDA device
            - int: Use CUDA device with specified index

    Returns:
        Device string that can be used with torch.device()

    Raises:
        RuntimeError: If specified CUDA device is not available
        ValueError: If device_spec format is invalid
    """
    if not TORCH_AVAILABLE:
        print("PyTorch not available, using CPU")
        return "cpu"

    # Handle different device specifications
    if device_spec is None or device_spec == "auto":
        # Auto-detect best available device
        if torch.cuda.is_available():
            device = "cuda:0"  # Default to cuda:0
            print(f"Auto-detected device: {device} (GPU available)")
        else:
            device = "cpu"
            print(f"Auto-detected device: {device} (No GPU available)")

    elif device_spec == "cpu":
        device = "cpu"
        print(f"Using specified device: {device}")

    elif isinstance(device_spec, int):
        # Integer device index
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available but GPU device requested")
        if device_spec >= torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA device {device_spec} not available. "
                f"Only {torch.cuda.device_count()} devices found."
            )
        device = f"cuda:{device_spec}"
        print(f"Using specified device: {device}")

    elif isinstance(device_spec, str):
        if device_spec.startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA not available but CUDA device requested")

            # Handle CUDA device specification
            if device_spec == "cuda":
                # Default to cuda:0 if just "cuda" is specified
                device = "cuda:0"
                print(f"Using default CUDA device: {device}")
            elif ":" in device_spec:
                # Validate specific CUDA device
                try:
                    device_idx = int(device_spec.split(":")[1])
                    if device_idx >= torch.cuda.device_count():
                        raise RuntimeError(
                            f"CUDA device {device_idx} not available. "
                            f"Only {torch.cuda.device_count()} devices found."
                        )
                    device = device_spec
                    print(f"Using specified device: {device}")
                except ValueError:
                    raise ValueError(
                        f"Invalid CUDA device specification: {device_spec}"
                    )
            else:
                raise ValueError(
                    f"Invalid CUDA device specification: {device_spec}. "
                    f"Use 'cuda:0', 'cuda:1', etc."
                )
        else:
            raise ValueError(f"Invalid device specification: {device_spec}")

    else:
        raise ValueError(f"Invalid device specification type: {type(device_spec)}")

    # Set the device as default if it's CUDA (but don't use torch.cuda.set_device with string)
    if TORCH_AVAILABLE and device.startswith("cuda"):
        device_idx = int(device.split(":")[1]) if ":" in device else 0
        torch.cuda.set_device(device_idx)

    return device


def get_device_info() -> Dict[str, Any]:
    """
    Get comprehensive information about available devices.

    Returns:
        Dictionary containing device information
    """
    info = {
        "torch_available": TORCH_AVAILABLE,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
    }

    if TORCH_AVAILABLE:
        info.update(
            {
                "torch_version": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
            }
        )

        if torch.cuda.is_available():
            info.update(
                {
                    "cuda_version": torch.version.cuda,
                    "cudnn_version": torch.backends.cudnn.version(),
                    "cuda_device_count": torch.cuda.device_count(),
                    "current_device": torch.cuda.current_device(),
                    "cuda_devices": [],
                }
            )

            # Get info for each CUDA device
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                device_info = {
                    "device_id": i,
                    "name": props.name,
                    "total_memory": props.total_memory,
                    "total_memory_gb": round(props.total_memory / (1024**3), 2),
                    "major": props.major,
                    "minor": props.minor,
                    "multi_processor_count": props.multi_processor_count,
                }
                info["cuda_devices"].append(device_info)

    return info


def cleanup_gpu_memory() -> None:
    """
    Clean up GPU memory cache to free unused memory.
    """
    if not TORCH_AVAILABLE:
        print("PyTorch not available, skipping GPU cleanup")
        return

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        print("GPU memory cache cleared")
    else:
        print("No GPU available, skipping cleanup")


def get_memory_usage() -> Dict[str, Any]:
    """
    Get current memory usage information.

    Returns:
        Dictionary containing memory usage statistics
    """
    memory_info = {}

    if TORCH_AVAILABLE and torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            memory_info[f"cuda:{i}"] = {
                "allocated": torch.cuda.memory_allocated(i),
                "allocated_gb": round(torch.cuda.memory_allocated(i) / (1024**3), 2),
                "reserved": torch.cuda.memory_reserved(i),
                "reserved_gb": round(torch.cuda.memory_reserved(i) / (1024**3), 2),
                "max_allocated": torch.cuda.max_memory_allocated(i),
                "max_allocated_gb": round(
                    torch.cuda.max_memory_allocated(i) / (1024**3), 2
                ),
            }

    return memory_info


def set_gpu_memory_fraction(fraction: float, device: Optional[str] = None) -> None:
    """
    Set the memory fraction for GPU usage (if supported).

    Args:
        fraction: Fraction of GPU memory to use (0.0 to 1.0)
        device: Device to set memory fraction for (default: current device)
    """
    if not TORCH_AVAILABLE:
        warnings.warn("PyTorch not available, cannot set GPU memory fraction")
        return

    if not torch.cuda.is_available():
        warnings.warn("CUDA not available, cannot set GPU memory fraction")
        return

    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"Memory fraction must be between 0.0 and 1.0, got {fraction}")

    # This is a placeholder - PyTorch doesn't have direct memory fraction setting
    # In practice, you might use torch.cuda.set_memory_fraction() if available
    # or manage memory manually with memory pools
    warnings.warn(
        f"Memory fraction setting requested: {fraction}. "
        "Manual memory management may be required."
    )


def print_device_summary() -> None:
    """
    Print a summary of available devices and their capabilities.
    """
    print("MPCE-Net Device Summary")
    print("=" * 40)

    info = get_device_info()

    print(f"Platform: {info['platform']}")
    print(f"Python: {info['python_version']}")
    print(f"PyTorch Available: {info['torch_available']}")

    if info["torch_available"]:
        print(f"PyTorch Version: {info['torch_version']}")
        print(f"CUDA Available: {info['cuda_available']}")

        if info["cuda_available"]:
            print(f"CUDA Version: {info['cuda_version']}")
            print(f"CuDNN Version: {info['cudnn_version']}")
            print(f"GPU Count: {info['cuda_device_count']}")
            print(f"Current Device: cuda:{info['current_device']}")

            print("\nGPU Details:")
            for device in info["cuda_devices"]:
                print(f"  GPU {device['device_id']}: {device['name']}")
                print(f"    Memory: {device['total_memory_gb']} GB")
                print(f"    Compute Capability: {device['major']}.{device['minor']}")
        else:
            print("No CUDA devices available")
    else:
        print("PyTorch not available - limited functionality")


def validate_device_compatibility() -> bool:
    """
    Validate that the current setup is compatible with MPCE-Net requirements.

    Returns:
        True if setup is compatible, False otherwise
    """
    if not TORCH_AVAILABLE:
        print("⚠️  PyTorch not available - some features will be disabled")
        return False

    print("✓ PyTorch available")

    if torch.cuda.is_available():
        print("✓ CUDA available")

        # Check if we have enough GPU memory (at least 2GB recommended)
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            memory_gb = props.total_memory / (1024**3)
            if memory_gb < 2.0:
                print(
                    f"⚠️  GPU {i} has only {memory_gb:.1f}GB memory - may be insufficient"
                )
            else:
                print(f"✓ GPU {i} has {memory_gb:.1f}GB memory")

        return True
    else:
        print("⚠️  CUDA not available - will use CPU (slower training)")
        return True  # CPU is still compatible, just slower


if __name__ == "__main__":
    # Basic functionality test
    print("Testing MPCE-Net device management...")

    # Print device summary
    print_device_summary()

    print("\n" + "=" * 40)

    # Test device setup
    print("Testing device setup...")
    device = setup_device("auto")
    print(f"Selected device: {device}")

    # Test memory cleanup
    print("\nTesting memory cleanup...")
    cleanup_gpu_memory()

    # Test memory usage (if CUDA available)
    if TORCH_AVAILABLE and torch.cuda.is_available():
        print("\nTesting memory usage tracking...")
        memory_info = get_memory_usage()
        for device_name, usage in memory_info.items():
            print(f"{device_name}: {usage['allocated_gb']:.2f}GB allocated")

    # Validate compatibility
    print("\nValidating compatibility...")
    is_compatible = validate_device_compatibility()
    print(f"System compatible: {is_compatible}")

    print("\nDevice management test completed!")
