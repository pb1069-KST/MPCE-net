"""
MPCE-Net v1 - src/core/seed.py
Generated on: 20260203_083806

=== IMPLEMENTATION PROMPT ===

Implement deterministic seeding for reproducible experiments.
Functions:
- set_seed(seed): Set seeds for Python, NumPy, PyTorch (CPU/GPU)
- get_random_state(): Get current random state for checkpointing
Keep it simple - just basic seeding functionality.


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
MPCE-Net v1 - Deterministic Seeding System
Provides reproducible random number generation for experiments.
"""

import random
import os
from typing import Dict, Any, Optional
import warnings

import numpy as np

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    warnings.warn("PyTorch not available. Some seeding features will be disabled.")


def set_seed(seed: int, strict: bool = True) -> None:
    """
    Set seeds for all random number generators to ensure reproducible experiments.

    Args:
        seed: Random seed value (integer)
        strict: If True, enables additional deterministic behaviors (slower but more reproducible)

    Raises:
        ValueError: If seed is not a valid integer
        Warning: If CUDA is not available but strict mode is enabled
    """
    if not isinstance(seed, int) or seed < 0:
        raise ValueError(f"Seed must be a non-negative integer, got: {seed}")

    # Set Python built-in random seed
    random.seed(seed)

    # Set NumPy seed
    np.random.seed(seed)

    # Set PyTorch seeds (if available)
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)  # For multi-GPU setups

            if strict:
                # Additional CUDA deterministic settings (slower but more reproducible)
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
                # Set CUDA environment variable for even stricter determinism
                os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
                try:
                    torch.use_deterministic_algorithms(True)
                except RuntimeError as e:
                    warnings.warn(f"Could not enable deterministic algorithms: {e}")
        elif strict:
            warnings.warn("CUDA not available, some deterministic features disabled")

    # Set environment variable for Python hash randomization
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_random_state() -> Dict[str, Any]:
    """
    Get current random state from all generators for checkpointing.

    Returns:
        Dictionary containing random states that can be restored later
    """
    state = {
        "python_random": random.getstate(),
        "numpy_random": np.random.get_state(),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED", None),
    }

    if TORCH_AVAILABLE:
        state["torch_random"] = torch.get_rng_state()

        if torch.cuda.is_available():
            state["torch_cuda_random"] = torch.cuda.get_rng_state()
            if torch.cuda.device_count() > 1:
                state["torch_cuda_random_all"] = torch.cuda.get_rng_state_all()

    return state


def set_random_state(state: Dict[str, Any]) -> None:
    """
    Restore random state from a previously saved state dictionary.

    Args:
        state: Dictionary containing random states from get_random_state()

    Raises:
        KeyError: If required keys are missing from state dictionary
        RuntimeError: If state restoration fails
    """
    try:
        # Restore Python random state
        if "python_random" in state:
            random.setstate(state["python_random"])

        # Restore NumPy random state
        if "numpy_random" in state:
            np.random.set_state(state["numpy_random"])

        # Restore PyTorch random state (if available)
        if TORCH_AVAILABLE:
            if "torch_random" in state:
                torch.set_rng_state(state["torch_random"])

            # Restore CUDA random states
            if torch.cuda.is_available():
                if "torch_cuda_random" in state:
                    torch.cuda.set_rng_state(state["torch_cuda_random"])
                if "torch_cuda_random_all" in state:
                    torch.cuda.set_rng_state_all(state["torch_cuda_random_all"])

        # Restore Python hash seed
        if "pythonhashseed" in state and state["pythonhashseed"] is not None:
            os.environ["PYTHONHASHSEED"] = state["pythonhashseed"]

    except Exception as e:
        raise RuntimeError(f"Failed to restore random state: {e}")


def create_reproducible_generator(seed: int):
    """
    Create a PyTorch generator with a specific seed for reproducible sampling.

    Args:
        seed: Seed for the generator

    Returns:
        torch.Generator with the specified seed (None if PyTorch not available)
    """
    if not TORCH_AVAILABLE:
        warnings.warn("PyTorch not available, cannot create generator")
        return None

    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def verify_reproducibility(seed: int, test_size: int = 100) -> bool:
    """
    Verify that seeding works correctly by comparing random sequences.

    Args:
        seed: Seed to test
        test_size: Number of random values to generate for comparison

    Returns:
        True if reproducibility is verified, False otherwise
    """
    # Generate first sequence
    set_seed(seed)
    numpy_vals_1 = np.random.rand(test_size)
    python_vals_1 = [random.random() for _ in range(test_size)]

    if TORCH_AVAILABLE:
        torch_vals_1 = torch.rand(test_size)

    # Generate second sequence with same seed
    set_seed(seed)
    numpy_vals_2 = np.random.rand(test_size)
    python_vals_2 = [random.random() for _ in range(test_size)]

    if TORCH_AVAILABLE:
        torch_vals_2 = torch.rand(test_size)

    # Check if sequences are identical
    numpy_match = np.allclose(numpy_vals_1, numpy_vals_2)
    python_match = python_vals_1 == python_vals_2

    if TORCH_AVAILABLE:
        torch_match = torch.allclose(torch_vals_1, torch_vals_2)
        return torch_match and numpy_match and python_match
    else:
        return numpy_match and python_match


# Default seed for MPCE-Net experiments
DEFAULT_SEED = 42


if __name__ == "__main__":
    # Basic functionality test
    print("Testing MPCE-Net seeding system...")
    print(f"PyTorch available: {TORCH_AVAILABLE}")

    # Test basic seeding
    test_seed = 12345
    set_seed(test_seed)
    print(f"✓ Set seed to {test_seed}")

    # Test state saving and restoration
    print("Testing state save/restore...")
    state = get_random_state()
    val1 = np.random.rand()
    set_random_state(state)
    val2 = np.random.rand()
    print(f"Values match after state restore: {val1 == val2}")

    # Test reproducibility
    print("Testing reproducibility...")
    is_reproducible = verify_reproducibility(test_seed)
    print(f"Reproducibility verified: {is_reproducible}")

    # Test generator creation
    if TORCH_AVAILABLE:
        print("Testing generator creation...")
        gen = create_reproducible_generator(test_seed)
        val_gen = torch.rand(1, generator=gen).item()
        print(f"✓ Created generator with seed {test_seed}, sample value: {val_gen:.6f}")
    else:
        print("Skipping generator test (PyTorch not available)")

    print("All tests completed!")
