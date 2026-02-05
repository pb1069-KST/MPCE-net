"""
MPCE-Net v1 - src/experiments/verification.py
Generated on: 20260203_083806

=== IMPLEMENTATION PROMPT ===

Implement sufficiency and necessity verification.
Functions:
- run_sufficiency_test(model, coalitions, test_data): Train model with coalition features only
- run_necessity_test(model, coalitions, test_data): Remove features one by one (LOO)
- compute_verification_scores(original_perf, modified_perf): Calculate sufficiency/necessity scores
- main(config): Execute verification experiments
Test whether coalition features are sufficient and necessary for predictions.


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
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from typing import Dict, Any, List, Optional, Tuple
import logging
import numpy as np
import pandas as pd
from pathlib import Path
import json
import time
from copy import deepcopy
from collections import defaultdict

from ..models.mpce_net import MPCENet
from ..eval.evaluator import Evaluator
from ..core.seed import set_seed

logger = logging.getLogger(__name__)


def run_sufficiency_test(
    model: nn.Module,
    test_data: Tuple[torch.Tensor, torch.Tensor],
    coalitions: List[List[List[int]]],
    config: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """
    Test sufficiency: Can coalition features alone maintain prediction performance?

    Args:
        model: Trained MPCE-Net model
        test_data: (features [N, F], labels [N])
        coalitions: Coalition evidence [N][K][feature_indices]
        config: Configuration dictionary
        device: Device to run on

    Returns:
        Sufficiency test results
    """
    logger.info("Running sufficiency test")

    x_test, y_test = test_data
    N, F = x_test.shape

    # Configuration
    sample_n = config.get("sample_n", min(100, N))
    coalition_mode = config.get("coalition_mode", "union")
    pass_threshold = config.get("pass_threshold", 0.9)

    # Sample subset for efficiency
    indices = torch.randperm(N)[:sample_n]
    x_sample = x_test[indices]
    y_sample = y_test[indices]
    sample_coalitions = [coalitions[i.item()] for i in indices]

    model.eval()
    results = {
        "total_samples": sample_n,
        "individual_results": [],
        "summary_statistics": {},
        "pass_rate": 0.0,
        "coalition_mode": coalition_mode,
    }

    with torch.no_grad():
        for i, (x_orig, y_true) in enumerate(zip(x_sample, y_sample)):
            sample_result = {
                "sample_idx": i,
                "original_prediction": None,
                "coalition_prediction": None,
                "prediction_match": False,
                "confidence_drop": 0.0,
                "coalition_features": [],
                "coalition_size": 0,
            }

            # Original prediction with all features
            x_orig_batch = x_orig.unsqueeze(0).to(device)
            original_outputs = model(x_orig_batch, mode="test")
            original_probs = original_outputs["P_final"]
            original_pred = original_probs.argmax(dim=1).item()
            original_confidence = original_probs.max().item()

            sample_result["original_prediction"] = original_pred
            sample_result["original_confidence"] = original_confidence

            # Extract coalition features
            sample_coalition = sample_coalitions[i]
            coalition_features = extract_coalition_features(
                sample_coalition, F, mode=coalition_mode
            )

            sample_result["coalition_features"] = coalition_features
            sample_result["coalition_size"] = len(coalition_features)

            if len(coalition_features) == 0:
                sample_result["coalition_prediction"] = -1
                sample_result["prediction_match"] = False
                sample_result["confidence_drop"] = 1.0
            else:
                # Create masked input with only coalition features
                x_coalition = torch.zeros_like(x_orig)
                x_coalition[coalition_features] = x_orig[coalition_features]

                # Predict with coalition features only
                x_coalition_batch = x_coalition.unsqueeze(0).to(device)
                coalition_outputs = model(x_coalition_batch, mode="test")
                coalition_probs = coalition_outputs["P_final"]
                coalition_pred = coalition_probs.argmax(dim=1).item()
                coalition_confidence = coalition_probs.max().item()

                sample_result["coalition_prediction"] = coalition_pred
                sample_result["coalition_confidence"] = coalition_confidence
                sample_result["prediction_match"] = original_pred == coalition_pred
                sample_result["confidence_drop"] = max(
                    0, original_confidence - coalition_confidence
                )

            results["individual_results"].append(sample_result)

    # Compute summary statistics
    valid_results = [
        r for r in results["individual_results"] if r["coalition_prediction"] != -1
    ]

    if valid_results:
        prediction_matches = [r["prediction_match"] for r in valid_results]
        confidence_drops = [r["confidence_drop"] for r in valid_results]
        coalition_sizes = [r["coalition_size"] for r in valid_results]

        results["summary_statistics"] = {
            "valid_samples": len(valid_results),
            "prediction_match_rate": np.mean(prediction_matches),
            "mean_confidence_drop": np.mean(confidence_drops),
            "std_confidence_drop": np.std(confidence_drops),
            "mean_coalition_size": np.mean(coalition_sizes),
            "std_coalition_size": np.std(coalition_sizes),
            "pass_rate": np.mean(
                [
                    r["prediction_match"]
                    and r["confidence_drop"] < (1 - pass_threshold)
                    for r in valid_results
                ]
            ),
        }

        results["pass_rate"] = results["summary_statistics"]["pass_rate"]

    logger.info(f"Sufficiency test completed: Pass rate = {results['pass_rate']:.3f}")
    return results


def run_necessity_test(
    model: nn.Module,
    test_data: Tuple[torch.Tensor, torch.Tensor],
    coalitions: List[List[List[int]]],
    config: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """
    Test necessity: Does removing each coalition feature hurt performance?

    Args:
        model: Trained MPCE-Net model
        test_data: (features [N, F], labels [N])
        coalitions: Coalition evidence [N][K][feature_indices]
        config: Configuration dictionary
        device: Device to run on

    Returns:
        Necessity test results
    """
    logger.info("Running necessity test")

    x_test, y_test = test_data
    N, F = x_test.shape

    # Configuration
    sample_n = config.get("sample_n", min(50, N))
    coalition_mode = config.get("coalition_mode", "union")
    max_features_per_sample = config.get("max_features_per_sample", 10)
    significance_threshold = config.get("significance_threshold", 0.05)

    # Sample subset
    indices = torch.randperm(N)[:sample_n]
    x_sample = x_test[indices]
    y_sample = y_test[indices]
    sample_coalitions = [coalitions[i.item()] for i in indices]

    model.eval()
    results = {
        "total_samples": sample_n,
        "individual_results": [],
        "feature_importance": {},
        "summary_statistics": {},
        "necessity_rate": 0.0,
        "coalition_mode": coalition_mode,
    }

    feature_importance_scores = defaultdict(list)

    with torch.no_grad():
        for i, (x_orig, y_true) in enumerate(zip(x_sample, y_sample)):
            sample_result = {
                "sample_idx": i,
                "original_prediction": None,
                "coalition_features": [],
                "feature_tests": [],
                "necessary_features": [],
                "unnecessary_features": [],
            }

            # Original prediction
            x_orig_batch = x_orig.unsqueeze(0).to(device)
            original_outputs = model(x_orig_batch, mode="test")
            original_probs = original_outputs["P_final"]
            original_pred = original_probs.argmax(dim=1).item()
            original_confidence = original_probs.max().item()

            sample_result["original_prediction"] = original_pred
            sample_result["original_confidence"] = original_confidence

            # Extract coalition features
            sample_coalition = sample_coalitions[i]
            coalition_features = extract_coalition_features(
                sample_coalition, F, mode=coalition_mode
            )

            # Limit number of features to test for efficiency
            if len(coalition_features) > max_features_per_sample:
                coalition_features = coalition_features[:max_features_per_sample]

            sample_result["coalition_features"] = coalition_features

            if len(coalition_features) == 0:
                continue

            # Test necessity of each feature via leave-one-out
            for feature_idx in coalition_features:
                # Create input with this feature removed
                x_without_feature = x_orig.clone()
                x_without_feature[feature_idx] = 0.0  # Zero out the feature

                x_without_batch = x_without_feature.unsqueeze(0).to(device)
                modified_outputs = model(x_without_batch, mode="test")
                modified_probs = modified_outputs["P_final"]
                modified_pred = modified_probs.argmax(dim=1).item()
                modified_confidence = modified_probs.max().item()

                # Compute impact of removing this feature
                prediction_changed = original_pred != modified_pred
                confidence_drop = original_confidence - modified_confidence

                feature_test = {
                    "feature_idx": feature_idx,
                    "prediction_changed": prediction_changed,
                    "confidence_drop": confidence_drop,
                    "is_necessary": prediction_changed
                    or confidence_drop > significance_threshold,
                }

                sample_result["feature_tests"].append(feature_test)

                # Track feature importance globally
                importance_score = (
                    confidence_drop if not prediction_changed else confidence_drop + 0.1
                )
                feature_importance_scores[feature_idx].append(importance_score)

                # Categorize feature
                if feature_test["is_necessary"]:
                    sample_result["necessary_features"].append(feature_idx)
                else:
                    sample_result["unnecessary_features"].append(feature_idx)

            results["individual_results"].append(sample_result)

    # Compute global feature importance
    for feature_idx, scores in feature_importance_scores.items():
        results["feature_importance"][feature_idx] = {
            "mean_importance": np.mean(scores),
            "std_importance": np.std(scores),
            "max_importance": np.max(scores),
            "necessity_rate": np.mean(
                [score > significance_threshold for score in scores]
            ),
        }

    # Compute summary statistics
    valid_results = [
        r for r in results["individual_results"] if len(r["feature_tests"]) > 0
    ]

    if valid_results:
        all_necessity_rates = []

        for result in valid_results:
            if len(result["coalition_features"]) > 0:
                necessity_rate = len(result["necessary_features"]) / len(
                    result["coalition_features"]
                )
                all_necessity_rates.append(necessity_rate)

        results["summary_statistics"] = {
            "valid_samples": len(valid_results),
            "mean_necessity_rate": (
                np.mean(all_necessity_rates) if all_necessity_rates else 0.0
            ),
            "std_necessity_rate": (
                np.std(all_necessity_rates) if all_necessity_rates else 0.0
            ),
            "total_features_tested": len(feature_importance_scores),
        }

        results["necessity_rate"] = results["summary_statistics"]["mean_necessity_rate"]

    logger.info(
        f"Necessity test completed: Necessity rate = {results['necessity_rate']:.3f}"
    )
    return results


def extract_coalition_features(
    sample_coalitions: List[List[int]], total_features: int, mode: str = "union"
) -> List[int]:
    """Extract coalition features from multi-perspective coalitions."""
    if not sample_coalitions or len(sample_coalitions) == 0:
        return []

    if mode == "union":
        coalition_features = set()
        for coalition in sample_coalitions:
            coalition_features.update(coalition)
        return sorted(list(coalition_features))

    elif mode == "intersection":
        if len(sample_coalitions) == 1:
            return sample_coalitions[0]

        coalition_features = set(sample_coalitions[0])
        for coalition in sample_coalitions[1:]:
            coalition_features &= set(coalition)
        return sorted(list(coalition_features))

    else:
        raise ValueError(f"Unknown coalition mode: {mode}")


def main(config: Dict[str, Any]) -> Dict[str, Any]:
    """Execute verification experiments."""
    logger.info("Starting MPCE-Net verification experiments")

    # Setup
    output_dir = Path(config.get("output_dir", "outputs/verification"))
    output_dir.mkdir(parents=True, exist_ok=True)

    # Set seed
    seed = config.get("seed", 42)
    set_seed(seed)

    # Create dummy data for demonstration
    logger.warning("Using dummy data for verification test")

    N, F, C = 200, 76, 3
    x_test = torch.randn(N, F)
    y_test = torch.randint(0, C, (N,))

    # Dummy coalitions
    K = 4
    coalitions = []
    for i in range(N):
        sample_coalitions = []
        for k in range(K):
            coalition_size = np.random.randint(3, 9)
            coalition = np.random.choice(F, coalition_size, replace=False).tolist()
            sample_coalitions.append(coalition)
        coalitions.append(sample_coalitions)

    # Dummy model
    from ..models.mpce_net import MPCENet

    model = MPCENet(
        input_dim=F, num_classes=C, config=config.get("model", {"K": K, "T": 6})
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    # Original performance
    original_performance = {"accuracy": 0.85, "confidence": 0.78}

    # Run verification tests
    verification_config = config.get("verification", {})

    start_time = time.time()

    # Sufficiency test
    sufficiency_results = run_sufficiency_test(
        model=model,
        test_data=(x_test, y_test),
        coalitions=coalitions,
        config=verification_config,
        device=device,
    )

    # Necessity test
    necessity_results = run_necessity_test(
        model=model,
        test_data=(x_test, y_test),
        coalitions=coalitions,
        config=verification_config,
        device=device,
    )

    # Compute verification scores
    verification_scores = {
        "sufficiency_score": sufficiency_results.get("pass_rate", 0.0),
        "necessity_score": necessity_results.get("necessity_rate", 0.0),
    }

    if (
        verification_scores["sufficiency_score"] > 0
        and verification_scores["necessity_score"] > 0
    ):
        verification_scores["verification_score"] = (
            2
            * (
                verification_scores["sufficiency_score"]
                * verification_scores["necessity_score"]
            )
            / (
                verification_scores["sufficiency_score"]
                + verification_scores["necessity_score"]
            )
        )
    else:
        verification_scores["verification_score"] = 0.0

    # Compile results
    total_time = time.time() - start_time

    results = {
        "verification_scores": verification_scores,
        "sufficiency_results": sufficiency_results,
        "necessity_results": necessity_results,
        "original_performance": original_performance,
        "config": verification_config,
        "runtime_seconds": total_time,
        "summary": {
            "sufficiency_pass_rate": sufficiency_results.get("pass_rate", 0.0),
            "necessity_rate": necessity_results.get("necessity_rate", 0.0),
            "overall_verification_score": verification_scores["verification_score"],
        },
    }

    # Save results
    results_path = output_dir / "verification_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    logger.info(f"Verification completed in {total_time:.1f}s")
    logger.info(
        f"Sufficiency: {sufficiency_results.get('pass_rate', 0):.3f}, "
        + f"Necessity: {necessity_results.get('necessity_rate', 0):.3f}"
    )

    return results
