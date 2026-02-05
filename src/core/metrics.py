"""
MPCE-Net v1 - src/core/metrics.py
Generated on: 20260203_083806

=== IMPLEMENTATION PROMPT ===

Implement all evaluation metrics for MPCE-Net.
Functions:
- compute_classification_metrics(y_true, y_pred): accuracy, f1, precision, recall, auc
- compute_hit_time_stats(t_hit): mean, std, distribution
- compute_coalition_stats(coalitions): sizes, overlaps, diversity
- compute_inference_metrics(): speed, memory usage
Return dictionaries with metric names and values.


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
MPCE-Net v1 - Comprehensive Evaluation Metrics
Provides all metrics needed for MPCE-Net evaluation and analysis.
"""

import time
import psutil
from collections import Counter
from typing import Dict, List, Union, Optional, Any, Tuple
import warnings

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class MetricsCalculator:
    """
    Comprehensive metrics calculator for MPCE-Net experiments.
    """

    def __init__(self):
        self.start_time = None
        self.memory_baseline = None

    def compute_classification_metrics(
        self,
        y_true: Union[np.ndarray, List],
        y_pred: Union[np.ndarray, List],
        y_prob: Optional[Union[np.ndarray, List]] = None,
        average: str = "weighted",
    ) -> Dict[str, float]:
        """
        Compute comprehensive classification metrics.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Prediction probabilities (for AUC metrics)
            average: Averaging strategy for multiclass ('weighted', 'macro', 'micro')

        Returns:
            Dictionary of classification metrics
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        if len(y_true) == 0 or len(y_pred) == 0:
            return {"error": "Empty predictions"}

        if len(y_true) != len(y_pred):
            return {"error": f"Shape mismatch: {len(y_true)} vs {len(y_pred)}"}

        metrics = {}

        try:
            # Basic classification metrics
            metrics["accuracy"] = accuracy_score(y_true, y_pred)
            metrics["precision"] = precision_score(
                y_true, y_pred, average=average, zero_division=0
            )
            metrics["recall"] = recall_score(
                y_true, y_pred, average=average, zero_division=0
            )
            metrics["f1_score"] = f1_score(
                y_true, y_pred, average=average, zero_division=0
            )

            # Class distribution
            unique_true = len(np.unique(y_true))
            unique_pred = len(np.unique(y_pred))
            metrics["num_classes_true"] = unique_true
            metrics["num_classes_pred"] = unique_pred

            # Confusion matrix statistics
            cm = confusion_matrix(y_true, y_pred)
            metrics["confusion_matrix_trace"] = np.trace(cm)
            metrics["confusion_matrix_sum"] = np.sum(cm)

            # AUC metrics (if probabilities provided)
            if y_prob is not None:
                y_prob = np.asarray(y_prob)

                # Handle different probability formats
                if y_prob.ndim == 1:
                    # Binary classification probabilities
                    if unique_true <= 2:
                        metrics["auroc"] = roc_auc_score(y_true, y_prob)
                        metrics["auprc"] = average_precision_score(y_true, y_prob)
                elif y_prob.ndim == 2:
                    # Multiclass probabilities
                    if unique_true > 2:
                        try:
                            # Multi-class AUC (one-vs-rest)
                            metrics["auroc"] = roc_auc_score(
                                y_true, y_prob, multi_class="ovr"
                            )
                            # AUPRC for multiclass (average over classes)
                            metrics["auprc"] = average_precision_score(
                                y_true, y_prob, average=average
                            )
                        except ValueError as e:
                            metrics["auc_error"] = str(e)
                    else:
                        # Binary case with 2D probabilities
                        metrics["auroc"] = roc_auc_score(y_true, y_prob[:, 1])
                        metrics["auprc"] = average_precision_score(y_true, y_prob[:, 1])

        except Exception as e:
            metrics["computation_error"] = str(e)

        return metrics

    def compute_hit_time_stats(
        self,
        t_hit: Union[np.ndarray, List, "torch.Tensor"],
        perspectives: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Compute hit-time statistics for MPCE-Net.

        Args:
            t_hit: Hit-time values [B, K] or [B*K]
            perspectives: Number of perspectives K (if flattened input)

        Returns:
            Dictionary of hit-time statistics
        """
        if TORCH_AVAILABLE and torch.is_tensor(t_hit):
            t_hit = t_hit.detach().cpu().numpy()

        t_hit = np.asarray(t_hit)

        if t_hit.size == 0:
            return {"error": "Empty hit-time data"}

        metrics = {}

        try:
            # Flatten if needed
            t_hit_flat = t_hit.flatten()

            # Basic statistics
            metrics["hit_time_mean"] = float(np.mean(t_hit_flat))
            metrics["hit_time_std"] = float(np.std(t_hit_flat))
            metrics["hit_time_min"] = float(np.min(t_hit_flat))
            metrics["hit_time_max"] = float(np.max(t_hit_flat))
            metrics["hit_time_median"] = float(np.median(t_hit_flat))

            # Percentiles
            metrics["hit_time_p25"] = float(np.percentile(t_hit_flat, 25))
            metrics["hit_time_p75"] = float(np.percentile(t_hit_flat, 75))
            metrics["hit_time_p90"] = float(np.percentile(t_hit_flat, 90))

            # Distribution shape
            if len(t_hit_flat) > 1:
                from scipy import stats

                metrics["hit_time_skewness"] = float(stats.skew(t_hit_flat))
                metrics["hit_time_kurtosis"] = float(stats.kurtosis(t_hit_flat))

            # If 2D array [B, K], compute perspective-wise stats
            if t_hit.ndim == 2:
                B, K = t_hit.shape

                # Per-perspective statistics
                for k in range(K):
                    perspective_hits = t_hit[:, k]
                    metrics[f"hit_time_perspective_{k}_mean"] = float(
                        np.mean(perspective_hits)
                    )
                    metrics[f"hit_time_perspective_{k}_std"] = float(
                        np.std(perspective_hits)
                    )

                # Cross-perspective statistics
                metrics["hit_time_perspective_variance"] = float(
                    np.var(np.mean(t_hit, axis=0))
                )
                metrics["hit_time_sample_variance"] = float(
                    np.var(np.mean(t_hit, axis=1))
                )

            # Decision speed categories
            total_samples = len(t_hit_flat)
            metrics["early_decisions_pct"] = float(
                np.sum(t_hit_flat <= 2) / total_samples * 100
            )
            metrics["late_decisions_pct"] = float(
                np.sum(t_hit_flat >= np.max(t_hit_flat) - 1) / total_samples * 100
            )

        except ImportError:
            # Handle scipy import error gracefully
            metrics["scipy_warning"] = "scipy not available for advanced stats"
        except Exception as e:
            metrics["computation_error"] = str(e)

        return metrics

    def compute_coalition_stats(
        self, coalitions: List[List[int]], total_features: Optional[int] = None
    ) -> Dict[str, float]:
        """
        Compute coalition statistics for explanation analysis.

        Args:
            coalitions: List of coalitions, where each coalition is a list of feature indices
            total_features: Total number of features available

        Returns:
            Dictionary of coalition statistics
        """
        if not coalitions or len(coalitions) == 0:
            return {"error": "Empty coalitions"}

        metrics = {}

        try:
            # Basic size statistics
            coalition_sizes = [len(coalition) for coalition in coalitions]
            metrics["coalition_size_mean"] = float(np.mean(coalition_sizes))
            metrics["coalition_size_std"] = float(np.std(coalition_sizes))
            metrics["coalition_size_min"] = float(np.min(coalition_sizes))
            metrics["coalition_size_max"] = float(np.max(coalition_sizes))
            metrics["coalition_size_median"] = float(np.median(coalition_sizes))

            # Distribution of sizes
            size_counter = Counter(coalition_sizes)
            most_common_size = size_counter.most_common(1)[0]
            metrics["most_common_coalition_size"] = most_common_size[0]
            metrics["most_common_size_frequency"] = most_common_size[1] / len(
                coalitions
            )

            # Feature usage statistics
            feature_counts = Counter()
            for coalition in coalitions:
                feature_counts.update(coalition)

            if feature_counts:
                usage_values = list(feature_counts.values())
                metrics["feature_usage_mean"] = float(np.mean(usage_values))
                metrics["feature_usage_std"] = float(np.std(usage_values))

                # Most/least used features
                most_used = feature_counts.most_common(1)[0]
                least_used = feature_counts.most_common()[-1]

                metrics["most_used_feature_id"] = most_used[0]
                metrics["most_used_feature_count"] = most_used[1]
                metrics["least_used_feature_id"] = least_used[0]
                metrics["least_used_feature_count"] = least_used[1]

                # Feature coverage
                unique_features_used = len(feature_counts)
                metrics["unique_features_used"] = unique_features_used

                if total_features:
                    metrics["feature_coverage_ratio"] = (
                        unique_features_used / total_features
                    )

            # Pairwise coalition overlap (Jaccard similarity)
            if len(coalitions) > 1:
                overlaps = []
                for i in range(len(coalitions)):
                    for j in range(i + 1, len(coalitions)):
                        set_i = set(coalitions[i])
                        set_j = set(coalitions[j])

                        if len(set_i) == 0 and len(set_j) == 0:
                            jaccard = 1.0
                        elif len(set_i.union(set_j)) == 0:
                            jaccard = 0.0
                        else:
                            jaccard = len(set_i.intersection(set_j)) / len(
                                set_i.union(set_j)
                            )

                        overlaps.append(jaccard)

                if overlaps:
                    metrics["coalition_overlap_mean"] = float(np.mean(overlaps))
                    metrics["coalition_overlap_std"] = float(np.std(overlaps))
                    metrics["coalition_overlap_min"] = float(np.min(overlaps))
                    metrics["coalition_overlap_max"] = float(np.max(overlaps))

            # Diversity measure (1 - average overlap)
            if "coalition_overlap_mean" in metrics:
                metrics["coalition_diversity"] = 1.0 - metrics["coalition_overlap_mean"]

        except Exception as e:
            metrics["computation_error"] = str(e)

        return metrics

    def start_inference_timer(self):
        """Start timing inference operations."""
        self.start_time = time.time()
        if TORCH_AVAILABLE and torch.cuda.is_available():
            torch.cuda.synchronize()

    def compute_inference_metrics(
        self, num_samples: int, include_memory: bool = True
    ) -> Dict[str, float]:
        """
        Compute inference speed and memory metrics.

        Args:
            num_samples: Number of samples processed
            include_memory: Whether to include memory usage metrics

        Returns:
            Dictionary of inference metrics
        """
        metrics = {}

        try:
            # Time metrics
            if self.start_time is not None:
                if TORCH_AVAILABLE and torch.cuda.is_available():
                    torch.cuda.synchronize()

                end_time = time.time()
                total_time = end_time - self.start_time

                metrics["inference_time_total"] = total_time
                metrics["inference_time_per_sample"] = total_time / max(num_samples, 1)
                metrics["samples_per_second"] = (
                    num_samples / total_time if total_time > 0 else 0
                )

                # Reset timer
                self.start_time = None
            else:
                metrics["timer_error"] = "Timer not started"

            # Memory metrics
            if include_memory:
                # System memory
                memory_info = psutil.virtual_memory()
                metrics["system_memory_used_gb"] = memory_info.used / (1024**3)
                metrics["system_memory_percent"] = memory_info.percent

                # GPU memory (if available)
                if TORCH_AVAILABLE and torch.cuda.is_available():
                    for i in range(torch.cuda.device_count()):
                        allocated = torch.cuda.memory_allocated(i)
                        reserved = torch.cuda.memory_reserved(i)

                        metrics[f"gpu_{i}_memory_allocated_gb"] = allocated / (1024**3)
                        metrics[f"gpu_{i}_memory_reserved_gb"] = reserved / (1024**3)

                        # Memory efficiency
                        if reserved > 0:
                            metrics[f"gpu_{i}_memory_efficiency"] = allocated / reserved

        except Exception as e:
            metrics["computation_error"] = str(e)

        return metrics

    def compute_comprehensive_metrics(
        self,
        y_true: Union[np.ndarray, List],
        y_pred: Union[np.ndarray, List],
        y_prob: Optional[Union[np.ndarray, List]] = None,
        t_hit: Optional[Union[np.ndarray, List, "torch.Tensor"]] = None,
        coalitions: Optional[List[List[int]]] = None,
        num_samples: Optional[int] = None,
        total_features: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Compute all metrics in one call.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Prediction probabilities
            t_hit: Hit-time values
            coalitions: Coalition evidence
            num_samples: Number of samples (for inference metrics)
            total_features: Total number of features

        Returns:
            Dictionary containing all computed metrics
        """
        all_metrics = {}

        # Classification metrics
        cls_metrics = self.compute_classification_metrics(y_true, y_pred, y_prob)
        all_metrics.update({f"cls_{k}": v for k, v in cls_metrics.items()})

        # Hit-time metrics
        if t_hit is not None:
            hit_metrics = self.compute_hit_time_stats(t_hit)
            all_metrics.update(hit_metrics)

        # Coalition metrics
        if coalitions is not None:
            coalition_metrics = self.compute_coalition_stats(coalitions, total_features)
            all_metrics.update(
                {f"coalition_{k}": v for k, v in coalition_metrics.items()}
            )

        # Inference metrics
        if num_samples is not None:
            inf_metrics = self.compute_inference_metrics(num_samples)
            all_metrics.update({f"inference_{k}": v for k, v in inf_metrics.items()})

        return all_metrics


# Global instance for convenience
_global_calculator = MetricsCalculator()


# Convenience functions
def compute_classification_metrics(*args, **kwargs):
    """Compute classification metrics using global calculator."""
    return _global_calculator.compute_classification_metrics(*args, **kwargs)


def compute_hit_time_stats(*args, **kwargs):
    """Compute hit-time statistics using global calculator."""
    return _global_calculator.compute_hit_time_stats(*args, **kwargs)


def compute_coalition_stats(*args, **kwargs):
    """Compute coalition statistics using global calculator."""
    return _global_calculator.compute_coalition_stats(*args, **kwargs)


def start_inference_timer():
    """Start inference timer using global calculator."""
    return _global_calculator.start_inference_timer()


def compute_inference_metrics(*args, **kwargs):
    """Compute inference metrics using global calculator."""
    return _global_calculator.compute_inference_metrics(*args, **kwargs)


if __name__ == "__main__":
    # Basic functionality test
    print("Testing MPCE-Net metrics system...")

    # Test classification metrics
    print("\nTesting classification metrics...")
    y_true = [0, 1, 2, 0, 1, 2, 0, 1, 2]
    y_pred = [0, 1, 1, 0, 2, 2, 1, 1, 2]
    y_prob = np.random.rand(9, 3)  # 3-class probabilities

    calc = MetricsCalculator()
    cls_metrics = calc.compute_classification_metrics(y_true, y_pred, y_prob)

    print("Classification metrics:")
    for name, value in cls_metrics.items():
        if isinstance(value, float):
            print(f"  {name}: {value:.4f}")
        else:
            print(f"  {name}: {value}")

    # Test hit-time metrics
    print("\nTesting hit-time metrics...")
    t_hit = np.random.randint(1, 8, size=(20, 4))  # 20 samples, 4 perspectives

    hit_metrics = calc.compute_hit_time_stats(t_hit)
    print("Hit-time metrics:")
    for name, value in hit_metrics.items():
        if isinstance(value, float):
            print(f"  {name}: {value:.4f}")
        else:
            print(f"  {name}: {value}")

    # Test coalition metrics
    print("\nTesting coalition metrics...")
    coalitions = [[1, 3, 5, 7], [2, 3, 6, 8], [1, 4, 5, 9], [0, 2, 4, 6], [3, 7, 8, 9]]

    coalition_metrics = calc.compute_coalition_stats(coalitions, total_features=10)
    print("Coalition metrics:")
    for name, value in coalition_metrics.items():
        if isinstance(value, float):
            print(f"  {name}: {value:.4f}")
        else:
            print(f"  {name}: {value}")

    # Test inference metrics
    print("\nTesting inference metrics...")
    calc.start_inference_timer()
    time.sleep(0.1)  # Simulate inference
    inf_metrics = calc.compute_inference_metrics(100)

    print("Inference metrics:")
    for name, value in inf_metrics.items():
        if isinstance(value, float):
            print(f"  {name}: {value:.4f}")
        else:
            print(f"  {name}: {value}")

    # Test comprehensive metrics
    print("\nTesting comprehensive metrics...")
    all_metrics = calc.compute_comprehensive_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        t_hit=t_hit,
        coalitions=coalitions,
        num_samples=len(y_true),
        total_features=10,
    )

    print(f"Total metrics computed: {len(all_metrics)}")
    print("Sample comprehensive metrics:")
    for name, value in list(all_metrics.items())[:10]:
        if isinstance(value, float):
            print(f"  {name}: {value:.4f}")
        else:
            print(f"  {name}: {value}")

    print("\nMetrics system test completed!")
