"""
MPCE-Net v1 - src/experiments/analysis.py
Generated on: 20260203_083806

=== IMPLEMENTATION PROMPT ===

Implement coalition and hit-time analysis tools.
Functions:
- analyze_coalition_patterns(coalitions, labels): Find common patterns
- analyze_hit_time_distribution(hit_times, labels): Timing analysis
- analyze_diversity_effects(results_with_div, results_without_div): Diversity impact
- generate_analysis_report(analysis_results): Comprehensive analysis report
- main(config): Execute analysis suite
Analyze explanation patterns and model behavior.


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
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
import logging
import json
from pathlib import Path
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

logger = logging.getLogger(__name__)


def analyze_coalition_patterns(
    coalitions: List[List[List[int]]],
    labels: torch.Tensor,
    feature_names: Optional[List[str]] = None,
    num_features: int = None,
) -> Dict[str, Any]:
    """
    Analyze coalition patterns across samples and perspectives.

    Args:
        coalitions: Coalition evidence [N][K][feature_indices]
        labels: Ground truth labels [N]
        feature_names: Optional feature names
        num_features: Total number of features

    Returns:
        Coalition pattern analysis results
    """
    logger.info("Analyzing coalition patterns")

    N = len(coalitions)
    K = len(coalitions[0]) if N > 0 else 0
    F = num_features or (
        max(
            max(
                max(sample_coalitions)
                for sample_coalitions in coalitions
                if sample_coalitions
            )
            for coalitions_sample in coalitions
            if coalitions_sample
        )
        + 1
        if coalitions
        else 0
    )

    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(F)]

    analysis = {
        "basic_statistics": {},
        "feature_importance": {},
        "class_specific_patterns": {},
        "perspective_analysis": {},
    }

    # Basic statistics
    all_coalition_sizes = []
    all_features_used = set()

    for sample_coalitions in coalitions:
        for coalition in sample_coalitions:
            if coalition:
                all_coalition_sizes.append(len(coalition))
                all_features_used.update(coalition)

    analysis["basic_statistics"] = {
        "total_samples": N,
        "total_perspectives": K,
        "mean_coalition_size": (
            np.mean(all_coalition_sizes) if all_coalition_sizes else 0
        ),
        "std_coalition_size": np.std(all_coalition_sizes) if all_coalition_sizes else 0,
        "total_unique_features_used": len(all_features_used),
        "feature_usage_rate": len(all_features_used) / F if F > 0 else 0,
    }

    # Feature importance analysis
    feature_usage_counts = defaultdict(int)
    feature_class_usage = defaultdict(lambda: defaultdict(int))

    for i, sample_coalitions in enumerate(coalitions):
        label = labels[i].item() if torch.is_tensor(labels[i]) else labels[i]
        for coalition in sample_coalitions:
            for feature_idx in coalition:
                feature_usage_counts[feature_idx] += 1
                feature_class_usage[feature_idx][label] += 1

    # Sort features by usage frequency
    sorted_features = sorted(
        feature_usage_counts.items(), key=lambda x: x[1], reverse=True
    )

    top_features = []
    for feature_idx, count in sorted_features[:20]:  # Top 20 features
        feature_info = {
            "feature_idx": feature_idx,
            "feature_name": (
                feature_names[feature_idx]
                if feature_idx < len(feature_names)
                else f"feature_{feature_idx}"
            ),
            "usage_count": count,
            "usage_frequency": count / (N * K) if N * K > 0 else 0,
            "class_distribution": dict(feature_class_usage[feature_idx]),
        }
        top_features.append(feature_info)

    analysis["feature_importance"] = {
        "top_features": top_features,
        "usage_distribution": dict(feature_usage_counts),
    }

    # Class-specific patterns
    class_coalitions = defaultdict(list)
    for i, sample_coalitions in enumerate(coalitions):
        label = labels[i].item() if torch.is_tensor(labels[i]) else labels[i]
        combined_coalition = set()
        for coalition in sample_coalitions:
            combined_coalition.update(coalition)
        class_coalitions[label].append(list(combined_coalition))

    class_patterns = {}
    for class_label, class_coal_list in class_coalitions.items():
        if class_coal_list:
            feature_counts = defaultdict(int)
            for coalition in class_coal_list:
                for feature in coalition:
                    feature_counts[feature] += 1

            total_samples = len(class_coal_list)
            common_features = [
                (f, count / total_samples)
                for f, count in feature_counts.items()
                if count / total_samples > 0.5
            ]

            class_patterns[class_label] = {
                "sample_count": total_samples,
                "common_features": sorted(
                    common_features, key=lambda x: x[1], reverse=True
                )[:10],
                "mean_coalition_size": np.mean(
                    [len(coalition) for coalition in class_coal_list]
                ),
                "unique_features": len(set().union(*class_coal_list)),
            }

    analysis["class_specific_patterns"] = class_patterns

    logger.info("Coalition pattern analysis completed")
    return analysis


def analyze_hit_time_distribution(
    hit_times: torch.Tensor, labels: torch.Tensor, max_steps: int = None
) -> Dict[str, Any]:
    """
    Analyze hit-time distribution patterns.

    Args:
        hit_times: Hit times [N, K]
        labels: Ground truth labels [N]
        max_steps: Maximum number of steps (T)

    Returns:
        Hit-time analysis results
    """
    logger.info("Analyzing hit-time distribution")

    N, K = hit_times.shape
    T = max_steps or int(hit_times.max().item()) + 1

    analysis = {
        "basic_statistics": {},
        "distribution_analysis": {},
        "class_specific_patterns": {},
        "perspective_analysis": {},
    }

    # Basic statistics
    hit_times_flat = hit_times.flatten()

    analysis["basic_statistics"] = {
        "total_samples": N,
        "total_perspectives": K,
        "mean_hit_time": float(hit_times_flat.mean()),
        "std_hit_time": float(hit_times_flat.std()),
        "median_hit_time": float(hit_times_flat.median()),
        "min_hit_time": float(hit_times_flat.min()),
        "max_hit_time": float(hit_times_flat.max()),
        "hit_rate": float((hit_times < T - 1).float().mean()),
        "early_hit_rate": float((hit_times < T // 2).float().mean()),
    }

    # Distribution analysis
    hit_counts = [(hit_times == t).sum().item() for t in range(T)]
    hit_probabilities = [count / (N * K) for count in hit_counts]

    mode_step = np.argmax(hit_counts)
    entropy = -sum(p * np.log(p + 1e-8) for p in hit_probabilities if p > 0)

    analysis["distribution_analysis"] = {
        "hit_counts_per_step": hit_counts,
        "hit_probabilities": hit_probabilities,
        "mode_step": mode_step,
        "entropy": entropy,
        "skewness": float(stats.skew(hit_times_flat.numpy())),
        "kurtosis": float(stats.kurtosis(hit_times_flat.numpy())),
    }

    # Class-specific analysis
    unique_labels = torch.unique(labels)
    class_patterns = {}

    for label in unique_labels:
        mask = labels == label
        class_hit_times = hit_times[mask]

        if len(class_hit_times) > 0:
            class_hit_flat = class_hit_times.flatten()
            class_patterns[label.item()] = {
                "sample_count": len(class_hit_times),
                "mean_hit_time": float(class_hit_flat.mean()),
                "std_hit_time": float(class_hit_flat.std()),
                "median_hit_time": float(class_hit_flat.median()),
                "hit_rate": float((class_hit_times < T - 1).float().mean()),
                "early_hit_rate": float((class_hit_times < T // 2).float().mean()),
                "distribution": [(class_hit_times == t).sum().item() for t in range(T)],
            }

    analysis["class_specific_patterns"] = class_patterns

    logger.info("Hit-time distribution analysis completed")
    return analysis


def analyze_diversity_effects(
    results_with_div: Dict[str, Any], results_without_div: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Analyze the impact of diversity constraints.

    Args:
        results_with_div: Experiment results with diversity loss
        results_without_div: Experiment results without diversity loss

    Returns:
        Diversity effect analysis
    """
    logger.info("Analyzing diversity constraint effects")

    analysis = {
        "performance_comparison": {},
        "coalition_diversity_comparison": {},
        "summary": {},
    }

    # Performance comparison
    with_div_metrics = results_with_div.get("final_metrics", {})
    without_div_metrics = results_without_div.get("final_metrics", {})

    performance_metrics = ["accuracy", "f1_score", "mean_hit_time", "hit_rate"]

    for metric in performance_metrics:
        if metric in with_div_metrics and metric in without_div_metrics:
            with_val = with_div_metrics[metric]
            without_val = without_div_metrics[metric]

            if metric == "mean_hit_time":
                improvement = without_val - with_val
                relative_improvement = (
                    improvement / without_val if without_val != 0 else 0
                )
            else:
                improvement = with_val - without_val
                relative_improvement = (
                    improvement / without_val if without_val != 0 else 0
                )

            analysis["performance_comparison"][metric] = {
                "with_diversity": with_val,
                "without_diversity": without_val,
                "absolute_improvement": improvement,
                "relative_improvement": relative_improvement,
                "diversity_helps": improvement > 0,
            }

    # Overall assessment
    performance_improvements = [
        comp["diversity_helps"] for comp in analysis["performance_comparison"].values()
    ]

    analysis["summary"] = {
        "metrics_improved": sum(performance_improvements),
        "total_metrics": len(performance_improvements),
        "improvement_rate": (
            sum(performance_improvements) / len(performance_improvements)
            if performance_improvements
            else 0
        ),
        "diversity_beneficial": sum(performance_improvements)
        >= len(performance_improvements) / 2,
        "key_findings": [],
    }

    # Generate key findings
    findings = []

    if "accuracy" in analysis["performance_comparison"]:
        acc_improvement = analysis["performance_comparison"]["accuracy"][
            "relative_improvement"
        ]
        if acc_improvement > 0.02:
            findings.append(
                f"Diversity constraint improves accuracy by {acc_improvement:.1%}"
            )
        elif acc_improvement < -0.02:
            findings.append(
                f"Diversity constraint hurts accuracy by {abs(acc_improvement):.1%}"
            )

    analysis["summary"]["key_findings"] = findings

    logger.info("Diversity effect analysis completed")
    return analysis


def generate_analysis_report(analysis_results: Dict[str, Any]) -> str:
    """Generate comprehensive analysis report."""
    logger.info("Generating analysis report")

    report = []
    report.append("=" * 80)
    report.append("MPCE-Net v1 - Coalition & Hit-time Analysis Report")
    report.append("=" * 80)

    # Coalition Pattern Analysis
    if "coalition_patterns" in analysis_results:
        coalition_analysis = analysis_results["coalition_patterns"]

        report.append(f"\n🔍 Coalition Pattern Analysis:")

        basic_stats = coalition_analysis.get("basic_statistics", {})
        report.append(f"  Total Samples: {basic_stats.get('total_samples', 'N/A')}")
        report.append(
            f"  Mean Coalition Size: {basic_stats.get('mean_coalition_size', 0):.1f}"
        )
        report.append(
            f"  Feature Usage Rate: {basic_stats.get('feature_usage_rate', 0):.1%}"
        )

        # Top features
        if "feature_importance" in coalition_analysis:
            top_features = coalition_analysis["feature_importance"].get(
                "top_features", []
            )[:5]
            report.append(f"\n  Top 5 Most Important Features:")
            for i, feature in enumerate(top_features):
                report.append(
                    f"    {i+1}. {feature['feature_name']}: "
                    f"{feature['usage_frequency']:.3f} frequency"
                )

    # Hit-time Distribution Analysis
    if "hit_time_distribution" in analysis_results:
        hit_analysis = analysis_results["hit_time_distribution"]

        report.append(f"\n⏱️  Hit-time Distribution Analysis:")

        basic_stats = hit_analysis.get("basic_statistics", {})
        report.append(f"  Mean Hit-time: {basic_stats.get('mean_hit_time', 0):.2f}")
        report.append(f"  Hit Rate: {basic_stats.get('hit_rate', 0):.1%}")
        report.append(f"  Early Hit Rate: {basic_stats.get('early_hit_rate', 0):.1%}")

    # Diversity Effects Analysis
    if "diversity_effects" in analysis_results:
        div_analysis = analysis_results["diversity_effects"]

        report.append(f"\n🎯 Diversity Constraint Effects:")

        summary = div_analysis.get("summary", {})
        report.append(
            f"  Metrics Improved: {summary.get('metrics_improved', 0)}/{summary.get('total_metrics', 0)}"
        )
        report.append(
            f"  Overall Beneficial: {'Yes' if summary.get('diversity_beneficial', False) else 'No'}"
        )

        # Key findings
        findings = summary.get("key_findings", [])
        if findings:
            report.append(f"\n  Key Findings:")
            for finding in findings:
                report.append(f"    • {finding}")

    report.append("=" * 80)

    return "\n".join(report)


def main(config: Dict[str, Any]) -> Dict[str, Any]:
    """Execute comprehensive analysis suite."""
    logger.info("Starting MPCE-Net comprehensive analysis")

    # Setup
    output_dir = Path(config.get("output_dir", "outputs/analysis"))
    output_dir.mkdir(parents=True, exist_ok=True)

    # For demonstration, create dummy data
    logger.warning("Using dummy data for analysis demonstration")

    N, K, F = 200, 4, 76

    # Dummy coalitions
    coalitions = []
    labels = torch.randint(0, 3, (N,))

    for i in range(N):
        sample_coalitions = []
        for k in range(K):
            coalition_size = np.random.randint(3, 12)
            coalition = np.random.choice(F, coalition_size, replace=False).tolist()
            sample_coalitions.append(coalition)
        coalitions.append(sample_coalitions)

    # Dummy hit times
    hit_times = torch.randint(0, 8, (N, K))

    # Run analyses
    analysis_results = {}

    # Coalition pattern analysis
    logger.info("Analyzing coalition patterns")
    analysis_results["coalition_patterns"] = analyze_coalition_patterns(
        coalitions=coalitions, labels=labels, num_features=F
    )

    # Hit-time distribution analysis
    logger.info("Analyzing hit-time distribution")
    analysis_results["hit_time_distribution"] = analyze_hit_time_distribution(
        hit_times=hit_times, labels=labels, max_steps=8
    )

    # Dummy diversity effects analysis
    logger.info("Analyzing diversity effects")
    dummy_with_div = {
        "final_metrics": {"accuracy": 0.85, "mean_hit_time": 4.2},
        "explanation_metrics": {"mean_coalition_overlap": 0.3},
    }
    dummy_without_div = {
        "final_metrics": {"accuracy": 0.82, "mean_hit_time": 4.8},
        "explanation_metrics": {"mean_coalition_overlap": 0.6},
    }

    analysis_results["diversity_effects"] = analyze_diversity_effects(
        results_with_div=dummy_with_div, results_without_div=dummy_without_div
    )

    # Generate comprehensive report
    logger.info("Generating analysis report")
    report = generate_analysis_report(analysis_results)

    # Create visualizations
    try:
        plt.style.use("default")

        # Simple coalition size histogram
        all_sizes = []
        for sample_coalitions in coalitions:
            for coalition in sample_coalitions:
                all_sizes.append(len(coalition))

        if all_sizes:
            plt.figure(figsize=(8, 6))
            plt.hist(all_sizes, bins=20, alpha=0.7, color="skyblue", edgecolor="black")
            plt.title("Coalition Size Distribution")
            plt.xlabel("Coalition Size")
            plt.ylabel("Frequency")
            plt.grid(True, alpha=0.3)

            plot_path = output_dir / "coalition_size_distribution.png"
            plt.savefig(plot_path, dpi=300, bbox_inches="tight")
            plt.close()
            logger.info(f"Visualization saved: {plot_path}")

    except Exception as e:
        logger.warning(f"Failed to create visualizations: {e}")

    # Save results
    final_results = {
        "analysis_results": analysis_results,
        "report": report,
        "config": config,
    }

    results_path = output_dir / "analysis_results.json"
    with open(results_path, "w") as f:
        json.dump(final_results, f, indent=2, default=str)

    report_path = output_dir / "analysis_report.txt"
    with open(report_path, "w") as f:
        f.write(report)

    logger.info(f"Analysis completed! Results saved in: {output_dir}")

    return final_results
