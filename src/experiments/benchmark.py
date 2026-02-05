"""
MPCE-Net v1 - src/experiments/benchmark.py
Generated on: 20260203_083806

=== IMPLEMENTATION PROMPT ===

Implement 4-dataset benchmarking system.
Functions:
- run_single_dataset_benchmark(dataset_config, model_config): Train and evaluate on one dataset
- run_cross_dataset_analysis(results): Compare performance across datasets
- generate_benchmark_report(results): Create summary report
- main(config): Execute benchmark suite
Load different datasets, run experiments, collect results, generate comparisons.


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
from torch.utils.data import DataLoader
from typing import Dict, Any, List, Optional, Tuple
import logging
import time
import json
import numpy as np
import pandas as pd
from pathlib import Path
from copy import deepcopy
import matplotlib.pyplot as plt
import seaborn as sns

from ..models.mpce_net import MPCENet
from ..data.datamodule import MPCEDataModule
from ..train.trainer import Trainer, create_trainer_from_config
from ..eval.evaluator import Evaluator
from ..config.loader import load_config
from ..core.seed import set_seed
from ..core.device import setup_device

logger = logging.getLogger(__name__)


def run_single_dataset_benchmark(
    dataset_config: Dict[str, Any],
    model_config: Dict[str, Any],
    training_config: Dict[str, Any],
    dataset_name: str,
    output_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Train and evaluate MPCE-Net on a single dataset.

    Args:
        dataset_config: Dataset configuration
        model_config: Model configuration
        training_config: Training configuration
        dataset_name: Name of the dataset
        output_dir: Output directory for results
        device: Device to run on

    Returns:
        Benchmark results dictionary
    """
    logger.info(f"Starting benchmark for dataset: {dataset_name}")

    # Set up experiment directory
    experiment_dir = output_dir / f"benchmark_{dataset_name}"
    experiment_dir.mkdir(parents=True, exist_ok=True)

    # Build complete config
    complete_config = {
        "data": dataset_config,
        "model": model_config,
        "training": training_config,
        "evaluation": {
            "ensemble_mode": "hard",
            "metrics": ["accuracy", "f1_score"],
            "track_memory": True,
            "track_inference_time": True,
            "verification": {"enabled": True, "sample_n": 50},
        },
        "experiment": {
            "name": f"benchmark_{dataset_name}",
            "output_dir": str(experiment_dir),
        },
        "logging": {"level": "INFO", "log_every": 10, "save_every": 50},
    }

    start_time = time.time()

    try:
        # 1. Setup data
        logger.info(f"Loading dataset: {dataset_name}")
        data_module = MPCEDataModule(complete_config)
        data_module.setup(stage="fit")

        train_loader = data_module.train_dataloader()
        test_loader = data_module.test_dataloader()

        dataset_info = data_module.get_dataset_info()

        # 2. Initialize model
        logger.info("Initializing MPCE-Net model")
        model = MPCENet(
            input_dim=dataset_info["num_features"],
            num_classes=dataset_info["num_classes"],
            config=complete_config,
        ).to(device)

        # 3. Training phase
        logger.info("Starting training phase")
        trainer = create_trainer_from_config(
            model=model, train_dataloader=train_loader, config=complete_config
        )

        training_results = trainer.train()

        # 4. Evaluation phase
        logger.info("Starting evaluation phase")
        evaluator = Evaluator(model, complete_config)
        evaluation_results = evaluator.evaluate(test_loader)

        # 5. Collect benchmark metrics
        benchmark_results = {
            "dataset_name": dataset_name,
            "dataset_info": dataset_info,
            "training_time": time.time() - start_time,
            "training_results": training_results,
            "evaluation_results": evaluation_results,
            "model_config": model_config,
            "final_metrics": {
                # Classification performance
                "accuracy": evaluation_results["classification_metrics"]["accuracy"],
                "f1_score": evaluation_results["classification_metrics"].get(
                    "f1_macro", 0.0
                ),
                "confidence": evaluation_results["classification_metrics"][
                    "confidence"
                ],
                # MPCE-specific metrics
                "mean_hit_time": evaluation_results["mpce_metrics"]["mean_hit_time"],
                "hit_rate": evaluation_results["mpce_metrics"]["hit_rate"],
                "mean_coalition_size": evaluation_results["mpce_metrics"][
                    "mean_coalition_size"
                ],
                "coalition_overlap": evaluation_results["mpce_metrics"][
                    "mean_coalition_overlap"
                ],
                # Performance metrics
                "inference_time": evaluation_results["performance_metrics"].get(
                    "mean_inference_time", 0.0
                ),
                "memory_usage": evaluation_results["performance_metrics"].get(
                    "mean_memory_usage", 0.0
                ),
                # Training metrics
                "final_train_loss": training_results["final_metrics"].get(
                    "loss_total", 0.0
                ),
                "final_train_accuracy": training_results["final_metrics"].get(
                    "accuracy", 0.0
                ),
                "epochs_trained": training_results["final_epoch"] + 1,
            },
            "success": True,
            "error": None,
        }

        # Save individual dataset results
        results_path = experiment_dir / "benchmark_results.json"
        with open(results_path, "w") as f:
            json.dump(benchmark_results, f, indent=2, default=str)

        logger.info(
            f"Benchmark completed for {dataset_name}: Accuracy={benchmark_results['final_metrics']['accuracy']:.3f}"
        )

        return benchmark_results

    except Exception as e:
        logger.error(f"Benchmark failed for {dataset_name}: {str(e)}")
        return {
            "dataset_name": dataset_name,
            "dataset_info": {},
            "training_time": time.time() - start_time,
            "final_metrics": {},
            "success": False,
            "error": str(e),
        }


def run_cross_dataset_analysis(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compare performance across different datasets.

    Args:
        results: List of benchmark results for each dataset

    Returns:
        Cross-dataset analysis results
    """
    logger.info("Running cross-dataset analysis")

    # Filter successful results
    successful_results = [r for r in results if r["success"]]

    if len(successful_results) < 2:
        logger.warning("Not enough successful results for cross-dataset analysis")
        return {"error": "Insufficient successful results"}

    # Extract metrics for comparison
    metrics_data = []
    for result in successful_results:
        metrics = result["final_metrics"]
        metrics["dataset_name"] = result["dataset_name"]
        metrics["num_features"] = result["dataset_info"].get("num_features", 0)
        metrics["num_classes"] = result["dataset_info"].get("num_classes", 0)
        metrics["num_samples"] = result["dataset_info"].get("num_samples", 0)
        metrics_data.append(metrics)

    df = pd.DataFrame(metrics_data)

    # Compute cross-dataset statistics
    analysis = {
        "summary_statistics": {},
        "dataset_rankings": {},
        "performance_gaps": {},
        "overall_ranking": [],
    }

    # Summary statistics
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    numeric_columns = [
        col
        for col in numeric_columns
        if col not in ["num_features", "num_classes", "num_samples"]
    ]

    for metric in numeric_columns:
        analysis["summary_statistics"][metric] = {
            "mean": df[metric].mean(),
            "std": df[metric].std(),
            "min": df[metric].min(),
            "max": df[metric].max(),
            "range": df[metric].max() - df[metric].min(),
        }

    # Dataset rankings
    key_metrics = ["accuracy", "f1_score", "mean_hit_time", "hit_rate"]
    for metric in key_metrics:
        if metric in df.columns:
            # For hit_time, lower is better; for others, higher is better
            ascending = metric == "mean_hit_time"
            ranking = (
                df.nlargest(len(df), metric)
                if not ascending
                else df.nsmallest(len(df), metric)
            )
            analysis["dataset_rankings"][metric] = ranking[
                ["dataset_name", metric]
            ].to_dict("records")

    # Overall performance ranking (composite score)
    composite_scores = []
    for i, dataset_name in enumerate(df["dataset_name"]):
        score = 0
        count = 0
        for metric in key_metrics:
            if metric in df.columns:
                if metric == "mean_hit_time":
                    normalized = 1.0 - (df[metric].iloc[i] - df[metric].min()) / (
                        df[metric].max() - df[metric].min() + 1e-8
                    )
                else:
                    normalized = (df[metric].iloc[i] - df[metric].min()) / (
                        df[metric].max() - df[metric].min() + 1e-8
                    )
                score += normalized
                count += 1

        composite_scores.append(
            {
                "dataset_name": dataset_name,
                "composite_score": score / count if count > 0 else 0,
                "rank": 0,  # Will be filled after sorting
            }
        )

    # Sort by composite score and assign ranks
    composite_scores.sort(key=lambda x: x["composite_score"], reverse=True)
    for i, entry in enumerate(composite_scores):
        entry["rank"] = i + 1

    analysis["overall_ranking"] = composite_scores

    return analysis


def generate_benchmark_report(
    results: List[Dict[str, Any]], analysis: Dict[str, Any], output_dir: Path
) -> str:
    """
    Generate comprehensive benchmark report.
    """
    logger.info("Generating benchmark report")

    report = []
    report.append("=" * 80)
    report.append("MPCE-Net v1 - 4-Dataset Benchmark Report")
    report.append("=" * 80)

    # Executive Summary
    successful_results = [r for r in results if r["success"]]
    failed_results = [r for r in results if not r["success"]]

    report.append(f"\n📊 Executive Summary:")
    report.append(f"  Total Datasets: {len(results)}")
    report.append(f"  Successful Runs: {len(successful_results)}")
    report.append(f"  Failed Runs: {len(failed_results)}")

    if len(successful_results) == 0:
        report.append("\n⚠️  No successful results to analyze")
        return "\n".join(report)

    # Individual Dataset Results
    report.append(f"\n📈 Individual Dataset Results:")
    for result in successful_results:
        metrics = result["final_metrics"]
        dataset_info = result["dataset_info"]

        report.append(f"\n  Dataset: {result['dataset_name']}")
        report.append(
            f"    Features: {dataset_info.get('num_features', 'N/A')}, Classes: {dataset_info.get('num_classes', 'N/A')}"
        )
        report.append(f"    Accuracy: {metrics.get('accuracy', 0):.3f}")
        report.append(f"    F1-Score: {metrics.get('f1_score', 0):.3f}")
        report.append(f"    Hit-time: {metrics.get('mean_hit_time', 0):.2f}")
        report.append(
            f"    Coalition Size: {metrics.get('mean_coalition_size', 0):.1f}"
        )

    # Cross-Dataset Analysis
    if "error" not in analysis:
        report.append(f"\n🔍 Cross-Dataset Analysis:")

        # Overall Rankings
        if "overall_ranking" in analysis:
            report.append(f"\n  Overall Performance Ranking:")
            for entry in analysis["overall_ranking"]:
                report.append(
                    f"    {entry['rank']}. {entry['dataset_name']} (Score: {entry['composite_score']:.3f})"
                )

    report.append("=" * 80)

    report_text = "\n".join(report)

    # Save report
    report_path = output_dir / "benchmark_report.txt"
    with open(report_path, "w") as f:
        f.write(report_text)

    logger.info(f"Benchmark report saved: {report_path}")
    return report_text


def main(config: Dict[str, Any]) -> Dict[str, Any]:
    """Execute complete benchmark suite."""
    logger.info("Starting MPCE-Net 4-dataset benchmark suite")

    # Setup
    output_dir = Path(config.get("output_dir", "outputs/benchmark"))
    output_dir.mkdir(parents=True, exist_ok=True)

    # Set seed for reproducibility
    seed = config.get("seed", 42)
    set_seed(seed)

    # Setup device
    device = setup_device(config.get("device", "auto"))
    logger.info(f"Using device: {device}")

    # Get experiment configurations
    datasets_config = config.get("datasets", {})
    model_config = config.get("model", {})
    training_config = config.get("training", {})

    # Default datasets if none specified
    if not datasets_config:
        datasets_config = {
            "dataset_1": {"input_dim": 76, "num_classes": 2, "format": "dummy"},
            "dataset_2": {"input_dim": 64, "num_classes": 3, "format": "dummy"},
            "dataset_3": {"input_dim": 128, "num_classes": 2, "format": "dummy"},
            "dataset_4": {"input_dim": 32, "num_classes": 4, "format": "dummy"},
        }
        logger.info("Using dummy datasets for benchmark")

    # Run benchmarks
    all_results = []

    for dataset_name, dataset_config in datasets_config.items():
        try:
            result = run_single_dataset_benchmark(
                dataset_config=dataset_config,
                model_config=model_config,
                training_config=training_config,
                dataset_name=dataset_name,
                output_dir=output_dir,
                device=device,
            )
            all_results.append(result)

        except Exception as e:
            logger.error(f"Failed to run benchmark for {dataset_name}: {e}")
            all_results.append(
                {"dataset_name": dataset_name, "success": False, "error": str(e)}
            )

    # Cross-dataset analysis
    logger.info("Running cross-dataset analysis")
    analysis = run_cross_dataset_analysis(all_results)

    # Generate report
    logger.info("Generating benchmark report")
    report = generate_benchmark_report(all_results, analysis, output_dir)

    # Final results
    benchmark_summary = {
        "total_datasets": len(datasets_config),
        "successful_runs": len([r for r in all_results if r["success"]]),
        "failed_runs": len([r for r in all_results if not r["success"]]),
        "individual_results": all_results,
        "cross_dataset_analysis": analysis,
        "report": report,
        "output_dir": str(output_dir),
    }

    logger.info(f"Benchmark suite completed! Results saved in: {output_dir}")
    logger.info(
        f"Success rate: {benchmark_summary['successful_runs']}/{benchmark_summary['total_datasets']}"
    )

    return benchmark_summary
