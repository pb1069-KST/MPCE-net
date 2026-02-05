"""
MPCE-Net v1 - src/experiments/ablation.py
Generated on: 20260203_083806

=== IMPLEMENTATION PROMPT ===

Implement ablation studies for loss components and diversity constraints.
Functions:
- run_loss_component_ablation(base_config): Test L_cls, L_hit, L_div individually
- run_diversity_constraint_ablation(base_config): Test with/without diversity loss
- run_architecture_ablation(base_config): Test different K, T values
- compare_ablation_results(results): Statistical comparison of configurations
- main(config): Execute ablation suite
Systematically remove components and measure impact on performance.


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
from scipy import stats

from ..models.mpce_net import MPCENet
from ..data.datamodule import MPCEDataModule
from ..train.trainer import create_trainer_from_config
from ..eval.evaluator import Evaluator
from ..core.seed import set_seed
from ..core.device import setup_device

logger = logging.getLogger(__name__)


def run_loss_component_ablation(
    base_config: Dict[str, Any], output_dir: Path, device: torch.device
) -> Dict[str, Any]:
    """
    Test impact of different loss components.

    Compares:
    - cls_only: L_cls only (λ_hit=0, λ_div=0)
    - cls_hit: L_cls + L_hit (λ_div=0)
    - cls_div: L_cls + L_div (λ_hit=0)
    - full: L_cls + L_hit + L_div (all components)
    """
    logger.info("Running loss component ablation study")

    # Define ablation configurations
    ablation_configs = {
        "cls_only": {
            "name": "Classification Only",
            "lambda_hit": 0.0,
            "lambda_div": 0.0,
            "description": "Only classification loss, no hit-time or diversity constraints",
        },
        "cls_hit": {
            "name": "Classification + Hit-time",
            "lambda_hit": base_config.get("training", {}).get("lambda_hit", 0.1),
            "lambda_div": 0.0,
            "description": "Classification and hit-time loss, no diversity constraint",
        },
        "cls_div": {
            "name": "Classification + Diversity",
            "lambda_hit": 0.0,
            "lambda_div": base_config.get("training", {}).get("lambda_div", 0.01),
            "description": "Classification and diversity loss, no hit-time constraint",
        },
        "full": {
            "name": "Full Model",
            "lambda_hit": base_config.get("training", {}).get("lambda_hit", 0.1),
            "lambda_div": base_config.get("training", {}).get("lambda_div", 0.01),
            "description": "All loss components active",
        },
    }

    results = {
        "ablation_type": "loss_components",
        "configurations": {},
        "results": {},
        "summary": {},
    }

    # Run each ablation
    for config_name, config_changes in ablation_configs.items():
        logger.info(f"Running ablation: {config_changes['name']}")

        # Create modified config
        modified_config = deepcopy(base_config)
        modified_config["training"]["lambda_hit"] = config_changes["lambda_hit"]
        modified_config["training"]["lambda_div"] = config_changes["lambda_div"]
        modified_config["experiment"]["name"] = f"ablation_loss_{config_name}"

        # Create experiment directory
        exp_dir = output_dir / f"loss_ablation_{config_name}"
        exp_dir.mkdir(parents=True, exist_ok=True)
        modified_config["experiment"]["output_dir"] = str(exp_dir)

        # Run experiment
        exp_result = run_single_experiment(
            config=modified_config, experiment_name=config_name, device=device
        )

        results["configurations"][config_name] = config_changes
        results["results"][config_name] = exp_result

    # Analyze results
    results["summary"] = analyze_loss_ablation_results(results["results"])

    logger.info("Loss component ablation completed")
    return results


def run_single_experiment(
    config: Dict[str, Any], experiment_name: str, device: torch.device
) -> Dict[str, Any]:
    """Run a single ablation experiment."""
    start_time = time.time()

    try:
        # Setup data
        data_module = MPCEDataModule(config)
        data_module.setup(stage="fit")

        train_loader = data_module.train_dataloader()
        test_loader = data_module.test_dataloader()
        dataset_info = data_module.get_dataset_info()

        # Initialize model
        model = MPCENet(
            input_dim=dataset_info["num_features"],
            num_classes=dataset_info["num_classes"],
            config=config,
        ).to(device)

        # Training
        trainer = create_trainer_from_config(
            model=model, train_dataloader=train_loader, config=config
        )

        training_results = trainer.train()

        # Evaluation
        evaluator = Evaluator(model, config)
        evaluation_results = evaluator.evaluate(test_loader)

        # Extract key metrics
        result = {
            "experiment_name": experiment_name,
            "success": True,
            "runtime": time.time() - start_time,
            "final_metrics": {
                "accuracy": evaluation_results["classification_metrics"]["accuracy"],
                "f1_score": evaluation_results["classification_metrics"].get(
                    "f1_macro", 0.0
                ),
                "mean_hit_time": evaluation_results["mpce_metrics"]["mean_hit_time"],
                "hit_rate": evaluation_results["mpce_metrics"]["hit_rate"],
                "coalition_size": evaluation_results["mpce_metrics"][
                    "mean_coalition_size"
                ],
                "coalition_overlap": evaluation_results["mpce_metrics"][
                    "mean_coalition_overlap"
                ],
                "final_train_loss": training_results["final_metrics"].get(
                    "loss_total", 0.0
                ),
                "epochs_trained": training_results["final_epoch"] + 1,
            },
            "training_history": training_results["training_history"][-5:],
            "full_evaluation": evaluation_results,
        }

        logger.info(
            f"Experiment {experiment_name} completed: Acc={result['final_metrics']['accuracy']:.3f}"
        )
        return result

    except Exception as e:
        logger.error(f"Experiment {experiment_name} failed: {str(e)}")
        return {
            "experiment_name": experiment_name,
            "success": False,
            "error": str(e),
            "runtime": time.time() - start_time,
            "final_metrics": {},
        }


def analyze_loss_ablation_results(results: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze loss component ablation results."""
    successful_results = {k: v for k, v in results.items() if v["success"]}

    if len(successful_results) < 2:
        return {"error": "Insufficient successful results"}

    analysis = {"best_config": {}, "performance_comparison": {}, "component_impact": {}}

    # Find best configuration for each metric
    key_metrics = ["accuracy", "f1_score", "mean_hit_time", "hit_rate"]
    for metric in key_metrics:
        best_value = None
        best_config = None

        for name, result in successful_results.items():
            if metric in result["final_metrics"]:
                value = result["final_metrics"][metric]

                if best_value is None:
                    best_value = value
                    best_config = name
                else:
                    # For hit_time, lower is better; for others, higher is better
                    if metric == "mean_hit_time":
                        if value < best_value:
                            best_value = value
                            best_config = name
                    else:
                        if value > best_value:
                            best_value = value
                            best_config = name

        analysis["best_config"][metric] = {"config": best_config, "value": best_value}

    # Component impact analysis
    if "full" in successful_results and "cls_only" in successful_results:
        full_acc = successful_results["full"]["final_metrics"]["accuracy"]
        cls_only_acc = successful_results["cls_only"]["final_metrics"]["accuracy"]

        analysis["component_impact"]["hit_div_benefit"] = full_acc - cls_only_acc

        if "cls_hit" in successful_results:
            cls_hit_acc = successful_results["cls_hit"]["final_metrics"]["accuracy"]
            analysis["component_impact"]["diversity_benefit"] = full_acc - cls_hit_acc

        if "cls_div" in successful_results:
            cls_div_acc = successful_results["cls_div"]["final_metrics"]["accuracy"]
            analysis["component_impact"]["hit_time_benefit"] = full_acc - cls_div_acc

    return analysis


def main(config: Dict[str, Any]) -> Dict[str, Any]:
    """Execute ablation study suite."""
    logger.info("Starting MPCE-Net ablation studies")

    # Setup
    output_dir = Path(config.get("output_dir", "outputs/ablation"))
    output_dir.mkdir(parents=True, exist_ok=True)

    # Set seed
    seed = config.get("seed", 42)
    set_seed(seed)

    # Setup device
    device = setup_device(config.get("device", "auto"))
    logger.info(f"Using device: {device}")

    # Get base configuration
    base_config = deepcopy(config)

    # Reduce epochs for ablation studies (faster iteration)
    if "training" not in base_config:
        base_config["training"] = {}
    base_config["training"]["max_epochs"] = config.get("ablation_epochs", 20)

    all_results = {}

    # Run ablation studies
    studies_to_run = config.get("studies", ["loss_components"])

    if "loss_components" in studies_to_run:
        logger.info("Running loss component ablation")
        all_results["loss_components"] = run_loss_component_ablation(
            base_config, output_dir / "loss_components", device
        )

    # Generate final report
    report = generate_ablation_report(all_results)

    # Save results
    final_results = {
        "ablation_studies": all_results,
        "report": report,
        "config": config,
    }

    results_path = output_dir / "ablation_results.json"
    with open(results_path, "w") as f:
        json.dump(final_results, f, indent=2, default=str)

    report_path = output_dir / "ablation_report.txt"
    with open(report_path, "w") as f:
        f.write(report)

    logger.info(f"Ablation studies completed! Results saved in: {output_dir}")

    return final_results


def generate_ablation_report(all_results: Dict[str, Any]) -> str:
    """Generate comprehensive ablation report."""
    report = []
    report.append("=" * 80)
    report.append("MPCE-Net v1 - Ablation Study Report")
    report.append("=" * 80)

    # Executive summary
    total_studies = len(all_results)
    total_configs = sum(len(study.get("results", {})) for study in all_results.values())

    report.append(f"\n📊 Executive Summary:")
    report.append(f"  Total Studies: {total_studies}")
    report.append(f"  Total Configurations Tested: {total_configs}")

    # Study-specific results
    for study_name, study_results in all_results.items():
        if "results" not in study_results:
            continue

        report.append(f"\n🔬 {study_name.replace('_', ' ').title()} Study:")

        successful_results = {
            k: v for k, v in study_results["results"].items() if v["success"]
        }

        report.append(f"  Configurations: {len(study_results['results'])}")
        report.append(f"  Successful: {len(successful_results)}")

        # Top results for this study
        if successful_results:
            best_acc = max(
                successful_results.values(),
                key=lambda x: x["final_metrics"]["accuracy"],
            )
            report.append(
                f"  Best Config: {best_acc['experiment_name']} "
                + f"(Acc: {best_acc['final_metrics']['accuracy']:.3f})"
            )

    report.append("=" * 80)

    return "\n".join(report)
