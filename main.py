#!/usr/bin/env python3
"""
MPCE-Net v1 - Main Entry Point (MLflow Integrated)

Single experiment execution with comprehensive pipeline:
- Configuration loading and validation
- Data preparation and model initialization
- Training and/or evaluation execution
- Results collection and reporting
- MLflow experiment tracking

Usage:
    python main.py --config configs/base.yaml --mode train
    python main.py --config configs/base.yaml --mode test --checkpoint best_model.pth
    python main.py --config configs/base.yaml --mode both --output_dir outputs/exp1
"""

import argparse
import logging
import sys
import time
import traceback
import os
from pathlib import Path
from typing import Dict, Any, Optional
import json
import yaml

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# MLflow 추가
import mlflow
import mlflow.pytorch

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# Import MPCE-Net components
from src.config.loader import load_config
from src.core.seed import set_seed
from src.core.device import setup_device
from src.core.logger import setup_logger
from src.core.metrics import compute_classification_metrics
from src.data.datamodule import MPCEDataModule
from src.models.mpce_net import MPCENet
from src.train.trainer import create_trainer_from_config
from src.eval.evaluator import Evaluator


# Setup basic logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="MPCE-Net v1 - Single Experiment Runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Configuration
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default="configs/base.yaml",
        help="Path to configuration file",
    )

    # Execution mode
    parser.add_argument(
        "--mode",
        "-m",
        choices=["train", "test", "both"],
        default="both",
        help="Execution mode",
    )

    # Optional checkpoint for testing
    parser.add_argument(
        "--checkpoint", type=str, help="Path to checkpoint file for testing"
    )

    # Output directory
    parser.add_argument(
        "--output_dir", "-o", type=str, help="Output directory (overrides config)"
    )

    # Device selection
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use (overrides config). Examples: auto, cpu, cuda, cuda:0, cuda:1",
    )

    # Random seed
    parser.add_argument("--seed", type=int, help="Random seed (overrides config)")

    # Configuration overrides
    parser.add_argument(
        "--override",
        action="append",
        help="Config overrides in format 'key=value' (e.g., 'training.learning_rate=0.001')",
    )

    # Logging options
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable verbose logging"
    )
    parser.add_argument(
        "--quiet", "-q", action="store_true", help="Enable quiet logging"
    )

    # Development options
    parser.add_argument(
        "--fast_dev_run",
        action="store_true",
        help="Run with minimal data for quick testing",
    )

    return parser.parse_args()


def apply_config_overrides(
    config: Dict[str, Any], overrides: Optional[list]
) -> Dict[str, Any]:
    """Apply configuration overrides from command line."""
    if not overrides:
        return config

    for override in overrides:
        try:
            key, value = override.split("=", 1)

            # Parse value type with better type inference
            if value.lower() in ("true", "false"):
                value = value.lower() == "true"
            elif value.lower() in ("none", "null"):
                value = None
            else:
                # Try to convert to number
                try:
                    # Check for scientific notation (e.g., 1e-4)
                    if "e" in value.lower() or "." in value:
                        value = float(value)
                    elif value.isdigit() or (
                        value.startswith("-") and value[1:].isdigit()
                    ):
                        value = int(value)
                    # Otherwise keep as string
                except ValueError:
                    pass  # Keep as string

            # Apply nested key
            keys = key.split(".")
            current = config
            for k in keys[:-1]:
                if k not in current:
                    current[k] = {}
                current = current[k]
            current[keys[-1]] = value

            logger.info(f"Applied override: {key} = {value} ({type(value).__name__})")

        except ValueError:
            logger.warning(
                f"Invalid override format: {override} (expected 'key=value')"
            )

    return config


def create_dummy_data(config: Dict[str, Any]) -> tuple:
    """Create dummy data for testing."""
    logger.info("Creating dummy data for testing")

    # Extract data config
    data_config = config.get("data", {})
    input_dim = data_config.get("input_dim", 76)
    num_classes = data_config.get(
        "num_classes", 15
    )  # ✅ 기본값을 15로 수정 (CIC-IDS 2017)
    batch_size = data_config.get("batch_size", 64)

    # Generate dummy data
    train_size = 1000 if not config.get("fast_dev_run", False) else 100
    test_size = 200 if not config.get("fast_dev_run", False) else 50

    # Training data
    X_train = torch.randn(train_size, input_dim)
    y_train = torch.randint(0, num_classes, (train_size,))
    train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Test data
    X_test = torch.randn(test_size, input_dim)
    y_test = torch.randint(0, num_classes, (test_size,))
    test_dataset = torch.utils.data.TensorDataset(X_test, y_test)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    dataset_info = {
        "num_features": input_dim,
        "num_classes": num_classes,
        "num_train_samples": train_size,
        "num_test_samples": test_size,
    }

    logger.info(
        f"Created dummy dataset: {input_dim} features, {num_classes} classes, {train_size} train + {test_size} test samples"
    )

    return train_loader, test_loader, dataset_info


def setup_data(config: Dict[str, Any]) -> tuple:
    """Setup data loaders."""
    logger.info("Setting up data")

    data_config = config.get("data", {})
    data_format = data_config.get("format", "dummy")

    if data_format == "dummy":
        return create_dummy_data(config)
    else:
        # Real data loading
        datamodule = MPCEDataModule(config)
        datamodule.setup()

        train_loader = datamodule.train_dataloader()
        test_loader = datamodule.test_dataloader()
        dataset_info = datamodule.get_dataset_info()

        logger.info(
            f"Loaded dataset: {dataset_info.get('num_features', 'unknown')} features, "
            f"{dataset_info.get('num_classes', 'unknown')} classes"
        )

        return train_loader, test_loader, dataset_info


def setup_model(config: Dict[str, Any], dataset_info: Dict[str, Any]) -> nn.Module:
    """Setup MPCE-Net model."""
    logger.info("Initializing MPCE-Net model")

    model_config = config.get("model", {})

    # Extract dataset information
    input_dim = dataset_info.get("num_features", 76)
    num_classes = dataset_info.get("num_classes", 15)  # ✅ 기본값을 15로 수정

    logger.info(f"Model parameters: input_dim={input_dim}, num_classes={num_classes}")
    logger.info(
        f"Architecture: K={model_config.get('K', 4)}, T={model_config.get('T', 8)}"
    )

    # Create model with correct signature: MPCENet(input_dim, num_classes, config)
    model = MPCENet(input_dim=input_dim, num_classes=num_classes, config=model_config)

    # Calculate parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    logger.info(
        f"Model created: {total_params:,} total parameters, {trainable_params:,} trainable"
    )

    return model


def run_training(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    config: Dict[str, Any],
    output_dir: Path,
) -> Dict[str, Any]:
    """Run model training with MLflow logging."""
    logger.info("Starting training phase")

    # MLflow run이 활성화되어 있는지 확인
    active_run = mlflow.active_run()
    use_mlflow = active_run is not None

    if use_mlflow:
        logger.info(f"MLflow logging enabled for run: {active_run.info.run_id}")

        # 학습 설정 로깅 (파라미터는 이미 sweep runner에서 로깅됨)
        try:
            # 모델 아키텍처 정보 추가 로깅
            model_info = {
                "total_parameters": sum(p.numel() for p in model.parameters()),
                "trainable_parameters": sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                ),
            }
            mlflow.log_params(model_info)
        except Exception as e:
            logger.warning(f"Failed to log model info to MLflow: {e}")

    # Create trainer
    from src.train.trainer import Trainer

    trainer = Trainer(
        model=model,
        train_dataloader=train_loader,
        config=config,
        val_dataloader=test_loader,
        use_mlflow=use_mlflow,
    )

    # Run training
    training_results = trainer.train()

    if use_mlflow:
        # 최종 학습 메트릭 로깅
        try:
            if isinstance(training_results, dict):
                final_metrics = {}
                for key, value in training_results.items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        final_metrics[f"final_{key}"] = float(value)

                if final_metrics:
                    mlflow.log_metrics(final_metrics)

                # 체크포인트 파일이 있으면 MLflow에 저장
                checkpoint_files = list(output_dir.glob("*.pth"))
                if checkpoint_files:
                    latest_checkpoint = max(checkpoint_files, key=os.path.getctime)
                    try:
                        # 체크포인트를 모델로 저장
                        mlflow.pytorch.log_model(
                            model,
                            artifact_path="model",
                            registered_model_name=f"MPCE-Net-K{config.get('model', {}).get('K', 'unknown')}-T{config.get('model', {}).get('T', 'unknown')}",
                        )
                        logger.info("Model saved to MLflow")
                    except Exception as e:
                        logger.warning(f"Failed to save model to MLflow: {e}")

        except Exception as e:
            logger.warning(f"Failed to log training results to MLflow: {e}")

    return training_results


def load_model_checkpoint(model: nn.Module, checkpoint_path: str) -> nn.Module:
    """Load model from checkpoint."""
    logger.info(f"Loading checkpoint: {checkpoint_path}")

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        elif "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        else:
            # Assume checkpoint is the state dict directly
            model.load_state_dict(checkpoint)

        logger.info("Checkpoint loaded successfully")
        return model

    except Exception as e:
        logger.error(f"Failed to load checkpoint: {e}")
        raise


def run_evaluation(
    model: nn.Module, test_loader: DataLoader, config: Dict[str, Any]
) -> Dict[str, Any]:
    """Run model evaluation with MLflow logging."""
    logger.info("Starting evaluation phase")

    active_run = mlflow.active_run()
    use_mlflow = active_run is not None

    try:
        # Create evaluator with MLflow support
        from src.eval.evaluator import Evaluator

        evaluator = Evaluator(model, config, use_mlflow=use_mlflow)

        # Run evaluation
        evaluation_results = evaluator.evaluate(test_loader)

        logger.info("✅ Evaluation completed successfully!")

        # Safe result access with fallbacks
        cls_metrics = evaluation_results.get("classification_metrics", {})
        mpce_metrics = evaluation_results.get("mpce_metrics", {})

        accuracy = cls_metrics.get("accuracy", "N/A")
        hit_time = mpce_metrics.get("mean_hit_time", "N/A")
        coalition_size = mpce_metrics.get("mean_coalition_size", "N/A")

        logger.info(
            f"📊 Results - Accuracy: {accuracy}, Hit-time: {hit_time}, Coalition: {coalition_size}"
        )

        # Print summary to console
        print("\n" + "=" * 60)
        print("🎯 EVALUATION SUMMARY")
        print("=" * 60)
        print(f"Accuracy: {accuracy}")
        print(f"Hit-time: {hit_time}")
        print(f"Coalition size: {coalition_size}")
        print("=" * 60)

        # MLflow에 평가 결과 로깅
        if use_mlflow and (cls_metrics or mpce_metrics):
            try:
                eval_metrics = {}

                # 분류 메트릭
                for key, value in cls_metrics.items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        eval_metrics[f"eval_{key}"] = float(value)

                # MPCE 메트릭
                for key, value in mpce_metrics.items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        eval_metrics[f"eval_{key}"] = float(value)

                # 성능 메트릭
                perf_metrics = evaluation_results.get("performance_metrics", {})
                for key, value in perf_metrics.items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        eval_metrics[f"perf_{key}"] = float(value)

                if eval_metrics:
                    mlflow.log_metrics(eval_metrics)
                    logger.info(f"Logged {len(eval_metrics)} metrics to MLflow")

                # 상태 태그 업데이트
                mlflow.set_tag("status", "completed")

            except Exception as e:
                logger.warning(f"Failed to log evaluation metrics to MLflow: {e}")

        return evaluation_results

    except KeyError as e:
        logger.error(f"Missing key in evaluation results: {e}")
        result = {"status": "incomplete", "error": f"Missing key: {e}"}

        if use_mlflow:
            try:
                mlflow.set_tag("status", "incomplete")
                mlflow.log_param("evaluation_error", str(e)[:100])
            except Exception as mlflow_error:
                logger.warning(f"Failed to log error to MLflow: {mlflow_error}")

        return result

    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        result = {"status": "failed", "error": str(e)}

        if use_mlflow:
            try:
                mlflow.set_tag("status", "failed")
                mlflow.log_param("evaluation_error", str(e)[:100])
            except Exception as mlflow_error:
                logger.warning(f"Failed to log error to MLflow: {mlflow_error}")

        return result


def save_results(
    results: Dict[str, Any], output_dir: Path, config: Dict[str, Any]
) -> None:
    """Save experiment results."""
    logger.info(f"Saving results to: {output_dir}")

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save configuration
    config_path = output_dir / "config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f, indent=2)

    # Save results
    results_path = output_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    logger.info(f"Results saved successfully to {results_path}")


def setup_mlflow_environment() -> tuple[bool, str]:
    """MLflow 환경 설정 with 기존 run 감지"""
    mlflow_tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    mlflow_experiment_id = os.environ.get("MLFLOW_EXPERIMENT_ID")
    mlflow_run_id = os.environ.get("MLFLOW_RUN_ID")

    use_mlflow = False
    mlflow_info = ""

    if mlflow_tracking_uri:
        try:
            mlflow.set_tracking_uri(mlflow_tracking_uri)

            # 🔧 기존 run 확인 후 처리
            if mlflow_run_id:
                logger.info(f"✅ 기존 MLflow run 사용: {mlflow_run_id}")
                # 기존 run으로 연결 (새로운 run 시작하지 않음)
                use_mlflow = True
                mlflow_info = (
                    f"MLflow URI: {mlflow_tracking_uri}, Run ID: {mlflow_run_id}"
                )
            else:
                # 새로운 run 시작
                logger.info("🆕 새로운 MLflow run 시작")
                use_mlflow = True
                mlflow_info = f"MLflow URI: {mlflow_tracking_uri}"

        except Exception as e:
            logger.warning(f"❌ MLflow 설정 실패: {e}")
            use_mlflow = False

    return use_mlflow, mlflow_info


def print_experiment_summary(
    config: Dict[str, Any],
    results: Dict[str, Any],
    output_dir: Path,
    total_time: float,
    mlflow_info: str = "",
) -> str:
    """Generate a comprehensive experiment summary."""

    report = []
    report.append("=" * 70)
    report.append("🎯 MPCE-Net v1 Experiment Summary")
    report.append("=" * 70)

    # Experiment Information
    exp_config = config.get("experiment", {})
    report.append(f"📝 Experiment: {exp_config.get('name', 'Unnamed')}")
    report.append(f"📁 Output: {output_dir}")
    report.append(f"⏱️  Total Time: {total_time:.2f} seconds")

    if mlflow_info:
        report.append(f"📊 {mlflow_info}")

    # Model Configuration
    model_config = config.get("model", {})
    report.append(f"\n🧠 Model Configuration:")
    report.append(f"   Perspectives (K): {model_config.get('K', 'N/A')}")
    report.append(f"   Steps (T): {model_config.get('T', 'N/A')}")

    # Training Configuration
    training_config = config.get("training", {})
    if training_config:
        report.append(f"\n🏋️ Training Configuration:")
        report.append(
            f"   Learning Rate: {training_config.get('learning_rate', 'N/A')}"
        )
        report.append(f"   Lambda Hit: {training_config.get('lambda_hit', 'N/A')}")
        report.append(f"   Lambda Div: {training_config.get('lambda_div', 'N/A')}")
        report.append(f"   Delta: {training_config.get('delta', 'N/A')}")

    # Results
    if "classification_metrics" in results:
        cls_metrics = results["classification_metrics"]
        report.append(f"\n📊 Classification Results:")
        report.append(
            f"   Accuracy: {cls_metrics.get('accuracy', 'N/A'):.4f}"
            if isinstance(cls_metrics.get("accuracy"), (int, float))
            else f"   Accuracy: N/A"
        )
        if "f1_score" in cls_metrics:
            report.append(
                f"   F1 Score: {cls_metrics['f1_score']:.4f}"
                if isinstance(cls_metrics["f1_score"], (int, float))
                else "   F1 Score: N/A"
            )

    if "mpce_metrics" in results:
        mpce_metrics = results["mpce_metrics"]
        report.append(f"\n🎯 MPCE-Specific Results:")
        if "mean_hit_time" in mpce_metrics:
            report.append(
                f"   Mean Hit-time: {mpce_metrics['mean_hit_time']:.2f}"
                if isinstance(mpce_metrics["mean_hit_time"], (int, float))
                else "   Mean Hit-time: N/A"
            )
        if "mean_coalition_size" in mpce_metrics:
            report.append(
                f"   Mean Coalition Size: {mpce_metrics['mean_coalition_size']:.1f}"
                if isinstance(mpce_metrics["mean_coalition_size"], (int, float))
                else "   Mean Coalition Size: N/A"
            )
        if "hit_rate" in mpce_metrics:
            report.append(
                f"   Hit Rate: {mpce_metrics['hit_rate']:.3f}"
                if isinstance(mpce_metrics["hit_rate"], (int, float))
                else "   Hit Rate: N/A"
            )

    report.append("=" * 70)

    return "\n".join(report)


def main():
    """Main entry point with MLflow integration."""
    start_time = time.time()

    try:
        # Parse arguments
        args = parse_arguments()

        # Setup logging
        if args.verbose:
            logging.getLogger().setLevel(logging.DEBUG)
        elif args.quiet:
            logging.getLogger().setLevel(logging.WARNING)

        # Setup MLflow environment
        use_mlflow, mlflow_info = setup_mlflow_environment()

        logger.info("=" * 70)
        logger.info("MPCE-Net v1 - Single Experiment Runner")
        logger.info("=" * 70)
        logger.info(f"Mode: {args.mode}")
        logger.info(f"Config: {args.config}")
        if mlflow_info:
            logger.info(f"MLflow: {mlflow_info}")

        # Load configuration
        try:
            if Path(args.config).exists():
                config = load_config(args.config)
                logger.info("Configuration loaded successfully")
            else:
                logger.warning(f"Config file {args.config} not found, using defaults")
                config = {
                    "model": {"K": 4, "T": 8},
                    "training": {"max_epochs": 10, "learning_rate": 1e-4},
                    "data": {"input_dim": 76, "num_classes": 15, "format": "dummy"},
                    "experiment": {"name": "default_experiment"},
                }
        except Exception as e:
            logger.error(f"Failed to load configuration: {e}")
            return 1

        # Apply command-line overrides
        config = apply_config_overrides(config, args.override)

        # Apply argument overrides
        if args.output_dir:
            config["experiment"] = config.get("experiment", {})
            config["experiment"]["output_dir"] = args.output_dir
        if args.device:
            config["device"] = args.device
        if args.seed:
            config["seed"] = args.seed
        if args.fast_dev_run:
            config["fast_dev_run"] = True
            logger.info("Fast development run enabled")

        # Setup basic experiment infrastructure
        set_seed(config.get("seed", 42))
        logger.info(f"Random seed set: {config.get('seed', 42)}")

        # Device 설정 (안전한 fallback 포함)
        try:
            device = setup_device(config.get("device", "auto"))
        except (ImportError, AttributeError) as e:
            logger.warning(f"setup_device function issue: {e}, using fallback")
            device_spec = config.get("device", "auto")
            if device_spec == "auto":
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                device = torch.device(device_spec)

        # device가 문자열인 경우 torch.device로 변환
        if isinstance(device, str):
            device = torch.device(device)

        logger.info(f"Using device: {device}")

        # GPU 메모리 정리 (멀티프로세스 환경에서 안정성 향상)
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info(f"GPU {device.index} memory cleared")

        # Setup output directory
        output_dir = Path(config.get("experiment", {}).get("output_dir", "outputs"))
        output_dir.mkdir(parents=True, exist_ok=True)

        # Setup data
        train_loader, test_loader, dataset_info = setup_data(config)

        # Setup model
        model = setup_model(config, dataset_info)
        model = model.to(device)

        # Load checkpoint if provided
        if args.checkpoint:
            model = load_model_checkpoint(model, args.checkpoint)

        # Execute based on mode
        results = {"mode": args.mode, "dataset_info": dataset_info}

        if args.mode in ["train", "both"]:
            training_results = run_training(
                model, train_loader, test_loader, config, output_dir
            )
            results["training_results"] = training_results

        if args.mode in ["test", "both"]:
            evaluation_results = run_evaluation(model, test_loader, config)
            results.update(evaluation_results)

        # Save results
        save_results(results, output_dir, config)

        # Print summary
        total_time = time.time() - start_time
        summary = print_experiment_summary(
            config, results, output_dir, total_time, mlflow_info
        )
        print(summary)

        logger.info("🎉 Experiment completed successfully!")

        return 0

    except KeyboardInterrupt:
        logger.info("Experiment interrupted by user")
        return 130
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        logger.debug(f"Traceback: {traceback.format_exc()}")

        # Error 로깅을 MLflow에도 기록
        if mlflow.active_run():
            try:
                mlflow.set_tag("status", "error")
                mlflow.log_param("error_message", str(e)[:100])
            except Exception:
                pass

        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
