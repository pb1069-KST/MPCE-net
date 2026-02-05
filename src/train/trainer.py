"""
MPCE-Net v1 - src/train/trainer.py (MLflow Integrated)

Implement training loop manager with MLflow logging.
Class Trainer:
- train_epoch(): Single epoch training with progress tracking
- validate(): Optional validation step
- save_checkpoint(): Save model, optimizer, metrics
- load_checkpoint(): Restore training state
- train(): Full training loop with logging and checkpointing
Handle mixed precision, gradient clipping, learning rate scheduling, MLflow logging.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, LinearLR, SequentialLR
from typing import Dict, Any, Optional, Tuple, List
import logging
import time
import os
from pathlib import Path
import json
from tqdm import tqdm

# MLflow import (optional)
try:
    import mlflow
    import mlflow.pytorch

    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    mlflow = None

from ..losses.loss_total import TotalLoss, create_total_loss_from_config

logger = logging.getLogger(__name__)


class Trainer:
    """
    Training loop manager for MPCE-Net with MLflow integration.

    Handles training epochs, validation, checkpointing, and logging.
    Supports mixed precision, gradient clipping, learning rate scheduling, and MLflow logging.
    """

    def __init__(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        config: Dict[str, Any],
        val_dataloader: Optional[DataLoader] = None,
        loss_fn: Optional[TotalLoss] = None,
        use_mlflow: bool = False,
    ):
        """
        Initialize Trainer with MLflow support.

        Args:
            model: MPCE-Net model
            train_dataloader: Training data loader
            config: Training configuration
            val_dataloader: Optional validation data loader
            loss_fn: Optional loss function (will create from config if None)
            use_mlflow: Whether to use MLflow logging
        """
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.config = config

        # MLflow setup
        self.use_mlflow = use_mlflow and MLFLOW_AVAILABLE
        if self.use_mlflow and not MLFLOW_AVAILABLE:
            logger.warning(
                "MLflow requested but not available. Continuing without MLflow logging."
            )
            self.use_mlflow = False

        if self.use_mlflow:
            logger.info("MLflow logging enabled for trainer")

        # Extract training config
        self.train_config = config.get("training", {})
        self.experiment_config = config.get("experiment", {})
        self.logging_config = config.get("logging", {})

        # Training parameters
        self.max_epochs = self.train_config.get("max_epochs", 100)
        self.gradient_clip_norm = self.train_config.get("gradient_clip_norm", 1.0)
        self.use_amp = self.train_config.get("use_amp", True)

        # Logging parameters
        self.log_every = self.logging_config.get("log_every", 10)
        self.save_every = self.logging_config.get("save_every", 10)

        # Output directory
        self.output_dir = Path(self.experiment_config.get("output_dir", "outputs"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize training components
        self._init_training_components(loss_fn)

        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_metric = float("-inf")
        self.training_history = []

        logger.info(
            f"Trainer initialized: max_epochs={self.max_epochs}, use_amp={self.use_amp}, use_mlflow={self.use_mlflow}"
        )

    def _init_training_components(self, loss_fn: Optional[TotalLoss] = None):
        """Initialize optimizer, scheduler, loss function, and scaler."""
        # Loss function
        if loss_fn is None:
            self.loss_fn = create_total_loss_from_config(self.config)
        else:
            self.loss_fn = loss_fn

        # Optimizer
        self.optimizer = self._create_optimizer()

        # Learning rate scheduler
        self.scheduler = self._create_scheduler()

        # Mixed precision scaler
        if self.use_amp:
            self.scaler = GradScaler()
        else:
            self.scaler = None

        logger.info(
            f"Training components initialized: {type(self.optimizer).__name__}, {type(self.scheduler).__name__}"
        )

    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create optimizer from config."""
        optimizer_type = self.train_config.get("optimizer", "adamw").lower()
        lr = self.train_config.get("learning_rate", 1e-4)
        weight_decay = self.train_config.get("weight_decay", 1e-5)

        if optimizer_type == "adamw":
            return torch.optim.AdamW(
                self.model.parameters(), lr=lr, weight_decay=weight_decay
            )
        elif optimizer_type == "adam":
            return torch.optim.Adam(
                self.model.parameters(), lr=lr, weight_decay=weight_decay
            )
        elif optimizer_type == "sgd":
            momentum = self.train_config.get("momentum", 0.9)
            return torch.optim.SGD(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
                momentum=momentum,
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")

    def _create_scheduler(self) -> torch.optim.lr_scheduler._LRScheduler:
        """Create learning rate scheduler from config."""
        scheduler_type = self.train_config.get("scheduler", "cosine").lower()
        warmup_epochs = self.train_config.get("warmup_epochs", 0)

        if scheduler_type == "cosine":
            main_scheduler = CosineAnnealingLR(
                self.optimizer, T_max=self.max_epochs - warmup_epochs
            )
        elif scheduler_type == "step":
            step_size = self.train_config.get("step_size", 30)
            gamma = self.train_config.get("gamma", 0.1)
            main_scheduler = StepLR(self.optimizer, step_size=step_size, gamma=gamma)
        elif scheduler_type == "none":
            main_scheduler = StepLR(
                self.optimizer, step_size=self.max_epochs, gamma=1.0
            )
        else:
            raise ValueError(f"Unknown scheduler: {scheduler_type}")

        if warmup_epochs > 0:
            warmup_scheduler = LinearLR(
                self.optimizer, start_factor=0.1, total_iters=warmup_epochs
            )
            scheduler = SequentialLR(
                self.optimizer, [warmup_scheduler, main_scheduler], [warmup_epochs]
            )
        else:
            scheduler = main_scheduler

        return scheduler

    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch with MLflow logging.

        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        epoch_metrics = {
            "loss_total": 0.0,
            "loss_cls": 0.0,
            "loss_hit": 0.0,
            "loss_div": 0.0,
            "accuracy": 0.0,
            "mean_hit_time": 0.0,
            "hit_rate": 0.0,
        }

        num_batches = len(self.train_dataloader)
        epoch_start_time = time.time()

        # Progress bar
        pbar = tqdm(
            self.train_dataloader,
            desc=f"Epoch {self.current_epoch+1}/{self.max_epochs}",
            disable=False,  # Show progress bar
        )

        for batch_idx, (x, y) in enumerate(pbar):
            # Move to device
            device = next(self.model.parameters()).device
            x, y = x.to(device), y.to(device)

            # Training step
            step_metrics = self._train_step(x, y)

            # Accumulate metrics
            for key, value in step_metrics.items():
                if key in epoch_metrics:
                    epoch_metrics[key] += value

            # Update progress bar
            if batch_idx % self.log_every == 0:
                pbar.set_postfix(
                    {
                        "loss": f"{step_metrics['loss_total']:.4f}",
                        "acc": f"{step_metrics['accuracy']:.3f}",
                        "hit_time": f"{step_metrics['mean_hit_time']:.2f}",
                    }
                )

            self.global_step += 1

        # Average metrics over epoch
        for key in epoch_metrics:
            epoch_metrics[key] /= num_batches

        # Add timing info
        epoch_time = time.time() - epoch_start_time
        epoch_metrics["epoch_time"] = epoch_time
        epoch_metrics["lr"] = self.optimizer.param_groups[0]["lr"]

        # Log to MLflow
        self._log_epoch_to_mlflow(epoch_metrics)

        return epoch_metrics

    def _train_step(self, x: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
        """
        Single training step.

        Args:
            x: Input features [B, F]
            y: Ground truth labels [B]

        Returns:
            Step metrics dictionary
        """
        self.optimizer.zero_grad()

        # Forward pass with mixed precision
        if self.use_amp and self.scaler is not None:
            with autocast():
                model_outputs = self.model(x, y, mode="train")
                loss, loss_dict = self.loss_fn(model_outputs, y, mode="train")

            # Backward pass
            self.scaler.scale(loss).backward()

            # Gradient clipping
            if self.gradient_clip_norm > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.gradient_clip_norm
                )

            # Optimizer step
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            # Standard precision
            model_outputs = self.model(x, y, mode="train")
            loss, loss_dict = self.loss_fn(model_outputs, y, mode="train")

            # Backward pass
            loss.backward()

            # Gradient clipping
            if self.gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.gradient_clip_norm
                )

            # Optimizer step
            self.optimizer.step()

        # Extract metrics
        step_metrics = {
            "loss_total": loss_dict["loss_total"].item(),
            "loss_cls": loss_dict["loss_cls"].item(),
            "loss_hit": loss_dict.get("loss_hit", torch.tensor(0.0)).item(),
            "loss_div": loss_dict.get("loss_div", torch.tensor(0.0)).item(),
            "accuracy": loss_dict["accuracy"].item(),
            "mean_hit_time": loss_dict.get("mean_hit_time", torch.tensor(0.0)).item(),
            "hit_rate": loss_dict.get("hit_rate", torch.tensor(0.0)).item(),
        }

        return step_metrics

    def _log_epoch_to_mlflow(self, metrics: Dict[str, float]):
        if not self.use_mlflow:
            return

        try:
            # 🔧 핵심 수정: 기존 MLflow run 재연결
            mlflow_run_id = os.environ.get("MLFLOW_RUN_ID")

            if mlflow_run_id and not mlflow.active_run():
                import mlflow

                mlflow.start_run(run_id=mlflow_run_id)
                logger.info(f"✅ MLflow run 재연결: {mlflow_run_id}")

            if mlflow.active_run():
                # 에포크별 메트릭 로깅
                step = self.current_epoch
                mlflow.log_metrics(
                    {
                        "train_loss": metrics["loss_total"],
                        "train_accuracy": metrics["accuracy"],
                        "train_cls_loss": metrics["loss_cls"],
                        "train_hit_loss": metrics["loss_hit"],
                        "train_div_loss": metrics["loss_div"],
                        "learning_rate": metrics["lr"],
                        "epoch_time": metrics["epoch_time"],
                        "train_mean_hit_time": metrics["mean_hit_time"],
                        "train_hit_rate": metrics["hit_rate"],
                    },
                    step=step,
                )

                logger.debug(f"✅ MLflow 에포크 {step} 로깅 완료")
            else:
                logger.warning("⚠️ MLflow active run이 없어 로깅 건너뜀")

        except Exception as e:
            logger.error(f"❌ MLflow 에포크 로깅 실패: {e}")

    def train(self, resume_from: Optional[str] = None) -> Dict[str, Any]:
        """
        Full training loop with MLflow integration.

        Args:
            resume_from: Optional checkpoint path to resume from

        Returns:
            Training results dictionary
        """
        start_epoch = 0

        # MLflow training start
        if self.use_mlflow and mlflow:
            try:
                mlflow.set_tag("training_status", "started")
                mlflow.log_param("max_epochs", self.max_epochs)
                mlflow.log_param("use_amp", self.use_amp)
                mlflow.log_param("gradient_clip_norm", self.gradient_clip_norm)
            except Exception as e:
                logger.warning(f"Failed to log training start to MLflow: {e}")

        logger.info(f"Starting training from epoch {start_epoch} to {self.max_epochs}")

        try:
            for epoch in range(start_epoch, self.max_epochs):
                self.current_epoch = epoch

                # Train epoch
                train_metrics = self.train_epoch()

                # Update learning rate
                self.scheduler.step()

                # Log metrics
                self.training_history.append(train_metrics)
                self._log_metrics(epoch, train_metrics)

                # Update best metric and log to MLflow
                current_metric = train_metrics["accuracy"]
                if current_metric > self.best_metric:
                    self.best_metric = current_metric

                    if self.use_mlflow and mlflow:
                        try:
                            mlflow.set_tag("best_epoch", epoch)
                            mlflow.log_metric("best_train_accuracy", self.best_metric)
                        except Exception as e:
                            logger.warning(f"Failed to log best metric to MLflow: {e}")

                # Save checkpoint
                if (epoch + 1) % self.save_every == 0 or epoch == self.max_epochs - 1:
                    self.save_checkpoint(epoch, train_metrics)

            # Training completed successfully
            training_results = {
                "final_epoch": self.current_epoch,
                "total_steps": self.global_step,
                "training_history": self.training_history,
                "final_metrics": (
                    self.training_history[-1] if self.training_history else {}
                ),
                "best_metric": self.best_metric,
            }

            # Log final results to MLflow
            if self.use_mlflow and mlflow:
                try:
                    mlflow.set_tag("training_status", "completed")
                    final_metrics = {
                        "final_train_accuracy": training_results["final_metrics"].get(
                            "accuracy", 0
                        ),
                        "final_train_loss": training_results["final_metrics"].get(
                            "loss_total", 0
                        ),
                        "best_train_accuracy": self.best_metric,
                        "epochs_completed": self.max_epochs,
                        "total_steps": self.global_step,
                    }
                    mlflow.log_metrics(final_metrics)
                except Exception as e:
                    logger.warning(
                        f"Failed to log final training results to MLflow: {e}"
                    )

        except Exception as e:
            # Training failed
            if self.use_mlflow and mlflow:
                try:
                    mlflow.set_tag("training_status", "failed")
                    mlflow.log_param("training_error", str(e)[:100])
                except Exception as mlflow_error:
                    logger.warning(
                        f"Failed to log training error to MLflow: {mlflow_error}"
                    )

            logger.error(f"Training failed: {e}")
            raise

        logger.info(f"Training completed! Best accuracy: {self.best_metric:.4f}")
        return training_results

    def save_checkpoint(self, epoch: int, metrics: Dict[str, float]):
        """Save model checkpoint."""
        filename = f"checkpoint_epoch_{epoch:03d}.pth"
        checkpoint_path = self.output_dir / filename

        checkpoint = {
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "metrics": metrics,
            "config": self.config,
            "training_history": self.training_history,
            "best_metric": self.best_metric,
        }

        if self.scaler is not None:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()

        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Checkpoint saved: {checkpoint_path}")

    def _log_metrics(self, epoch: int, metrics: Dict[str, float]):
        """Log training metrics to console."""
        log_str = f"Epoch {epoch+1}/{self.max_epochs} - "
        log_str += f"Loss: {metrics['loss_total']:.4f}, "
        log_str += f"Acc: {metrics['accuracy']:.3f}, "
        log_str += f"Hit Time: {metrics['mean_hit_time']:.2f}, "
        log_str += f"LR: {metrics['lr']:.6f}"

        logger.info(log_str)


def create_trainer_from_config(
    config: Dict[str, Any], use_mlflow: bool = False
) -> callable:
    """
    Create Trainer factory function from configuration.

    This returns a function that can create a Trainer when given model and dataloaders,
    which matches the signature expected by main.py.

    Args:
        config: Configuration dictionary
        use_mlflow: Whether to use MLflow logging

    Returns:
        Function that creates Trainer when called with (model, train_loader, test_loader)
    """

    def trainer_factory(
        model: nn.Module,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
    ):
        return Trainer(
            model=model,
            train_dataloader=train_dataloader,
            config=config,
            val_dataloader=val_dataloader,
            use_mlflow=use_mlflow,
        )

    return trainer_factory
