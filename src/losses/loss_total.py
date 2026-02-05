"""
MPCE-Net v1 - src/losses/loss_total.py
Generated on: 20260203_083806

=== IMPLEMENTATION PROMPT ===

Implement combined loss function.
Class TotalLoss:
- forward(model_outputs, targets, config): Compute total loss
- Combine L_cls + lambda_hit * L_hit + lambda_div * L_div
- Support ablation by setting lambda values to 0
- Return total loss and detailed loss breakdown
Enable/disable components for ablation studies.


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
from typing import Dict, Any, Optional, Tuple
import logging

from .loss_cls import compute_classification_loss, ClassificationLoss
from .loss_hit import compute_hit_loss, HitTimeLoss
from .loss_div import compute_diversity_loss, DiversityLoss

logger = logging.getLogger(__name__)


class TotalLoss(nn.Module):
    """
    Combined loss function for MPCE-Net.

    Combines classification, hit-time, and diversity losses:
    L_total = L_cls + λ_hit * L_hit + λ_div * L_div

    Supports ablation studies by setting lambda values to 0.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize total loss function.

        Args:
            config: Loss configuration dictionary containing:
                - lambda_hit: Weight for hit-time loss
                - lambda_div: Weight for diversity loss
                - delta: Hit-time threshold
                - w_t_type: Temporal weight type for hit loss
                - w_t_beta: Beta parameter for temporal weights
                - div_type: Diversity loss type
                - class_weights: Optional class weights
                - label_smoothing: Label smoothing factor
        """
        super().__init__()

        self.config = config

        # Loss weights
        self.lambda_hit = config.get("lambda_hit", 0.1)
        self.lambda_div = config.get("lambda_div", 0.01)

        # Hit-time loss parameters
        self.delta = config.get("delta", 1.0)
        self.w_t_type = config.get("w_t_type", "exp")
        self.w_t_beta = config.get("w_t_beta", 0.1)

        # Diversity loss parameters
        self.div_type = config.get("div_type", "jaccard")
        self.div_penalty_type = config.get("div_penalty_type", "overlap")

        # Classification loss parameters
        self.label_smoothing = config.get("label_smoothing", 0.0)

        # Initialize loss modules
        self._init_loss_modules()

        logger.info(
            f"TotalLoss initialized: λ_hit={self.lambda_hit}, λ_div={self.lambda_div}, δ={self.delta}"
        )

    def _init_loss_modules(self):
        """Initialize individual loss modules."""
        # Classification loss module
        num_classes = self.config.get("num_classes", 2)
        class_weights = self.config.get("class_weights", None)

        self.cls_loss = ClassificationLoss(
            num_classes=num_classes,
            class_weights=class_weights,
            label_smoothing=self.label_smoothing,
        )

        # Hit-time loss module
        if self.lambda_hit > 0:
            self.hit_loss = HitTimeLoss(
                delta=self.delta, w_t_type=self.w_t_type, beta=self.w_t_beta
            )
        else:
            self.hit_loss = None

        # Diversity loss module
        if self.lambda_div > 0:
            self.div_loss = DiversityLoss(
                div_type=self.div_type, penalty_type=self.div_penalty_type
            )
        else:
            self.div_loss = None

    def forward(
        self,
        model_outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        mode: str = "train",
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute total loss from model outputs.

        Args:
            model_outputs: Dictionary containing model outputs:
                - P_final: Final predictions [B, C]
                - m: Margins [B, K, T]
                - M_hard: Hard masks [B, K, T, F]
                - t_hit: Hit times [B, K]
            targets: Ground truth labels [B]
            mode: Forward mode ("train" or "test")

        Returns:
            total_loss: Combined loss tensor
            loss_dict: Dictionary containing detailed loss breakdown
        """
        # Extract model outputs
        P_final = model_outputs["P_final"]  # [B, C]
        m = model_outputs["m"]  # [B, K, T]
        M_hard = model_outputs["M_hard"]  # [B, K, T, F]
        t_hit = model_outputs["t_hit"]  # [B, K]

        # Initialize loss dictionary
        loss_dict = {}

        # 1. Classification Loss (always computed)
        cls_loss, cls_metrics = self.cls_loss(P_final, targets)
        loss_dict.update(cls_metrics)
        loss_dict["loss_cls_weighted"] = cls_loss

        total_loss = cls_loss

        # 2. Hit-time Loss (optional)
        if self.lambda_hit > 0 and self.hit_loss is not None:
            hit_loss, hit_metrics = self.hit_loss(m)
            loss_dict.update(hit_metrics)

            weighted_hit_loss = self.lambda_hit * hit_loss
            loss_dict["loss_hit_weighted"] = weighted_hit_loss

            total_loss = total_loss + weighted_hit_loss
        else:
            # Zero hit loss for ablation
            loss_dict["loss_hit"] = torch.tensor(0.0, device=P_final.device)
            loss_dict["loss_hit_weighted"] = torch.tensor(0.0, device=P_final.device)

        # 3. Diversity Loss (optional)
        if self.lambda_div > 0 and self.div_loss is not None:
            div_loss, div_metrics = self.div_loss(M_hard, t_hit)
            loss_dict.update(div_metrics)

            weighted_div_loss = self.lambda_div * div_loss
            loss_dict["loss_div_weighted"] = weighted_div_loss

            total_loss = total_loss + weighted_div_loss
        else:
            # Zero diversity loss for ablation
            loss_dict["loss_div"] = torch.tensor(0.0, device=P_final.device)
            loss_dict["loss_div_weighted"] = torch.tensor(0.0, device=P_final.device)

        # Total loss
        loss_dict["loss_total"] = total_loss

        # Loss weights for logging
        loss_dict["lambda_hit"] = torch.tensor(self.lambda_hit)
        loss_dict["lambda_div"] = torch.tensor(self.lambda_div)

        return total_loss, loss_dict

    def compute_loss_breakdown(
        self, loss_dict: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        """
        Compute loss component percentages for analysis.

        Args:
            loss_dict: Dictionary containing loss components

        Returns:
            Dictionary with loss breakdown percentages
        """
        total = loss_dict["loss_total"].item()

        if total == 0:
            return {"cls_pct": 0.0, "hit_pct": 0.0, "div_pct": 0.0}

        cls_pct = (loss_dict["loss_cls_weighted"].item() / total) * 100
        hit_pct = (loss_dict["loss_hit_weighted"].item() / total) * 100
        div_pct = (loss_dict["loss_div_weighted"].item() / total) * 100

        return {"cls_pct": cls_pct, "hit_pct": hit_pct, "div_pct": div_pct}

    def update_weights(
        self, lambda_hit: Optional[float] = None, lambda_div: Optional[float] = None
    ):
        """
        Update loss weights dynamically.

        Args:
            lambda_hit: New hit-time loss weight
            lambda_div: New diversity loss weight
        """
        if lambda_hit is not None:
            self.lambda_hit = lambda_hit
            logger.info(f"Updated lambda_hit to {lambda_hit}")

        if lambda_div is not None:
            self.lambda_div = lambda_div
            logger.info(f"Updated lambda_div to {lambda_div}")


def create_total_loss_from_config(config: Dict[str, Any]) -> TotalLoss:
    """
    Create TotalLoss from configuration.

    Args:
        config: Configuration dictionary

    Returns:
        Initialized TotalLoss module
    """
    # Extract training config
    training_config = config.get("training", {})
    data_config = config.get("data", {})

    # Build loss configuration
    loss_config = {
        "lambda_hit": training_config.get("lambda_hit", 0.1),
        "lambda_div": training_config.get("lambda_div", 0.01),
        "delta": training_config.get("delta", 1.0),
        "w_t_type": training_config.get("w_t_type", "exp"),
        "w_t_beta": training_config.get("w_t_beta", 0.1),
        "div_type": training_config.get("div_type", "jaccard"),
        "div_penalty_type": training_config.get("div_penalty_type", "overlap"),
        "label_smoothing": training_config.get("label_smoothing", 0.0),
        "num_classes": data_config.get("num_classes", 2),
    }

    return TotalLoss(loss_config)
