"""
MPCE-Net v1 - src/losses/loss_cls.py
Generated on: 20260203_083806

=== IMPLEMENTATION PROMPT ===

Implement classification loss.
Function compute_classification_loss(P_final, y):
- Standard cross-entropy loss on final predictions
- Return loss tensor and metrics dict
Keep it simple - just CE loss for now.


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
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


def compute_classification_loss(
    P_final: torch.Tensor,
    y: torch.Tensor,
    class_weights: Optional[torch.Tensor] = None,
    label_smoothing: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Compute classification loss using cross-entropy.

    Args:
        P_final: Final predictions [B, C] - probabilities or logits
        y: Ground truth labels [B]
        class_weights: Optional class weights for imbalanced data [C]
        label_smoothing: Label smoothing factor (0.0 = no smoothing)

    Returns:
        loss: Classification loss tensor
        metrics: Dictionary containing loss metrics
    """
    B, C = P_final.shape
    assert y.shape == (B,), f"Expected labels shape ({B},), got {y.shape}"
    assert torch.all((y >= 0) & (y < C)), f"Labels must be in range [0, {C})"

    # Compute cross-entropy loss
    if class_weights is not None:
        assert class_weights.shape == (
            C,
        ), f"Class weights must have shape ({C},), got {class_weights.shape}"
        class_weights = class_weights.to(P_final.device)

    loss = F.cross_entropy(
        P_final,
        y,
        weight=class_weights,
        label_smoothing=label_smoothing,
        reduction="mean",
    )

    # Compute metrics
    with torch.no_grad():
        # Convert to probabilities if needed
        if P_final.requires_grad:
            probs = F.softmax(P_final.detach(), dim=-1)
        else:
            probs = F.softmax(P_final, dim=-1)

        # Predictions and accuracy
        pred_classes = probs.argmax(dim=-1)  # [B]
        accuracy = (pred_classes == y).float().mean()

        # Confidence metrics
        pred_probs = probs.gather(1, y.unsqueeze(1)).squeeze(
            1
        )  # [B] - prob of correct class
        confidence = pred_probs.mean()

        # Cross-entropy (negative log likelihood)
        nll = F.nll_loss(torch.log(probs + 1e-8), y, reduction="mean")

        metrics = {
            "loss_cls": loss.detach(),
            "accuracy": accuracy,
            "nll": nll,
            "confidence": confidence,
            "pred_classes": pred_classes,
        }

    return loss, metrics


class ClassificationLoss(nn.Module):
    """
    Classification loss module for MPCE-Net.

    Supports various classification loss types and configurations.
    """

    def __init__(
        self,
        num_classes: int,
        loss_type: str = "cross_entropy",
        class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
        focal_alpha: float = 1.0,
        focal_gamma: float = 2.0,
    ):
        """
        Initialize classification loss.

        Args:
            num_classes: Number of classes
            loss_type: Type of loss ("cross_entropy", "focal", "weighted_ce")
            class_weights: Class weights for imbalanced data
            label_smoothing: Label smoothing factor
            focal_alpha: Focal loss alpha parameter
            focal_gamma: Focal loss gamma parameter
        """
        super().__init__()

        self.num_classes = num_classes
        self.loss_type = loss_type
        self.label_smoothing = label_smoothing
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

        # Register class weights as buffer
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights)
        else:
            self.class_weights = None

    def forward(
        self, P_final: torch.Tensor, y: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass through classification loss.

        Args:
            P_final: Final predictions [B, C]
            y: Ground truth labels [B]

        Returns:
            loss: Classification loss
            metrics: Loss metrics dictionary
        """
        if self.loss_type == "cross_entropy":
            return compute_classification_loss(
                P_final,
                y,
                class_weights=self.class_weights,
                label_smoothing=self.label_smoothing,
            )
        elif self.loss_type == "focal":
            return self._compute_focal_loss(P_final, y)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

    def _compute_focal_loss(
        self, P_final: torch.Tensor, y: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute focal loss for handling class imbalance.

        Args:
            P_final: Predictions [B, C]
            y: Labels [B]

        Returns:
            loss: Focal loss
            metrics: Metrics dictionary
        """
        B, C = P_final.shape

        # Convert to probabilities
        probs = F.softmax(P_final, dim=-1)

        # Get probabilities for correct classes
        pt = probs.gather(1, y.unsqueeze(1)).squeeze(1)  # [B]

        # Compute focal weight: (1 - pt)^gamma
        focal_weight = (1 - pt).pow(self.focal_gamma)

        # Compute alpha weight if specified
        if self.focal_alpha != 1.0:
            alpha_weight = self.focal_alpha
            focal_weight = alpha_weight * focal_weight

        # Compute focal loss
        ce_loss = F.cross_entropy(P_final, y, reduction="none")  # [B]
        focal_loss = (focal_weight * ce_loss).mean()

        # Compute metrics
        with torch.no_grad():
            pred_classes = probs.argmax(dim=-1)
            accuracy = (pred_classes == y).float().mean()
            confidence = pt.mean()

            metrics = {
                "loss_cls": focal_loss.detach(),
                "accuracy": accuracy,
                "confidence": confidence,
                "focal_weight_mean": focal_weight.mean(),
                "pred_classes": pred_classes,
            }

        return focal_loss, metrics
