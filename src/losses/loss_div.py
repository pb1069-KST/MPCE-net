"""
MPCE-Net v1 - src/losses/loss_div.py
Generated on: 20260203_083806

=== IMPLEMENTATION PROMPT ===

Implement diversity loss (combine entropy and jaccard).
Functions:
- compute_entropy_diversity_loss(M_hard): Entropy-based diversity
- compute_jaccard_diversity_loss(coalitions): Jaccard overlap-based
- compute_diversity_loss(M_hard, t_hit, div_type): Combined interface
Return loss tensor and diversity statistics.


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

"""
MPCE-Net v1 - src/losses/loss_div.py

Implements diversity loss functions to encourage diverse perspective behaviors:
- Entropy-based diversity: Maximizes entropy of feature usage across perspectives
- Jaccard-based diversity: Controls overlap between perspective coalitions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple, List
import logging

logger = logging.getLogger(__name__)


def compute_entropy_diversity_loss(
    M_hard: torch.Tensor, mode: str = "feature_usage", eps: float = 1e-8, **kwargs
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Compute entropy-based diversity loss.

    Encourages diverse feature selection patterns across perspectives
    by maximizing entropy of feature usage distributions.

    Args:
        M_hard: Hard masks [B, K, T, F] or [B, K, F]
        mode: Entropy computation mode
            - "feature_usage": Entropy of feature usage across perspectives
            - "perspective_usage": Entropy of perspective usage across features
        eps: Small constant for numerical stability
        **kwargs: Additional arguments (ignored for compatibility)

    Returns:
        loss: Entropy diversity loss (negative entropy for minimization)
        metrics: Diversity statistics
    """
    # Handle different input shapes
    if len(M_hard.shape) == 3:
        # Single step masks [B, K, F]
        B, K, F = M_hard.shape
        T = 1
        M_hard = M_hard.unsqueeze(2)  # [B, K, 1, F]
    else:
        B, K, T, F = M_hard.shape

    if mode == "feature_usage":
        # Compute entropy of feature usage across perspectives
        # For each feature, how diverse is its usage across perspectives?

        # Average over batch and time
        feature_usage = M_hard.float().mean(dim=(0, 2))  # [K, F]

        # For each feature, compute usage distribution across perspectives
        feature_probs = feature_usage / (
            feature_usage.sum(dim=0, keepdim=True) + eps
        )  # [K, F]

        # Compute entropy for each feature
        feature_entropy = -torch.sum(
            feature_probs * torch.log(feature_probs + eps), dim=0
        )  # [F]

        # Average entropy across features
        mean_entropy = feature_entropy.mean()

        # Loss is negative entropy (we want to maximize entropy)
        loss = -mean_entropy

        metrics = {
            "entropy_diversity_loss": loss.detach(),
            "mean_feature_entropy": mean_entropy,
            "feature_entropy": feature_entropy,
            "feature_usage_diversity": feature_usage.std(
                dim=0
            ).mean(),  # Std across perspectives
        }

    elif mode == "perspective_usage":
        # Compute entropy of perspective usage across features
        # For each perspective, how diverse is its feature selection?

        # Average over batch and time
        perspective_usage = M_hard.float().mean(dim=(0, 2))  # [K, F]

        # For each perspective, compute feature selection distribution
        perspective_probs = perspective_usage / (
            perspective_usage.sum(dim=1, keepdim=True) + eps
        )  # [K, F]

        # Compute entropy for each perspective
        perspective_entropy = -torch.sum(
            perspective_probs * torch.log(perspective_probs + eps), dim=1
        )  # [K]

        # Average entropy across perspectives
        mean_entropy = perspective_entropy.mean()

        # Loss is negative entropy
        loss = -mean_entropy

        metrics = {
            "entropy_diversity_loss": loss.detach(),
            "mean_perspective_entropy": mean_entropy,
            "perspective_entropy": perspective_entropy,
            "perspective_usage_diversity": perspective_usage.std(
                dim=1
            ).mean(),  # Std across features
        }

    else:
        raise ValueError(f"Unknown entropy mode: {mode}")

    return loss, metrics


def compute_jaccard_diversity_loss(
    M_hard: torch.Tensor,
    t_hit: Optional[torch.Tensor] = None,
    penalty_type: str = "overlap",
    target_overlap: float = 0.0,
    mode: str = "train",  # Added for compatibility
    **kwargs,  # Accept additional kwargs for compatibility
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Compute Jaccard overlap-based diversity loss.

    Encourages or discourages overlap between perspective coalitions
    using Jaccard similarity measure.

    Args:
        M_hard: Hard masks [B, K, T, F] or [B, K, F]
        t_hit: Hit times [B, K] (if None, use all steps)
        penalty_type: "overlap" (minimize) or "separation" (maximize)
        target_overlap: Target overlap ratio [0, 1]
        mode: Training/evaluation mode (not used but accepted for compatibility)
        **kwargs: Additional keyword arguments (ignored)

    Returns:
        loss: Jaccard diversity loss
        metrics: Diversity statistics
    """
    # Handle different input shapes
    if len(M_hard.shape) == 3:
        # Single step masks [B, K, F]
        B, K, F = M_hard.shape
        masks_for_jaccard = M_hard  # [B, K, F]
    else:
        B, K, T, F = M_hard.shape

        if t_hit is not None:
            # Use hit-time masks
            assert t_hit.shape == (
                B,
                K,
            ), f"Expected t_hit shape ({B}, {K}), got {t_hit.shape}"

            masks_for_jaccard = []
            for b in range(B):
                batch_masks = []
                for k in range(K):
                    hit_step = min(t_hit[b, k].item(), T - 1)  # Clamp to valid range
                    mask = M_hard[b, k, hit_step, :]  # [F]
                    batch_masks.append(mask)
                masks_for_jaccard.append(torch.stack(batch_masks))  # [K, F]
            masks_for_jaccard = torch.stack(masks_for_jaccard)  # [B, K, F]
        else:
            # Use last step masks
            masks_for_jaccard = M_hard[:, :, -1, :]  # [B, K, F]

    # Compute pairwise Jaccard similarities
    jaccard_similarities = []

    for b in range(B):
        batch_jaccard = []
        for k1 in range(K):
            for k2 in range(k1 + 1, K):  # Only upper triangle
                mask1 = masks_for_jaccard[b, k1, :].float()  # [F]
                mask2 = masks_for_jaccard[b, k2, :].float()  # [F]

                # Compute Jaccard similarity
                intersection = torch.sum(mask1 * mask2)
                union = torch.sum(torch.clamp(mask1 + mask2, 0, 1))

                jaccard = intersection / (union + 1e-8)
                batch_jaccard.append(jaccard)

        if batch_jaccard:
            jaccard_similarities.extend(batch_jaccard)

    if not jaccard_similarities:
        # No pairs to compare (K <= 1)
        loss = torch.tensor(0.0, device=M_hard.device)
        metrics = {
            "jaccard_diversity_loss": loss,
            "mean_jaccard_overlap": torch.tensor(0.0, device=M_hard.device),
            "std_jaccard_overlap": torch.tensor(0.0, device=M_hard.device),
        }
        return loss, metrics

    # Convert to tensor
    jaccard_tensor = torch.stack(jaccard_similarities)  # [num_pairs]

    # Compute loss based on penalty type
    if penalty_type == "overlap":
        # Minimize overlap
        loss = jaccard_tensor.mean()
    elif penalty_type == "separation":
        # Maximize overlap
        loss = -jaccard_tensor.mean()
    elif penalty_type == "target":
        # Target specific overlap
        loss = F.mse_loss(
            jaccard_tensor, torch.full_like(jaccard_tensor, target_overlap)
        )
    else:
        raise ValueError(f"Unknown penalty type: {penalty_type}")

    # Compute metrics
    with torch.no_grad():
        mean_overlap = jaccard_tensor.mean()
        std_overlap = (
            jaccard_tensor.std()
            if len(jaccard_tensor) > 1
            else torch.tensor(0.0, device=M_hard.device)
        )
        max_overlap = jaccard_tensor.max()
        min_overlap = jaccard_tensor.min()

        metrics = {
            "jaccard_diversity_loss": loss.detach(),
            "mean_jaccard_overlap": mean_overlap,
            "std_jaccard_overlap": std_overlap,
            "max_jaccard_overlap": max_overlap,
            "min_jaccard_overlap": min_overlap,
        }

    return loss, metrics


def compute_diversity_loss(
    M_hard: torch.Tensor,
    t_hit: Optional[torch.Tensor] = None,
    div_type: str = "jaccard",
    **kwargs,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Unified interface for computing diversity loss.

    Args:
        M_hard: Hard masks [B, K, T, F] or [B, K, F]
        t_hit: Hit times [B, K] (optional)
        div_type: Diversity loss type ("entropy", "jaccard", "combined")
        **kwargs: Additional arguments for specific loss types

    Returns:
        loss: Diversity loss
        metrics: Diversity metrics
    """
    if div_type == "entropy":
        return compute_entropy_diversity_loss(M_hard, **kwargs)
    elif div_type == "jaccard":
        return compute_jaccard_diversity_loss(M_hard, t_hit, **kwargs)
    elif div_type == "combined":
        # Combine entropy and Jaccard losses
        entropy_weight = kwargs.get("entropy_weight", 0.5)
        jaccard_weight = kwargs.get("jaccard_weight", 0.5)

        entropy_loss, entropy_metrics = compute_entropy_diversity_loss(M_hard, **kwargs)
        jaccard_loss, jaccard_metrics = compute_jaccard_diversity_loss(
            M_hard, t_hit, **kwargs
        )

        combined_loss = entropy_weight * entropy_loss + jaccard_weight * jaccard_loss

        # Merge metrics
        combined_metrics = {
            "diversity_loss": combined_loss.detach(),
            "entropy_weight": entropy_weight,
            "jaccard_weight": jaccard_weight,
            **entropy_metrics,
            **jaccard_metrics,
        }

        return combined_loss, combined_metrics
    else:
        raise ValueError(f"Unknown diversity type: {div_type}")


class DiversityLoss(nn.Module):
    """
    Diversity loss module for MPCE-Net.

    Encourages diverse feature selection across perspectives to
    prevent perspective collapse.
    """

    def __init__(
        self,
        div_type: str = "jaccard",
        penalty_type: str = "overlap",
        target_overlap: float = 0.0,
        entropy_mode: str = "feature_usage",
        entropy_weight: float = 0.5,
        jaccard_weight: float = 0.5,
    ):
        """
        Initialize diversity loss.

        Args:
            div_type: Diversity type ("entropy", "jaccard", "combined")
            penalty_type: Penalty type for Jaccard ("overlap", "separation", "target")
            target_overlap: Target overlap for "target" penalty
            entropy_mode: Entropy computation mode
            entropy_weight: Weight for entropy loss in combined mode
            jaccard_weight: Weight for Jaccard loss in combined mode
        """
        super().__init__()

        self.div_type = div_type
        self.penalty_type = penalty_type
        self.target_overlap = target_overlap
        self.entropy_mode = entropy_mode
        self.entropy_weight = entropy_weight
        self.jaccard_weight = jaccard_weight

    def forward(
        self, M_hard: torch.Tensor, t_hit: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass through diversity loss.

        Args:
            M_hard: Hard masks [B, K, T, F] or [B, K, F]
            t_hit: Hit times [B, K]

        Returns:
            loss: Diversity loss
            metrics: Loss metrics
        """
        return compute_diversity_loss(
            M_hard,
            t_hit=t_hit,
            div_type=self.div_type,
            penalty_type=self.penalty_type,
            target_overlap=self.target_overlap,
            mode=self.entropy_mode,
            entropy_weight=self.entropy_weight,
            jaccard_weight=self.jaccard_weight,
        )


def create_diversity_loss_from_config(config: Dict[str, Any]) -> DiversityLoss:
    """
    Create diversity loss from configuration.

    Args:
        config: Configuration dictionary

    Returns:
        Configured diversity loss module
    """
    train_config = config.get("training", {})

    div_type = train_config.get("div_type", "jaccard")
    penalty_type = train_config.get("div_penalty_type", "overlap")
    target_overlap = train_config.get("div_target_overlap", 0.0)
    entropy_mode = train_config.get("div_entropy_mode", "feature_usage")
    entropy_weight = train_config.get("div_entropy_weight", 0.5)
    jaccard_weight = train_config.get("div_jaccard_weight", 0.5)

    return DiversityLoss(
        div_type=div_type,
        penalty_type=penalty_type,
        target_overlap=target_overlap,
        entropy_mode=entropy_mode,
        entropy_weight=entropy_weight,
        jaccard_weight=jaccard_weight,
    )
