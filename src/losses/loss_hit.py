"""
MPCE-Net v1 - src/losses/loss_hit.py
Generated on: 20260203_083806

=== IMPLEMENTATION PROMPT ===

Implement hit-time loss with temporal weighting.
Function compute_hit_loss(margins, delta, w_t_type='exp', beta=0.1):
- Loss = sum over all steps of w_t * ReLU(delta - margin)
- Support different w_t schedules: exponential, reciprocal, constant
- Return loss tensor and hit-time statistics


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
import math

logger = logging.getLogger(__name__)


def compute_temporal_weights(
    T: int, w_t_type: str = "exp", beta: float = 0.1, device: torch.device = None
) -> torch.Tensor:
    """
    Compute temporal weights w_t for hit-time loss.

    Args:
        T: Number of time steps
        w_t_type: Weight type ("exp", "reciprocal", "constant", "linear")
        beta: Decay parameter for exponential weights
        device: Device to place weights on

    Returns:
        Temporal weights [T]
    """
    t_steps = torch.arange(T, dtype=torch.float32, device=device)

    if w_t_type == "exp":
        # Exponential decay: w_t = exp(-beta * t)
        weights = torch.exp(-beta * t_steps)
    elif w_t_type == "reciprocal":
        # Reciprocal: w_t = 1 / (t + 1)
        weights = 1.0 / (t_steps + 1.0)
    elif w_t_type == "constant":
        # Constant: w_t = 1
        weights = torch.ones_like(t_steps)
    elif w_t_type == "linear":
        # Linear decay: w_t = (T - t) / T
        weights = (T - t_steps) / T
    elif w_t_type == "quadratic":
        # Quadratic decay: w_t = ((T - t) / T)^2
        weights = ((T - t_steps) / T) ** 2
    else:
        raise ValueError(f"Unknown weight type: {w_t_type}")

    return weights


def compute_hit_loss(
    margins: torch.Tensor,
    delta: float,
    w_t_type: str = "exp",
    beta: float = 0.1,
    reduction: str = "mean",
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Compute hit-time loss with temporal weighting.

    The hit-time loss encourages early decision making by penalizing
    steps where the margin is below the threshold delta.

    Loss = E[b,k,t] [w_t * ReLU(delta - margin[b,k,t])]

    Args:
        margins: Classification margins [B, K, T]
        delta: Hit-time threshold
        w_t_type: Temporal weight type ("exp", "reciprocal", "constant")
        beta: Decay parameter for exponential weights
        reduction: Reduction type ("mean", "sum", "none")

    Returns:
        loss: Hit-time loss tensor
        metrics: Dictionary containing hit-time statistics
    """
    B, K, T = margins.shape
    device = margins.device

    # Compute temporal weights
    w_t = compute_temporal_weights(T, w_t_type, beta, device)  # [T]

    # Expand weights for broadcasting
    w_t_expanded = w_t.view(1, 1, T).expand(B, K, T)  # [B, K, T]

    # Compute hit penalty: ReLU(delta - margin)
    hit_penalty = F.relu(delta - margins)  # [B, K, T]

    # Apply temporal weighting
    weighted_penalty = w_t_expanded * hit_penalty  # [B, K, T]

    # Reduce loss
    if reduction == "mean":
        loss = weighted_penalty.mean()
    elif reduction == "sum":
        loss = weighted_penalty.sum()
    elif reduction == "none":
        loss = weighted_penalty
    else:
        raise ValueError(f"Unknown reduction: {reduction}")

    # Compute hit-time statistics
    with torch.no_grad():
        # Find hit times (first step where margin >= delta)
        hit_mask = margins >= delta  # [B, K, T]

        # Initialize hit times to last step
        t_hit = torch.full((B, K), T - 1, dtype=torch.long, device=device)

        # Find first hit for each perspective
        for t in range(T):
            not_hit_yet = t_hit == T - 1
            current_hit = hit_mask[:, :, t]
            first_hit = not_hit_yet & current_hit
            t_hit[first_hit] = t

        # Hit statistics
        mean_hit_time = t_hit.float().mean()
        hit_rate = (t_hit < T - 1).float().mean()  # Fraction that hit before last step

        # Early hit reward (lower is better for loss, but higher hit rate is good)
        early_hit_rate = (t_hit < T // 2).float().mean()

        # Margin statistics
        mean_margin = margins.mean()
        margin_std = margins.std()

        # Per-step hit rates
        step_hit_rates = hit_mask.float().mean(dim=(0, 1))  # [T]

        metrics = {
            "loss_hit": loss.detach() if reduction != "none" else loss.mean().detach(),
            "mean_hit_time": mean_hit_time,
            "hit_rate": hit_rate,
            "early_hit_rate": early_hit_rate,
            "mean_margin": mean_margin,
            "margin_std": margin_std,
            "step_hit_rates": step_hit_rates,
            "t_hit": t_hit,
            "temporal_weights": w_t,
        }

    return loss, metrics


class HitTimeLoss(nn.Module):
    """
    Hit-time loss module for MPCE-Net.

    Encourages early decision making by penalizing steps where
    classification margin is below threshold.
    """

    def __init__(
        self,
        delta: float = 1.0,
        w_t_type: str = "exp",
        beta: float = 0.1,
        reduction: str = "mean",
        adaptive_delta: bool = False,
    ):
        """
        Initialize hit-time loss.

        Args:
            delta: Hit-time threshold
            w_t_type: Temporal weight type
            beta: Decay parameter
            reduction: Loss reduction
            adaptive_delta: Whether to adapt delta during training
        """
        super().__init__()

        self.delta = delta
        self.w_t_type = w_t_type
        self.beta = beta
        self.reduction = reduction
        self.adaptive_delta = adaptive_delta

        # For adaptive delta
        if adaptive_delta:
            self.register_buffer("running_margin_mean", torch.tensor(0.0))
            self.register_buffer("running_margin_std", torch.tensor(1.0))
            self.register_buffer("num_updates", torch.tensor(0))

    def forward(
        self, margins: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass through hit-time loss.

        Args:
            margins: Classification margins [B, K, T]

        Returns:
            loss: Hit-time loss
            metrics: Loss metrics
        """
        # Adaptive delta adjustment
        if self.adaptive_delta and self.training:
            self._update_adaptive_delta(margins)

        return compute_hit_loss(
            margins,
            delta=self.delta,
            w_t_type=self.w_t_type,
            beta=self.beta,
            reduction=self.reduction,
        )

    def _update_adaptive_delta(self, margins: torch.Tensor):
        """Update adaptive delta based on running margin statistics."""
        with torch.no_grad():
            batch_mean = margins.mean()
            batch_std = margins.std()

            # Update running statistics
            momentum = 0.1
            self.num_updates += 1

            if self.num_updates == 1:
                self.running_margin_mean.copy_(batch_mean)
                self.running_margin_std.copy_(batch_std)
            else:
                self.running_margin_mean = (
                    1 - momentum
                ) * self.running_margin_mean + momentum * batch_mean
                self.running_margin_std = (
                    1 - momentum
                ) * self.running_margin_std + momentum * batch_std

            # Adaptive delta: mean + 0.5 * std (adjustable)
            self.delta = float(self.running_margin_mean + 0.5 * self.running_margin_std)
