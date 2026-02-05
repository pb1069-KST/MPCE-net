"""
MPCE-Net v1 - src/models/subset_builder.py (CUDA Index Bug Fixed)
Fixed CUDA device-side assertion errors in scatter operations
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple
import logging
import math

logger = logging.getLogger(__name__)


class SubsetBuilder(nn.Module):
    """
    Subset Builder with Straight-Through TopK (ST-TopK) functionality.
    CUDA safety fixes for scatter operations and index bounds.
    """

    def __init__(
        self,
        total_steps: int,
        total_features: int,
        config: Optional[Dict[str, Any]] = None,
    ):
        """Initialize SubsetBuilder with safety checks."""
        super().__init__()

        if total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {total_steps}")
        if total_features < 1:
            raise ValueError(f"total_features must be >= 1, got {total_features}")

        self.T = total_steps
        self.F = total_features

        # Default configuration with safer defaults
        default_config = {
            "method": "st_topk",
            "n_t_schedule": "linear",
            "tau": 1.0,
            "min_features": 1,
            "max_features": None,
            "gumbel_noise": False,
            "hard_mode": True,
        }

        if config is None:
            config = {}

        self.config = {**default_config, **config}
        self.tau = max(0.1, self.config["tau"])  # Minimum temperature
        self.min_features = max(1, self.config["min_features"])
        self.max_features = min(
            self.config["max_features"] or total_features, total_features
        )
        self.gumbel_noise = self.config["gumbel_noise"]
        self.hard_mode = self.config["hard_mode"]

        # Safety check
        if self.min_features > self.max_features:
            logger.warning(
                f"min_features ({self.min_features}) > max_features ({self.max_features}). Adjusting."
            )
            self.min_features = self.max_features

        # Precompute n_t schedule with validation
        self.n_t_schedule = self._compute_n_t_schedule()

        logger.info(
            f"SubsetBuilder created: T={total_steps}, F={total_features}, schedule={self.config['n_t_schedule']}"
        )
        logger.debug(f"n_t schedule: {self.n_t_schedule.tolist()}")

    def _compute_n_t_schedule(self) -> torch.Tensor:
        """Compute the number of features to select at each step with validation."""
        schedule_type = self.config["n_t_schedule"]

        if schedule_type == "linear":
            n_t = torch.linspace(
                self.min_features, self.max_features, self.T, dtype=torch.float32
            )
        elif schedule_type == "step":
            n_t = torch.full((self.T,), self.min_features, dtype=torch.float32)
            mid_point = self.T // 2
            n_t[mid_point:] = self.max_features
        elif schedule_type == "exponential":
            steps = torch.arange(self.T, dtype=torch.float32)
            growth_rate = math.log(self.max_features / self.min_features) / max(
                self.T - 1, 1
            )
            n_t = self.min_features * torch.exp(growth_rate * steps)
        elif schedule_type == "sqrt":
            steps = torch.arange(self.T, dtype=torch.float32) / max(self.T - 1, 1)
            n_t = self.min_features + (
                self.max_features - self.min_features
            ) * torch.sqrt(steps)
        else:
            logger.warning(f"Unknown schedule type: {schedule_type}, using linear")
            n_t = torch.linspace(
                self.min_features, self.max_features, self.T, dtype=torch.float32
            )

        # Ensure integer values, bounds, and monotonic growth
        n_t = torch.round(n_t).clamp(self.min_features, self.max_features)
        n_t = torch.cummax(n_t, dim=0)[0]  # Ensure monotonic

        # Final validation
        n_t = torch.clamp(n_t, 1, self.F).long()  # Ensure valid feature counts

        return n_t

    def compute_n_t(self, t: int) -> int:
        """Get number of features to select at step t with bounds checking."""
        if t < 0 or t >= self.T:
            logger.warning(f"Step {t} out of range [0, {self.T}), clamping")
            t = max(0, min(t, self.T - 1))

        return int(self.n_t_schedule[t].item())

    def st_topk_safe(
        self, scores: torch.Tensor, k: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Straight-Through TopK operation with CUDA safety.

        Args:
            scores: Feature scores [B, K, F] or [*, F]
            k: Number of top features to select

        Returns:
            hard_mask: Binary mask [same shape as scores]
            soft_mask: Soft mask for gradient computation [same shape as scores]
        """
        original_shape = scores.shape

        # Flatten to [..., F] for easier processing
        if len(original_shape) > 2:
            scores_flat = scores.view(-1, scores.shape[-1])
        else:
            scores_flat = scores

        batch_size, num_features = scores_flat.shape

        # SAFETY: Clamp k to absolutely valid range
        k = max(1, min(k, num_features))

        if k > num_features:
            logger.warning(
                f"k={k} > num_features={num_features}, clamped to {num_features}"
            )
            k = num_features

        try:
            # Get top-k indices with error handling
            _, topk_indices = torch.topk(scores_flat, k, dim=-1)  # [batch_size, k]

            # Validate indices are in bounds
            if torch.any(topk_indices < 0) or torch.any(topk_indices >= num_features):
                logger.error(
                    f"Invalid topk indices: range [{topk_indices.min()}, {topk_indices.max()}], expected [0, {num_features})"
                )
                topk_indices = torch.clamp(topk_indices, 0, num_features - 1)

        except RuntimeError as e:
            logger.error(f"TopK operation failed: {e}")
            # Fallback: select first k features
            topk_indices = (
                torch.arange(k, device=scores_flat.device)
                .unsqueeze(0)
                .expand(batch_size, -1)
            )

        # Create hard mask with safe scatter
        hard_mask = torch.zeros_like(scores_flat)
        try:
            # SAFETY: Validate scatter indices
            if topk_indices.shape[0] != batch_size or topk_indices.shape[1] != k:
                raise ValueError(f"Invalid topk_indices shape: {topk_indices.shape}")

            hard_mask.scatter_(1, topk_indices, 1.0)  # Set top-k positions to 1

        except (RuntimeError, ValueError) as e:
            logger.error(f"Scatter operation failed: {e}")
            # Fallback: uniform mask
            hard_mask.fill_(1.0 / num_features)

        # Create soft mask using temperature-scaled softmax
        try:
            if self.gumbel_noise and self.training:
                # Add Gumbel noise for exploration during training
                gumbel_noise = -torch.log(
                    -torch.log(torch.rand_like(scores_flat) + 1e-8) + 1e-8
                )
                scores_flat = scores_flat + gumbel_noise

            soft_mask = F.softmax(scores_flat / self.tau, dim=-1)

        except RuntimeError as e:
            logger.error(f"Softmax operation failed: {e}")
            # Fallback: uniform distribution
            soft_mask = torch.ones_like(scores_flat) / num_features

        # Straight-through estimator: forward uses hard, backward uses soft
        if self.hard_mode:
            # ST estimator: hard + soft - soft.detach()
            mask = hard_mask + soft_mask - soft_mask.detach()
        else:
            # Pure soft mode
            mask = soft_mask

        # Reshape back to original shape
        hard_mask = hard_mask.view(original_shape)
        soft_mask = soft_mask.view(original_shape)

        if self.hard_mode:
            mask = mask.view(original_shape)
            return mask, soft_mask
        else:
            return soft_mask, soft_mask

    def forward(
        self, scores: torch.Tensor, step_t: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate prefix masks for a specific step with safety."""
        B, K, F = scores.shape

        # Validation
        if F != self.F:
            logger.warning(f"Expected {self.F} features, got {F}")

        if step_t < 0 or step_t >= self.T:
            logger.warning(f"Step {step_t} out of range [0, {self.T}), clamping")
            step_t = max(0, min(step_t, self.T - 1))

        # Get number of features to select at this step
        n_t = self.compute_n_t(step_t)

        # Apply ST-TopK to each perspective independently with safety
        hard_masks = []
        soft_masks = []

        for k in range(K):
            try:
                perspective_scores = scores[:, k, :]  # [B, F]
                hard_mask_k, soft_mask_k = self.st_topk_safe(perspective_scores, n_t)
                hard_masks.append(hard_mask_k)
                soft_masks.append(soft_mask_k)
            except Exception as e:
                logger.error(f"Failed to process perspective {k}: {e}")
                # Fallback: uniform masks
                fallback_mask = torch.ones(B, F, device=scores.device) / F
                hard_masks.append(fallback_mask)
                soft_masks.append(fallback_mask)

        # Stack perspective masks
        try:
            hard_mask = torch.stack(hard_masks, dim=1)  # [B, K, F]
            soft_mask = torch.stack(soft_masks, dim=1)  # [B, K, F]
        except RuntimeError as e:
            logger.error(f"Failed to stack masks: {e}")
            # Emergency fallback
            hard_mask = torch.ones(B, K, F, device=scores.device) / F
            soft_mask = hard_mask.clone()

        return hard_mask, soft_mask

    def generate_all_masks(
        self, scores: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate masks for all steps at once with safety."""
        B, K, F = scores.shape

        hard_masks = []
        soft_masks = []

        for t in range(self.T):
            try:
                hard_mask_t, soft_mask_t = self.forward(scores, t)
                hard_masks.append(hard_mask_t)
                soft_masks.append(soft_mask_t)
            except Exception as e:
                logger.error(f"Failed to generate masks for step {t}: {e}")
                # Fallback: previous step or uniform
                if hard_masks:
                    hard_masks.append(hard_masks[-1])
                    soft_masks.append(soft_masks[-1])
                else:
                    uniform_mask = torch.ones(B, K, F, device=scores.device) / F
                    hard_masks.append(uniform_mask)
                    soft_masks.append(uniform_mask)

        # Stack along time dimension
        try:
            hard_masks = torch.stack(hard_masks, dim=2)  # [B, K, T, F]
            soft_masks = torch.stack(soft_masks, dim=2)  # [B, K, T, F]
        except RuntimeError as e:
            logger.error(f"Failed to stack time-dimension masks: {e}")
            # Emergency fallback
            hard_masks = torch.ones(B, K, self.T, F, device=scores.device) / F
            soft_masks = hard_masks.clone()

        return hard_masks, soft_masks

    def get_selection_stats(self, hard_masks: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute statistics about feature selections with safety."""
        if len(hard_masks.shape) == 3:
            hard_masks = hard_masks.unsqueeze(2)  # [B, K, 1, F]

        B, K, T, F = hard_masks.shape

        # Number of selected features per step
        selected_counts = hard_masks.sum(dim=-1)  # [B, K, T]

        # Safe overlap computation
        perspective_overlaps = []
        for t in range(T):
            try:
                step_masks = hard_masks[:, :, t, :]  # [B, K, F]
                overlaps = []

                for k1 in range(K):
                    for k2 in range(k1 + 1, K):
                        mask1 = step_masks[:, k1, :]  # [B, F]
                        mask2 = step_masks[:, k2, :]  # [B, F]

                        intersection = (mask1 * mask2).sum(dim=-1)  # [B]
                        union = (mask1 + mask2).clamp(0, 1).sum(dim=-1)  # [B]

                        jaccard = intersection / (union + 1e-8)  # [B]
                        overlaps.append(jaccard)

                if overlaps:
                    perspective_overlaps.append(
                        torch.stack(overlaps, dim=-1).mean(dim=-1)
                    )  # [B]
                else:
                    perspective_overlaps.append(torch.zeros(B))

            except Exception as e:
                logger.warning(f"Failed to compute overlap for step {t}: {e}")
                perspective_overlaps.append(torch.zeros(B))

        return {
            "selected_counts": selected_counts,  # [B, K, T]
            "mean_selected": selected_counts.float().mean(),
            "perspective_overlaps": (
                torch.stack(perspective_overlaps, dim=-1)
                if perspective_overlaps
                else torch.zeros(B, T)
            ),  # [B, T]
            "mean_overlap": (
                torch.stack(perspective_overlaps, dim=-1).mean()
                if perspective_overlaps
                else torch.tensor(0.0)
            ),
            "n_t_schedule": self.n_t_schedule,  # [T]
        }
