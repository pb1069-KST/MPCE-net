"""
MPCE-Net v1 - src/models/mpce_net.py (CUDA Index Bug Fixed)
Fixed CUDA device-side assertion errors caused by index out of bounds
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, List, Tuple
import logging

from .selector import Selector
from .backbone import Backbone, LightweightBackbone
from .subset_builder import SubsetBuilder

logger = logging.getLogger(__name__)


class MPCENet(nn.Module):
    """
    Main MPCE-Net model with CUDA index safety fixes.

    Fixed issues:
    1. Hit-time index range validation
    2. Safe gather operations
    3. Coalition extraction bounds checking
    """

    def __init__(self, input_dim: int, num_classes: int, config: Dict[str, Any]):
        """Initialize MPCE-Net with safety checks."""
        super().__init__()

        self.input_dim = input_dim  # F
        self.num_classes = num_classes  # C
        self.config = config

        # Extract architecture parameters
        self.K = config.get("K", 4)  # Number of perspectives
        self.T = config.get("T", 8)  # Number of steps

        # Validate parameters to prevent indexing errors
        if self.K < 1:
            raise ValueError(f"K must be >= 1, got {self.K}")
        if self.T < 1:
            raise ValueError(f"T must be >= 1, got {self.T}")
        if input_dim < 1:
            raise ValueError(f"input_dim must be >= 1, got {input_dim}")

        # Initialize components
        self.selector = Selector(
            input_dim=input_dim,
            num_perspectives=self.K,
            config=config.get("selector", {}),
        )

        self.subset_builder = SubsetBuilder(
            total_steps=self.T,
            total_features=input_dim,  # Pass F for validation
            config=config.get("subset_builder", {}),
        )

        self.backbone = Backbone(
            input_dim=input_dim,
            num_classes=num_classes,
            config=config.get("backbone", {}),
        )

        logger.info(
            f"MPCENet created: F={input_dim}, C={num_classes}, K={self.K}, T={self.T}"
        )

    def forward(
        self, x: torch.Tensor, y: Optional[torch.Tensor] = None, mode: str = "train"
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with CUDA safety fixes.

        Args:
            x: Input features [B, F]
            y: Ground truth labels [B] (optional)
            mode: Forward mode ('train' or 'test')

        Returns:
            Dictionary containing all model outputs
        """
        B, F = x.shape

        # [Assert 1] Input shape validation
        assert x.shape == (B, F), f"Expected input ({B}, {F}), got {x.shape}"
        assert F == self.input_dim, f"Expected {self.input_dim} features, got {F}"

        # Step 1: Generate feature scores
        S = self.selector(x)  # [B, K, F]

        # [Assert 2] Selector output shape
        assert S.shape == (
            B,
            self.K,
            F,
        ), f"Expected scores ({B}, {self.K}, {F}), got {S.shape}"

        # Step 2: Generate all masks at once (more efficient)
        M_hard, M_soft = self.subset_builder.generate_all_masks(S)  # [B, K, T, F]

        # [Assert 3] Mask shapes
        assert M_hard.shape == (
            B,
            self.K,
            self.T,
            F,
        ), f"Expected hard masks ({B}, {self.K}, {self.T}, {F}), got {M_hard.shape}"
        assert M_soft.shape == (
            B,
            self.K,
            self.T,
            F,
        ), f"Expected soft masks ({B}, {self.K}, {self.T}, {F}), got {M_soft.shape}"

        # Step 3: Apply masks to input
        x_expanded = x.view(B, 1, 1, F).expand(B, self.K, self.T, F)  # [B, K, T, F]

        # [Assert 4] Expanded input shape
        assert x_expanded.shape == (
            B,
            self.K,
            self.T,
            F,
        ), f"Expected expanded ({B}, {self.K}, {self.T}, {F}), got {x_expanded.shape}"

        # Use straight-through masks for masking
        if mode == "train":
            masks_for_input = M_hard + M_soft - M_soft.detach()
        else:
            masks_for_input = M_hard

        X_masked = x_expanded * masks_for_input  # [B, K, T, F]

        # [Assert 5] Masked input shape
        assert X_masked.shape == (
            B,
            self.K,
            self.T,
            F,
        ), f"Expected masked input ({B}, {self.K}, {self.T}, {F}), got {X_masked.shape}"

        # Step 4: Flatten for backbone processing
        X_flat = X_masked.reshape(B * self.K * self.T, F)  # [B*K*T, F]

        # [Assert 6] Flattened input shape
        assert X_flat.shape == (
            B * self.K * self.T,
            F,
        ), f"Expected flattened shape ({B * self.K * self.T}, {F}), got {X_flat.shape}"

        # Step 5: Backbone forward pass
        logits_flat = self.backbone(X_flat)  # [B*K*T, C]

        # [Assert 7] Backbone output shape
        assert logits_flat.shape == (
            B * self.K * self.T,
            self.num_classes,
        ), f"Expected logits ({B * self.K * self.T}, {self.num_classes}), got {logits_flat.shape}"

        # Step 6: Reshape logits back to structured format
        Y = logits_flat.reshape(B, self.K, self.T, self.num_classes)  # [B, K, T, C]

        # [Assert 8] Structured logits shape
        assert Y.shape == (
            B,
            self.K,
            self.T,
            self.num_classes,
        ), f"Expected Y shape ({B}, {self.K}, {self.T}, {self.num_classes}), got {Y.shape}"

        # Step 7: Compute margins and hit-times
        delta = self.config.get("training", {}).get("delta", 1.0)

        if y is not None:
            # Training mode: use ground truth labels
            m = self.compute_margins_safe(Y, y)  # [B, K, T]
        else:
            # Inference mode: use predicted labels
            temp_preds = self.compute_temp_predictions(Y)  # [B]
            m = self.compute_margins_safe(Y, temp_preds)  # [B, K, T]

        # [Assert 9] Margins shape
        assert m.shape == (
            B,
            self.K,
            self.T,
        ), f"Expected margins ({B}, {self.K}, {self.T}), got {m.shape}"

        # Step 8: Compute hit-times with safety
        t_hit = self.compute_hit_time_safe(m, delta)  # [B, K]

        # [Assert 10] Hit-time shape and range
        assert t_hit.shape == (
            B,
            self.K,
        ), f"Expected hit-time ({B}, {self.K}), got {t_hit.shape}"
        assert torch.all(
            (t_hit >= 0) & (t_hit < self.T)
        ), f"Hit-time values out of range [0, {self.T}): {t_hit}"

        # Step 9: Compute final predictions with safety
        P_final = self.compute_final_predictions_safe(Y, t_hit, mode)  # [B, C]

        # [Assert 11] Final predictions shape
        assert P_final.shape == (
            B,
            self.num_classes,
        ), f"Expected final predictions ({B}, {self.num_classes}), got {P_final.shape}"

        # Step 10: Extract coalitions with safety
        coalitions = self.extract_coalitions_safe(M_hard, t_hit)

        return {
            "Y": Y,  # [B, K, T, C] - All logits
            "M_hard": M_hard,  # [B, K, T, F] - Hard masks
            "M_soft": M_soft,  # [B, K, T, F] - Soft masks
            "S": S,  # [B, K, F] - Feature scores
            "m": m,  # [B, K, T] - Margins
            "t_hit": t_hit,  # [B, K] - Hit times
            "P_final": P_final,  # [B, C] - Final predictions
            "coalitions": coalitions,  # List[List[List[int]]] - Coalition evidence
        }

    def compute_margins_safe(self, Y: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Compute classification margins with safety checks.

        Args:
            Y: Logits [B, K, T, C]
            y: Labels [B]

        Returns:
            Margins [B, K, T] - difference between correct class and max incorrect class
        """
        B, K, T, C = Y.shape

        # Validate labels
        if torch.any(y < 0) or torch.any(y >= C):
            logger.warning(
                f"Invalid labels detected: min={y.min()}, max={y.max()}, valid range=[0, {C})"
            )
            y = torch.clamp(y, 0, C - 1)  # Clamp to valid range

        # Expand labels for broadcasting with proper bounds checking
        y_expanded = y.view(B, 1, 1, 1).expand(B, K, T, 1)  # [B, K, T, 1]

        # Safe gather operation
        try:
            correct_logits = Y.gather(3, y_expanded).squeeze(3)  # [B, K, T]
        except RuntimeError as e:
            logger.error(f"Gather operation failed: {e}")
            logger.error(f"Y shape: {Y.shape}, y_expanded shape: {y_expanded.shape}")
            logger.error(f"y range: [{y.min()}, {y.max()}], expected [0, {C})")
            raise

        # Create mask to exclude correct class with bounds checking
        class_mask = torch.ones_like(Y, dtype=torch.bool)  # [B, K, T, C]
        try:
            class_mask.scatter_(3, y_expanded, False)
        except RuntimeError as e:
            logger.error(f"Scatter operation failed: {e}")
            raise

        # Get max logit from incorrect classes
        incorrect_logits = Y.clone()
        incorrect_logits[~class_mask] = float("-inf")
        max_incorrect_logits = incorrect_logits.max(dim=3)[0]  # [B, K, T]

        # Compute margin
        margins = correct_logits - max_incorrect_logits  # [B, K, T]

        return margins

    def compute_temp_predictions(self, Y: torch.Tensor) -> torch.Tensor:
        """Compute temporary predictions for inference mode."""
        # Use last step average across perspectives
        last_step_logits = Y[:, :, -1, :].mean(dim=1)  # [B, C]
        temp_preds = last_step_logits.argmax(dim=1)  # [B]
        return temp_preds

    def compute_hit_time_safe(
        self, margins: torch.Tensor, delta: float
    ) -> torch.Tensor:
        """
        Find first step where margin >= delta with safety guarantees.

        Args:
            margins: Margins [B, K, T]
            delta: Hit-time threshold

        Returns:
            Hit times [B, K] - GUARANTEED to be in range [0, T-1]
        """
        B, K, T = margins.shape

        # Find first step where margin >= delta
        hit_mask = margins >= delta  # [B, K, T]

        # Safe initialization: last valid step
        t_hit = torch.full((B, K), T - 1, dtype=torch.long, device=margins.device)

        # Find first hit using safe indexing
        for t in range(T):
            # For positions where we haven't found a hit yet and current step is a hit
            not_hit_yet = t_hit == T - 1
            current_hit = hit_mask[:, :, t]

            # Update hit time for new hits
            first_hit = not_hit_yet & current_hit
            t_hit[first_hit] = t

        # Final safety check
        t_hit = torch.clamp(t_hit, 0, T - 1)

        return t_hit

    def compute_final_predictions_safe(
        self, Y: torch.Tensor, t_hit: torch.Tensor, mode: str
    ) -> torch.Tensor:
        """
        Compute final predictions using hit-time ensemble with SAFETY.

        Args:
            Y: Logits [B, K, T, C]
            t_hit: Hit times [B, K] - MUST be in range [0, T-1]
            mode: Forward mode

        Returns:
            Final predictions [B, C]
        """
        B, K, T, C = Y.shape

        # Additional safety check on t_hit
        assert torch.all((t_hit >= 0) & (t_hit < T)), f"Invalid t_hit values: {t_hit}"

        if mode == "train":
            # Training: use last step average
            P_final = F.softmax(Y[:, :, -1, :], dim=-1).mean(dim=1)  # [B, C]
        else:
            # Inference: use hit-time ensemble with SAFE indexing
            hit_logits = torch.zeros(B, K, C, device=Y.device)  # Pre-allocate

            for b in range(B):
                for k in range(K):
                    hit_step = int(t_hit[b, k].item())
                    # SAFETY: Clamp to valid range
                    hit_step = max(0, min(hit_step, T - 1))
                    hit_logits[b, k, :] = Y[b, k, hit_step, :]  # [C]

            P_final = F.softmax(hit_logits, dim=-1).mean(dim=1)  # [B, C]

        return P_final

    def extract_coalitions_safe(
        self, M_hard: torch.Tensor, t_hit: torch.Tensor
    ) -> List[List[List[int]]]:
        """
        Extract coalition evidence with SAFETY checks.

        Args:
            M_hard: Hard masks [B, K, T, F]
            t_hit: Hit times [B, K] - MUST be in range [0, T-1]

        Returns:
            Coalition evidence [B][K][feature_indices]
        """
        B, K, T, F = M_hard.shape
        coalitions = []

        # Safety check on t_hit
        assert torch.all((t_hit >= 0) & (t_hit < T)), f"Invalid t_hit values: {t_hit}"

        for b in range(B):
            batch_coalitions = []

            for k in range(K):
                hit_step = int(t_hit[b, k].item())
                # SAFETY: Clamp to valid range
                hit_step = max(0, min(hit_step, T - 1))

                coalition_mask = M_hard[b, k, hit_step, :]  # [F]

                # Get indices of selected features (safe)
                try:
                    nonzero_result = torch.nonzero(coalition_mask, as_tuple=False)
                    if nonzero_result.numel() > 0:
                        feature_indices = nonzero_result.squeeze(1).tolist()
                        if not isinstance(feature_indices, list):
                            feature_indices = [feature_indices]  # Handle single element
                    else:
                        feature_indices = []
                except Exception as e:
                    logger.warning(f"Coalition extraction failed for b={b}, k={k}: {e}")
                    feature_indices = []

                batch_coalitions.append(feature_indices)

            coalitions.append(batch_coalitions)

        return coalitions

    def get_model_stats(self, outputs: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Compute model statistics for analysis."""
        stats = {}

        # Hit-time statistics
        t_hit = outputs["t_hit"]
        stats["mean_hit_time"] = t_hit.float().mean().item()
        stats["std_hit_time"] = t_hit.float().std().item()
        stats["hit_time_distribution"] = torch.bincount(
            t_hit.flatten(), minlength=self.T
        ).float()

        # Coalition size statistics
        coalitions = outputs["coalitions"]
        coalition_sizes = []
        for batch_coalitions in coalitions:
            for perspective_coalition in batch_coalitions:
                coalition_sizes.append(len(perspective_coalition))

        if coalition_sizes:
            stats["mean_coalition_size"] = sum(coalition_sizes) / len(coalition_sizes)
            stats["coalition_size_distribution"] = torch.bincount(
                torch.tensor(coalition_sizes)
            )

        return stats
