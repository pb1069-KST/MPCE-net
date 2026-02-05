"""
MPCE-Net v1 - src/models/selector.py
Generated on: 20260203_083806

=== IMPLEMENTATION PROMPT ===

Implement lightweight Selector (Gated-MLP).
Class Selector:
- forward(x): Take input [B,F], return perspective scores [B,K,F]
- Architecture: shared trunk + K separate heads
- Use GatedMLP blocks from src/models/blocks.py
Hidden size = 32, layers = 5, as specified in config.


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
from typing import Dict, Any, Optional
import logging

from .blocks import GatedMLP, create_mlp_from_config

logger = logging.getLogger(__name__)


class Selector(nn.Module):
    """
    Lightweight Selector for MPCE-Net that generates perspective-specific feature scores.

    Architecture:
        Input [B, F] -> Shared Trunk -> K separate heads -> Output [B, K, F]

    The selector determines which features each perspective should focus on
    at each step of the prefix selection process.
    """

    def __init__(
        self,
        input_dim: int,
        num_perspectives: int,
        config: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize Selector.

        Args:
            input_dim: Number of input features (F)
            num_perspectives: Number of perspectives (K)
            config: Configuration dictionary for selector architecture
        """
        super().__init__()

        self.input_dim = input_dim  # F
        self.num_perspectives = num_perspectives  # K

        # Default config
        default_config = {
            "hidden_size": 32,
            "num_layers": 5,
            "activation": "gelu",
            "normalization": "layer_norm",
            "dropout": 0.1,
            "use_residual": True,
            "bias": True,
            "trunk_layers": 3,  # Number of layers in shared trunk
            "head_layers": 2,  # Number of layers in each head
        }

        if config is None:
            config = {}

        # Merge with defaults
        self.config = {**default_config, **config}

        self.hidden_size = self.config["hidden_size"]
        self.trunk_layers = self.config["trunk_layers"]
        self.head_layers = self.config["head_layers"]

        # Ensure we have enough layers
        total_layers = self.config["num_layers"]
        if self.trunk_layers + self.head_layers > total_layers:
            logger.warning(
                f"Trunk ({self.trunk_layers}) + Head ({self.head_layers}) layers exceed total layers ({total_layers}). Adjusting..."
            )
            self.trunk_layers = max(1, total_layers - self.head_layers)
            self.head_layers = total_layers - self.trunk_layers

        # Build shared trunk
        self.shared_trunk = self._build_shared_trunk()

        # Build perspective heads
        self.perspective_heads = nn.ModuleList(
            [
                self._build_perspective_head(perspective_id=k)
                for k in range(num_perspectives)
            ]
        )

        # Output projection (optional feature scoring transformation)
        self.output_transform = nn.Linear(input_dim, input_dim, bias=False)
        nn.init.eye_(self.output_transform.weight)  # Start with identity

        logger.info(
            f"Selector created: {input_dim} -> trunk({self.hidden_size}) -> {num_perspectives} heads -> [{num_perspectives}, {input_dim}]"
        )

    def _build_shared_trunk(self) -> nn.Module:
        """Build shared trunk network."""
        if self.trunk_layers == 0:
            return nn.Identity()

        trunk_config = {**self.config, "num_layers": self.trunk_layers}

        return create_mlp_from_config(
            config=trunk_config, input_dim=self.input_dim, output_dim=self.hidden_size
        )

    def _build_perspective_head(self, perspective_id: int) -> nn.Module:
        """
        Build individual perspective head.

        Args:
            perspective_id: ID of the perspective (for potential customization)
        """
        if self.head_layers == 0:
            # Direct mapping from trunk to features
            return nn.Linear(self.hidden_size, self.input_dim)

        head_config = {**self.config, "num_layers": self.head_layers}

        return create_mlp_from_config(
            config=head_config,
            input_dim=self.hidden_size,
            output_dim=self.input_dim,  # Output feature scores
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through selector.

        Args:
            x: Input features [B, F]

        Returns:
            Perspective scores [B, K, F]

        Each score S[b,k,f] represents how important feature f is
        for perspective k on sample b.
        """
        B, F = x.shape
        assert F == self.input_dim, f"Expected input dim {self.input_dim}, got {F}"

        # Shared trunk processing
        trunk_out = self.shared_trunk(x)  # [B, hidden_size]

        # Generate perspective-specific feature scores
        perspective_scores = []

        for k, head in enumerate(self.perspective_heads):
            # Each head generates feature scores for one perspective
            head_out = head(trunk_out)  # [B, F]
            perspective_scores.append(head_out)

        # Stack perspective scores
        scores = torch.stack(perspective_scores, dim=1)  # [B, K, F]

        # Optional output transformation (feature-wise scaling/shifting)
        scores = self.output_transform(scores)  # [B, K, F]

        # Shape assertion
        assert scores.shape == (
            B,
            self.num_perspectives,
            F,
        ), f"Expected shape ({B}, {self.num_perspectives}, {F}), got {scores.shape}"

        return scores

    def get_perspective_weights(self) -> torch.Tensor:
        """
        Get learned perspective head weights for analysis.

        Returns:
            Perspective weights [K, hidden_size, F]
        """
        weights = []
        for head in self.perspective_heads:
            if isinstance(head, nn.Linear):
                weights.append(head.weight)  # [F, hidden_size]
            else:
                # For multi-layer heads, get the last layer weight
                last_layer = None
                for module in head.modules():
                    if isinstance(module, nn.Linear):
                        last_layer = module
                if last_layer is not None:
                    weights.append(last_layer.weight)  # [F, hidden_size]
                else:
                    weights.append(torch.zeros(self.input_dim, self.hidden_size))

        return torch.stack(weights, dim=0)  # [K, F, hidden_size]

    def get_feature_importance_stats(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Analyze feature importance statistics across perspectives.

        Args:
            x: Input batch [B, F]

        Returns:
            Dictionary of statistics
        """
        with torch.no_grad():
            scores = self.forward(x)  # [B, K, F]

            stats = {
                "mean_scores": scores.mean(dim=0),  # [K, F] - average across batch
                "std_scores": scores.std(dim=0),  # [K, F] - std across batch
                "max_scores": scores.max(dim=0)[0],  # [K, F] - max across batch
                "min_scores": scores.min(dim=0)[0],  # [K, F] - min across batch
            }

            # Cross-perspective statistics
            stats["perspective_similarity"] = self._compute_perspective_similarity(
                scores
            )
            stats["feature_variance_across_perspectives"] = scores.var(dim=1).mean(
                dim=0
            )  # [F]

            return stats

    def _compute_perspective_similarity(self, scores: torch.Tensor) -> torch.Tensor:
        """
        Compute pairwise similarity between perspectives.

        Args:
            scores: Perspective scores [B, K, F]

        Returns:
            Similarity matrix [K, K]
        """
        B, K, F = scores.shape

        # Average scores across batch
        avg_scores = scores.mean(dim=0)  # [K, F]

        # Compute cosine similarity between perspectives
        similarity_matrix = F.cosine_similarity(
            avg_scores.unsqueeze(0),  # [1, K, F]
            avg_scores.unsqueeze(1),  # [K, 1, F]
            dim=2,
        )  # [K, K]

        return similarity_matrix
