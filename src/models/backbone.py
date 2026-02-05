"""
MPCE-Net v1 - src/models/backbone.py
Generated on: 20260203_083806

=== IMPLEMENTATION PROMPT ===

Implement heavyweight Backbone (Gated-MLP).
Class Backbone:
- forward(x_masked): Take masked input [B*K*T,F], return logits [B*K*T,C]
- Architecture: Deep Gated-MLP for classification
- Use GatedMLP blocks from src/models/blocks.py
Hidden size = 64, layers = 6, as specified in config.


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


class Backbone(nn.Module):
    """
    Heavyweight Backbone for MPCE-Net that performs classification on masked inputs.

    Architecture:
        Masked Input [B*K*T, F] -> Deep Gated-MLP -> Logits [B*K*T, C]

    This network takes the masked features (after subset selection) and produces
    classification logits for each perspective and step.
    """

    def __init__(
        self, input_dim: int, num_classes: int, config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize Backbone.

        Args:
            input_dim: Number of input features (F)
            num_classes: Number of output classes (C)
            config: Configuration dictionary for backbone architecture
        """
        super().__init__()

        self.input_dim = input_dim  # F
        self.num_classes = num_classes  # C

        # Default config (heavyweight compared to selector)
        default_config = {
            "hidden_size": 64,
            "num_layers": 6,
            "activation": "gelu",
            "normalization": "layer_norm",
            "dropout": 0.1,
            "use_residual": True,
            "bias": True,
            "use_batch_norm": False,  # LayerNorm generally better for varying input content
            "final_dropout": 0.2,  # Additional dropout before final layer
        }

        if config is None:
            config = {}

        # Merge with defaults
        self.config = {**default_config, **config}

        self.hidden_size = self.config["hidden_size"]
        self.final_dropout = self.config["final_dropout"]

        # Build main classification network
        self.feature_encoder = self._build_feature_encoder()

        # Final classification layer
        self.final_dropout_layer = (
            nn.Dropout(self.final_dropout) if self.final_dropout > 0 else nn.Identity()
        )
        self.classifier = nn.Linear(self.hidden_size, num_classes)

        # Initialize final layer
        self._init_final_layer()

        logger.info(
            f"Backbone created: {input_dim} -> {self.hidden_size}x{self.config['num_layers']} -> {num_classes}"
        )

    def _build_feature_encoder(self) -> nn.Module:
        """Build the main feature encoding network."""
        encoder_config = {**self.config, "num_layers": self.config["num_layers"]}

        return create_mlp_from_config(
            config=encoder_config, input_dim=self.input_dim, output_dim=self.hidden_size
        )

    def _init_final_layer(self):
        """Initialize the final classification layer."""
        # Xavier initialization for the classifier
        nn.init.xavier_uniform_(self.classifier.weight)
        if self.classifier.bias is not None:
            nn.init.constant_(self.classifier.bias, 0.0)

    def forward(self, x_masked: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through backbone.

        Args:
            x_masked: Masked input features [B*K*T, F]
                     This is the flattened tensor after masking and reshaping

        Returns:
            logits: Classification logits [B*K*T, C]

        Note:
            The input is expected to be already flattened from [B,K,T,F] to [B*K*T,F]
            by the calling MPCE-Net module. This backbone treats each masked
            instance independently.
        """
        BKT, F = x_masked.shape
        assert F == self.input_dim, f"Expected input dim {self.input_dim}, got {F}"

        # Feature encoding
        encoded_features = self.feature_encoder(x_masked)  # [B*K*T, hidden_size]

        # Final dropout and classification
        features = self.final_dropout_layer(encoded_features)
        logits = self.classifier(features)  # [B*K*T, C]

        # Shape assertion
        assert logits.shape == (
            BKT,
            self.num_classes,
        ), f"Expected shape ({BKT}, {self.num_classes}), got {logits.shape}"

        return logits

    def forward_with_features(
        self, x_masked: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass that also returns intermediate features.

        Args:
            x_masked: Masked input features [B*K*T, F]

        Returns:
            logits: Classification logits [B*K*T, C]
            features: Intermediate features [B*K*T, hidden_size]
        """
        BKT, F = x_masked.shape
        assert F == self.input_dim, f"Expected input dim {self.input_dim}, got {F}"

        # Feature encoding
        encoded_features = self.feature_encoder(x_masked)  # [B*K*T, hidden_size]

        # Final dropout and classification
        features = self.final_dropout_layer(encoded_features)
        logits = self.classifier(features)  # [B*K*T, C]

        return logits, encoded_features

    def get_feature_importance(self, x_masked: torch.Tensor) -> torch.Tensor:
        """
        Compute input feature importance using gradients.

        Args:
            x_masked: Masked input features [B*K*T, F]

        Returns:
            Feature importance scores [B*K*T, F]
        """
        x_masked.requires_grad_(True)

        # Forward pass
        logits = self.forward(x_masked)

        # Compute gradients w.r.t. predicted class
        pred_classes = logits.argmax(dim=-1)
        selected_logits = logits.gather(1, pred_classes.unsqueeze(1)).squeeze(1)

        # Compute gradients
        gradients = torch.autograd.grad(
            outputs=selected_logits.sum(),
            inputs=x_masked,
            create_graph=False,
            retain_graph=False,
        )[0]

        # Return absolute gradients as importance scores
        importance = torch.abs(gradients)

        return importance

    def get_prediction_confidence(
        self, x_masked: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Get prediction confidence metrics.

        Args:
            x_masked: Masked input features [B*K*T, F]

        Returns:
            Dictionary containing confidence metrics
        """
        with torch.no_grad():
            logits = self.forward(x_masked)  # [B*K*T, C]
            probs = F.softmax(logits, dim=-1)

            # Confidence metrics
            max_probs, pred_classes = torch.max(probs, dim=-1)
            entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)

            # Top-2 margin (difference between top 2 predictions)
            top2_probs, _ = torch.topk(probs, 2, dim=-1)
            margins = top2_probs[:, 0] - top2_probs[:, 1]

            return {
                "max_probs": max_probs,  # [B*K*T] - highest class probability
                "pred_classes": pred_classes,  # [B*K*T] - predicted classes
                "entropy": entropy,  # [B*K*T] - prediction entropy
                "margins": margins,  # [B*K*T] - margin between top 2 classes
                "logits": logits,  # [B*K*T, C] - raw logits
                "probs": probs,  # [B*K*T, C] - probabilities
            }


class LightweightBackbone(nn.Module):
    """
    Lightweight version of Backbone for ablation studies.

    Uses fewer parameters while maintaining the same interface.
    """

    def __init__(
        self, input_dim: int, num_classes: int, config: Optional[Dict[str, Any]] = None
    ):
        """Initialize lightweight backbone."""
        super().__init__()

        self.input_dim = input_dim
        self.num_classes = num_classes

        # Lightweight config
        default_config = {
            "hidden_size": 32,
            "num_layers": 3,
            "activation": "relu",
            "normalization": "layer_norm",
            "dropout": 0.05,
        }

        if config is None:
            config = {}

        self.config = {**default_config, **config}

        # Simple 2-layer MLP
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, self.config["hidden_size"]),
            nn.ReLU(),
            nn.Dropout(self.config["dropout"]),
            nn.Linear(self.config["hidden_size"], self.config["hidden_size"]),
            nn.ReLU(),
            nn.Dropout(self.config["dropout"]),
        )

        self.classifier = nn.Linear(self.config["hidden_size"], num_classes)

        logger.info(
            f"LightweightBackbone created: {input_dim} -> {self.config['hidden_size']} -> {num_classes}"
        )

    def forward(self, x_masked: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        features = self.encoder(x_masked)
        logits = self.classifier(features)
        return logits
