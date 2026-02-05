"""
MPCE-Net v1 - src/models/blocks.py
Generated on: 20260203_083806

=== IMPLEMENTATION PROMPT ===

Implement Gated-MLP building blocks.
Classes:
- GatedMLPBlock: Single gated MLP layer with activation and normalization
- GatedMLP: Multi-layer gated MLP with configurable architecture
Support different activations (GELU, ReLU), normalizations (LayerNorm), dropout.
Keep it modular for reuse in selector and backbone.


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
from typing import Dict, Any, Optional, Union
import logging

logger = logging.getLogger(__name__)


class GatedMLPBlock(nn.Module):
    """
    Single Gated-MLP layer with gating mechanism, activation, and normalization.

    Architecture:
        input -> Linear -> Activation -> Dropout -> Gate -> Output
        where Gate = sigmoid(Linear_gate(input)) * Linear_output(processed)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: Optional[int] = None,
        activation: str = "gelu",
        normalization: str = "layer_norm",
        dropout: float = 0.0,
        bias: bool = True,
    ):
        """
        Initialize Gated-MLP block.

        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            output_dim: Output dimension (if None, uses hidden_dim)
            activation: Activation function ('gelu', 'relu', 'swish')
            normalization: Normalization type ('layer_norm', 'batch_norm', 'none')
            dropout: Dropout probability
            bias: Whether to use bias in linear layers
        """
        super().__init__()

        if output_dim is None:
            output_dim = hidden_dim

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.dropout_prob = dropout

        # Main pathway: input -> hidden
        self.linear_main = nn.Linear(input_dim, hidden_dim, bias=bias)

        # Gate pathway: input -> hidden (for gating)
        self.linear_gate = nn.Linear(input_dim, hidden_dim, bias=bias)

        # Output pathway: hidden -> output
        self.linear_out = nn.Linear(hidden_dim, output_dim, bias=bias)

        # Activation function
        self.activation = self._get_activation(activation)

        # Normalization
        if normalization == "layer_norm":
            self.norm = nn.LayerNorm(hidden_dim)
        elif normalization == "batch_norm":
            self.norm = nn.BatchNorm1d(hidden_dim)
        elif normalization == "none":
            self.norm = nn.Identity()
        else:
            raise ValueError(f"Unknown normalization: {normalization}")

        # Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Initialize weights
        self._init_weights()

    def _get_activation(self, activation: str) -> nn.Module:
        """Get activation function by name."""
        activation = activation.lower()
        if activation == "gelu":
            return nn.GELU()
        elif activation == "relu":
            return nn.ReLU()
        elif activation == "swish" or activation == "silu":
            return nn.SiLU()
        elif activation == "tanh":
            return nn.Tanh()
        elif activation == "none" or activation == "identity":
            return nn.Identity()
        else:
            raise ValueError(f"Unknown activation: {activation}")

    def _init_weights(self):
        """Initialize layer weights using Xavier uniform."""
        for module in [self.linear_main, self.linear_gate, self.linear_out]:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through gated MLP block.

        Args:
            x: Input tensor [*, input_dim]

        Returns:
            Output tensor [*, output_dim]
        """
        # Shape assertion
        assert (
            x.shape[-1] == self.input_dim
        ), f"Expected input dim {self.input_dim}, got {x.shape[-1]}"

        # Main pathway
        main_out = self.linear_main(x)  # [*, hidden_dim]
        main_out = self.activation(main_out)
        main_out = self.norm(main_out)
        main_out = self.dropout(main_out)

        # Gate pathway
        gate_out = self.linear_gate(x)  # [*, hidden_dim]
        gate_out = torch.sigmoid(gate_out)  # Sigmoid gating

        # Apply gating
        gated_out = main_out * gate_out  # [*, hidden_dim]

        # Final output
        output = self.linear_out(gated_out)  # [*, output_dim]

        return output


class GatedMLP(nn.Module):
    """
    Multi-layer Gated-MLP with configurable architecture.

    Stacks multiple GatedMLPBlock layers with residual connections (optional).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        activation: str = "gelu",
        normalization: str = "layer_norm",
        dropout: float = 0.0,
        use_residual: bool = True,
        bias: bool = True,
    ):
        """
        Initialize multi-layer Gated-MLP.

        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            output_dim: Output dimension
            num_layers: Number of layers
            activation: Activation function
            normalization: Normalization type
            dropout: Dropout probability
            use_residual: Whether to use residual connections
            bias: Whether to use bias in linear layers
        """
        super().__init__()

        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.use_residual = use_residual

        # Build layers
        self.layers = nn.ModuleList()

        for i in range(num_layers):
            if i == 0:
                # First layer: input_dim -> hidden_dim
                layer_input_dim = input_dim
                layer_output_dim = hidden_dim
            elif i == num_layers - 1:
                # Last layer: hidden_dim -> output_dim
                layer_input_dim = hidden_dim
                layer_output_dim = output_dim
            else:
                # Middle layers: hidden_dim -> hidden_dim
                layer_input_dim = hidden_dim
                layer_output_dim = hidden_dim

            layer = GatedMLPBlock(
                input_dim=layer_input_dim,
                hidden_dim=hidden_dim,
                output_dim=layer_output_dim,
                activation=activation,
                normalization=normalization,
                dropout=dropout,
                bias=bias,
            )
            self.layers.append(layer)

        # Optional final layer norm
        if normalization != "none":
            self.final_norm = nn.LayerNorm(output_dim)
        else:
            self.final_norm = nn.Identity()

        logger.debug(
            f"GatedMLP created: {input_dim} -> {hidden_dim}x{num_layers} -> {output_dim}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through multi-layer Gated-MLP.

        Args:
            x: Input tensor [*, input_dim]

        Returns:
            Output tensor [*, output_dim]
        """
        # Shape assertion
        assert (
            x.shape[-1] == self.input_dim
        ), f"Expected input dim {self.input_dim}, got {x.shape[-1]}"

        current = x

        for i, layer in enumerate(self.layers):
            layer_out = layer(current)

            # Residual connection (only for same-dimension layers)
            if (
                self.use_residual
                and i > 0
                and i < self.num_layers - 1  # Not first or last layer
                and current.shape[-1] == layer_out.shape[-1]
            ):  # Same dimension
                current = current + layer_out
            else:
                current = layer_out

        # Final normalization
        output = self.final_norm(current)

        return output


def create_mlp_from_config(
    config: Dict[str, Any], input_dim: int, output_dim: int
) -> nn.Module:
    """
    Create MLP from configuration dictionary.

    Args:
        config: Configuration containing MLP parameters
        input_dim: Input dimension
        output_dim: Output dimension

    Returns:
        Configured MLP module
    """
    mlp_type = config.get("type", "gated")  # gated, simple
    hidden_dim = config.get("hidden_size", 64)
    num_layers = config.get("num_layers", 3)
    activation = config.get("activation", "gelu")
    normalization = config.get("normalization", "layer_norm")
    dropout = config.get("dropout", 0.0)
    use_residual = config.get("use_residual", True)
    bias = config.get("bias", True)

    if mlp_type == "gated":
        return GatedMLP(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_layers=num_layers,
            activation=activation,
            normalization=normalization,
            dropout=dropout,
            use_residual=use_residual,
            bias=bias,
        )
    else:
        raise ValueError(f"Unknown MLP type: {mlp_type}")
