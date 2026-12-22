"""Dynamic PyTorch MLP for PneumoSense binary feature classification."""

from __future__ import annotations

import torch
from torch import nn


FEATURE_DIMENSIONS = {
    "vggish": 128,
    "handcrafted": 108,
    "combined": 236,
}


class PneumoSenseMLP(nn.Module):
    def __init__(
        self,
        input_dimensions: int,
        hidden_dimensions: int | tuple[int, int] | list[int] | None = None,
        dropout_probability: float = 0.40,
    ) -> None:
        super().__init__()
        if input_dimensions not in FEATURE_DIMENSIONS.values():
            raise ValueError(f"Unsupported MLP input dimension: {input_dimensions}")
        if hidden_dimensions is None:
            hidden_dimensions = (64, 32)
        if isinstance(hidden_dimensions, int):
            hidden_dimensions = (hidden_dimensions, hidden_dimensions)
        if len(hidden_dimensions) != 2 or any(size <= 0 for size in hidden_dimensions):
            raise ValueError("Hidden dimensions must contain two positive sizes")

        first_hidden, second_hidden = hidden_dimensions
        layers: list[nn.Module] = [
            nn.Linear(input_dimensions, first_hidden),
            nn.ReLU(),
            nn.Dropout(dropout_probability),
            nn.Linear(first_hidden, second_hidden),
            nn.ReLU(),
            nn.Dropout(dropout_probability),
            nn.Linear(second_hidden, 1),
            nn.Sigmoid(),
        ]
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)