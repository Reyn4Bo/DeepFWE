import torch
import torch.nn as nn


class FWEANN(nn.Module):
    """
    ANN baseline from Molina-Romero et al.
    4-layer FCN: input -> Nb/2 -> Nb/4 -> 1
    """
    def __init__(self, input_size=96, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, input_size // 2),
            nn.BatchNorm1d(input_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(input_size // 2, input_size // 4),
            nn.BatchNorm1d(input_size // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(input_size // 4, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        """x: (B, Nb) raw DWI signals."""
        return self.net(x).squeeze(-1)


class DeepSHORE(nn.Module):
    """
    SHORE-based baseline. Uses SHORE coefficients as input features.
    4-layer FCN: 50 -> 100 -> 50 -> 1
    """
    def __init__(self, input_size=50, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 100),
            nn.BatchNorm1d(100),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(100, 50),
            nn.BatchNorm1d(50),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(50, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        """x: (B, 50) SHORE coefficients."""
        return self.net(x).squeeze(-1)
