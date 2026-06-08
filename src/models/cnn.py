from __future__ import annotations

import torch
from torch import nn


class CNNBackbone(nn.Module):
    """Compact 2D CNN backbone for hydroacoustic log-mel spectrograms."""

    def __init__(self, embedding_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.features = nn.Sequential(
            self._block(1, 16, dropout),
            self._block(16, 32, dropout),
            self._block(32, 64, dropout),
            self._block(64, 96, dropout),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.projection = nn.Linear(96, embedding_dim)

    @staticmethod
    def _block(in_channels: int, out_channels: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.projection(x)


class CNNClassifier(nn.Module):
    """Shared CNN backbone with a vessel-classification head."""

    def __init__(self, num_classes: int, embedding_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.backbone = CNNBackbone(embedding_dim=embedding_dim, dropout=dropout)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.backbone(x))

    def embeddings(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
