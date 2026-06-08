from __future__ import annotations

import torch

from models.autoencoder import ConvAutoencoder
from models.cnn import CNNClassifier


def test_cnn_classifier_shape() -> None:
    model = CNNClassifier(num_classes=4)
    logits = model(torch.randn(2, 1, 128, 313))
    assert logits.shape == (2, 4)


def test_autoencoder_shape() -> None:
    model = ConvAutoencoder()
    x = torch.randn(2, 1, 128, 313)
    y = model(x)
    assert y.shape == x.shape
