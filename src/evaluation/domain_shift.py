from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def collect_embeddings(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    embeddings: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.no_grad():
        for x, y in loader:
            emb = model.embeddings(x.to(device)).cpu().numpy()
            embeddings.append(emb)
            labels.append(y.numpy())
    if not embeddings:
        return np.empty((0, 0)), np.empty((0,))
    return np.concatenate(embeddings), np.concatenate(labels)


def centroid_distance(source: np.ndarray, target: np.ndarray) -> float:
    if len(source) == 0 or len(target) == 0:
        return 0.0
    return float(np.linalg.norm(source.mean(axis=0) - target.mean(axis=0)))


def coral_distance(source: np.ndarray, target: np.ndarray) -> float:
    if len(source) < 2 or len(target) < 2:
        return 0.0
    source_cov = np.cov(source, rowvar=False)
    target_cov = np.cov(target, rowvar=False)
    return float(np.mean((source_cov - target_cov) ** 2))
