from __future__ import annotations

import torch


def coral_loss(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """CORAL loss aligning second-order feature statistics across domains."""
    if source.size(0) < 2 or target.size(0) < 2:
        return torch.zeros((), device=source.device)
    source = source - source.mean(dim=0, keepdim=True)
    target = target - target.mean(dim=0, keepdim=True)
    source_cov = source.T @ source / (source.size(0) - 1)
    target_cov = target.T @ target / (target.size(0) - 1)
    return (source_cov - target_cov).pow(2).mean()
