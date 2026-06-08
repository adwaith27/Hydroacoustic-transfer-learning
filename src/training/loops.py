from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm


def train_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    checkpoint_path: str | Path,
    extra_loss: Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, float]:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    model.to(device)
    history: dict[str, float] = {}
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"epoch {epoch + 1}/{epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            if extra_loss is not None:
                loss = loss + extra_loss(model, x, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * x.size(0)
        history["train_loss"] = total_loss / max(1, len(train_loader.dataset))
        if val_loader is not None and len(val_loader.dataset):
            history["val_loss"] = evaluate_loss(model, val_loader, device, criterion)
    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)
    return history


def evaluate_loss(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
) -> float:
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            total += float(criterion(model(x), y).item()) * x.size(0)
    return total / max(1, len(loader.dataset))


def train_autoencoder(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    checkpoint_path: str | Path,
) -> dict[str, float]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    model.to(device)
    history = {}
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for x, _ in tqdm(train_loader, desc=f"autoencoder {epoch + 1}/{epochs}", leave=False):
            x = x.to(device)
            noisy = x + torch.randn_like(x) * 0.03
            optimizer.zero_grad()
            loss = criterion(model(noisy), x)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * x.size(0)
        history["train_reconstruction_loss"] = total / max(1, len(train_loader.dataset))
    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)
    return history
