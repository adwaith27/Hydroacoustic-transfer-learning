from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA


def plot_confusion_matrix(matrix: list[list[int]], labels: list[str], path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels=labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, str(value), ha="center", va="center", color="black")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_spectrogram(spec: np.ndarray, path: str | Path, title: str = "Log-mel spectrogram") -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    image = ax.imshow(spec, aspect="auto", origin="lower", cmap="magma")
    ax.set_title(title)
    ax.set_xlabel("Frame")
    ax.set_ylabel("Mel bin")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_embeddings(embeddings: np.ndarray, labels: np.ndarray, path: str | Path) -> None:
    if embeddings.shape[0] < 2:
        return
    reduced = PCA(n_components=2).fit_transform(embeddings)
    fig, ax = plt.subplots(figsize=(6, 5))
    scatter = ax.scatter(reduced[:, 0], reduced[:, 1], c=labels, cmap="tab10", s=16, alpha=0.8)
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.legend(*scatter.legend_elements(), title="Class", loc="best")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_reconstruction(original: np.ndarray, reconstructed: np.ndarray, path: str | Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    error = np.abs(original - reconstructed)
    for ax, data, title in zip(axes, [original, reconstructed, error], ["Original", "Reconstruction", "Abs error"]):
        ax.imshow(data, aspect="auto", origin="lower", cmap="magma")
        ax.set_title(title)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
