from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class SpectrogramDataset(Dataset):
    """Dataset for saved DeepShip log-mel spectrogram feature arrays."""

    def __init__(self, index_csv: str | Path, split: str | None = None, domain: str | None = None):
        frame = pd.read_csv(index_csv)
        if split is not None:
            frame = frame[frame["split"] == split]
        if domain is not None:
            frame = frame[frame["domain"] == domain]
        self.frame = frame.reset_index(drop=True)
        labels = sorted(pd.read_csv(index_csv)["label_mapped"].unique())
        self.label_to_idx = {label: idx for idx, label in enumerate(labels)}
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.frame.iloc[idx]
        spec = np.load(row["feature_path"]).astype(np.float32)
        tensor = torch.from_numpy(spec).unsqueeze(0)
        label = torch.tensor(self.label_to_idx[row["label_mapped"]], dtype=torch.long)
        return tensor, label


def class_count(index_csv: str | Path) -> int:
    return int(pd.read_csv(index_csv)["label_mapped"].nunique())
