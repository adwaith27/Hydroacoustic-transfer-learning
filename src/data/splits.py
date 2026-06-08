from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np


def assign_recording_splits(
    files: list[Path],
    seed: int,
    train_fraction: float,
    val_fraction: float,
) -> dict[Path, str]:
    """Assign whole recordings to splits to prevent window-level leakage."""
    rng = np.random.default_rng(seed)
    by_label: dict[str, list[Path]] = defaultdict(list)
    for path in files:
        by_label[path.parent.name].append(path)

    split_map: dict[Path, str] = {}
    for label_files in by_label.values():
        shuffled = list(label_files)
        rng.shuffle(shuffled)
        n = len(shuffled)
        if n >= 3:
            test_count = max(1, n - int(round(n * (train_fraction + val_fraction))))
            val_count = max(1, int(round(n * val_fraction)))
            train_count = max(1, n - val_count - test_count)
        elif n == 2:
            train_count, val_count = 1, 1
        else:
            train_count, val_count = 1, 0
        train_end = train_count
        val_end = train_count + val_count
        for idx, path in enumerate(shuffled):
            if idx < train_end:
                split = "train"
            elif idx < val_end:
                split = "val"
            else:
                split = "test"
            split_map[path] = split
    return split_map


def assign_source_target_domains(files: list[Path], seed: int, source_fraction: float) -> dict[Path, str]:
    """Create non-overlapping DeepShip source/target domains by recording group."""
    rng = np.random.default_rng(seed + 101)
    by_label: dict[str, list[Path]] = defaultdict(list)
    for path in files:
        by_label[path.parent.name].append(path)

    domains: dict[Path, str] = {}
    for label_files in by_label.values():
        shuffled = list(label_files)
        rng.shuffle(shuffled)
        source_count = max(1, int(round(len(shuffled) * source_fraction)))
        for idx, path in enumerate(shuffled):
            domains[path] = "source_deepship" if idx < source_count else "target_simulated"
    return domains
