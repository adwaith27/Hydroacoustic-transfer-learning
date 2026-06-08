from __future__ import annotations

import argparse
from pathlib import Path

from torch.utils.data import DataLoader

from config import ensure_dirs, load_config
from data.datasets import SpectrogramDataset, class_count
from models.cnn import CNNClassifier
from training.loops import train_classifier
from utils import get_device, set_seed, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    set_seed(config["seed"])
    ensure_dirs(config)
    train_ds = SpectrogramDataset(config["paths"]["index_csv"], split="train", domain="source_deepship")
    val_ds = SpectrogramDataset(config["paths"]["index_csv"], split="val", domain="source_deepship")
    loader_kwargs = {"batch_size": config["training"]["batch_size"], "num_workers": config["training"]["num_workers"]}
    model = CNNClassifier(
        num_classes=class_count(config["paths"]["index_csv"]),
        embedding_dim=config["training"]["embedding_dim"],
        dropout=config["training"]["dropout"],
    )
    history = train_classifier(
        model,
        DataLoader(train_ds, shuffle=True, **loader_kwargs),
        DataLoader(val_ds, shuffle=False, **loader_kwargs),
        get_device(config["device"]),
        config["training"]["epochs"],
        config["training"]["learning_rate"],
        config["training"]["weight_decay"],
        Path(config["paths"]["models_dir"]) / "source_cnn.pt",
    )
    write_json(Path(config["paths"]["metrics_dir"]) / "source_training.json", history)


if __name__ == "__main__":
    main()
