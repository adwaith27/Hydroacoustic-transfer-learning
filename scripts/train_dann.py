from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import ensure_dirs, load_config
from data.datasets import SpectrogramDataset, class_count
from models.cnn import CNNClassifier
from training.losses import coral_loss
from training.loops import train_classifier
from utils import get_device, set_seed, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    set_seed(config["seed"])
    ensure_dirs(config)
    source_ds = SpectrogramDataset(config["paths"]["index_csv"], split="train", domain="source_deepship")
    target_ds = SpectrogramDataset(config["paths"]["index_csv"], split="train", domain="target_simulated")
    target_loader = iter(DataLoader(target_ds, batch_size=config["training"]["batch_size"], shuffle=True))

    def alignment_loss(model: CNNClassifier, x: torch.Tensor, _y: torch.Tensor) -> torch.Tensor:
        nonlocal target_loader
        try:
            xt, _ = next(target_loader)
        except StopIteration:
            target_loader = iter(DataLoader(target_ds, batch_size=config["training"]["batch_size"], shuffle=True))
            xt, _ = next(target_loader)
        return config["training"]["coral_weight"] * coral_loss(model.embeddings(x), model.embeddings(xt.to(x.device)))

    model = CNNClassifier(class_count(config["paths"]["index_csv"]), config["training"]["embedding_dim"], config["training"]["dropout"])
    history = train_classifier(
        model,
        DataLoader(source_ds, batch_size=config["training"]["batch_size"], shuffle=True),
        None,
        get_device(config["device"]),
        config["training"]["epochs"],
        config["training"]["learning_rate"],
        config["training"]["weight_decay"],
        Path(config["paths"]["models_dir"]) / "coral_adapted_cnn.pt",
        extra_loss=alignment_loss,
    )
    write_json(Path(config["paths"]["metrics_dir"]) / "coral_training.json", history)


if __name__ == "__main__":
    main()
