from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from config import ensure_dirs, load_config
from data.datasets import SpectrogramDataset, class_count
from models.cnn import CNNClassifier
from training.loops import train_classifier
from utils import get_device, set_seed, write_json


def subset_fraction(dataset: SpectrogramDataset, fraction: float) -> Subset:
    frame = dataset.frame
    selected = []
    for _, group in frame.groupby("label_mapped"):
        count = max(1, int(round(len(group) * fraction)))
        selected.extend(group.index[:count].tolist())
    return Subset(dataset, selected)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    set_seed(config["seed"])
    ensure_dirs(config)
    device = get_device(config["device"])
    full_target = SpectrogramDataset(config["paths"]["index_csv"], split="train", domain="target_simulated")
    val_ds = SpectrogramDataset(config["paths"]["index_csv"], split="val", domain="target_simulated")
    num_classes = class_count(config["paths"]["index_csv"])
    results = {}
    checkpoint = Path(config["paths"]["models_dir"]) / "source_cnn.pt"
    for fraction in config["splits"]["target_fractions"]:
        model = CNNClassifier(num_classes, config["training"]["embedding_dim"], config["training"]["dropout"])
        if checkpoint.exists():
            model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=False)
        for param in model.backbone.parameters():
            param.requires_grad = False
        ds = subset_fraction(full_target, float(fraction))
        history = train_classifier(
            model,
            DataLoader(ds, batch_size=config["training"]["batch_size"], shuffle=True),
            DataLoader(val_ds, batch_size=config["training"]["batch_size"], shuffle=False),
            device,
            config["training"]["epochs"],
            config["training"]["learning_rate"],
            config["training"]["weight_decay"],
            Path(config["paths"]["models_dir"]) / f"finetune_target_{fraction:.2f}.pt",
        )
        results[str(fraction)] = history | {"target_samples": len(ds)}
    write_json(Path(config["paths"]["metrics_dir"]) / "finetune_training.json", results)


if __name__ == "__main__":
    main()
