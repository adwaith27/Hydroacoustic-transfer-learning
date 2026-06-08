from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import ensure_dirs, load_config
from data.datasets import SpectrogramDataset
from evaluation.plots import plot_reconstruction
from models.autoencoder import ConvAutoencoder
from training.loops import train_autoencoder
from utils import get_device, set_seed, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    set_seed(config["seed"])
    ensure_dirs(config)
    device = get_device(config["device"])
    ds = SpectrogramDataset(config["paths"]["index_csv"], split="train")
    model = ConvAutoencoder()
    history = train_autoencoder(
        model,
        DataLoader(ds, batch_size=config["training"]["batch_size"], shuffle=True),
        device,
        config["training"]["epochs"],
        config["training"]["learning_rate"],
        Path(config["paths"]["models_dir"]) / "autoencoder.pt",
    )
    write_json(Path(config["paths"]["metrics_dir"]) / "autoencoder_training.json", history)
    x, _ = ds[0]
    model.eval()
    with torch.no_grad():
        recon = model(x.unsqueeze(0).to(device)).cpu().squeeze().numpy()
    plot_reconstruction(np.squeeze(x.numpy()), recon, Path(config["paths"]["figures_dir"]) / "autoencoder_reconstruction.png")


if __name__ == "__main__":
    main()
