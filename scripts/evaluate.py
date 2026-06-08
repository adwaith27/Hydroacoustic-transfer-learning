from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import ensure_dirs, load_config
from data.datasets import SpectrogramDataset, class_count
from evaluation.domain_shift import centroid_distance, collect_embeddings, coral_distance
from evaluation.metrics import classification_metrics, predict
from evaluation.plots import plot_confusion_matrix, plot_embeddings, plot_spectrogram
from models.cnn import CNNClassifier
from utils import get_device, set_seed, write_json


def evaluate_checkpoint(config: dict, checkpoint_name: str, output_stem: str) -> dict:
    device = get_device(config["device"])
    test_ds = SpectrogramDataset(config["paths"]["index_csv"], split="test")
    loader = DataLoader(test_ds, batch_size=config["training"]["batch_size"], shuffle=False)
    model = CNNClassifier(class_count(config["paths"]["index_csv"]), config["training"]["embedding_dim"], config["training"]["dropout"])
    checkpoint = Path(config["paths"]["models_dir"]) / checkpoint_name
    if checkpoint.exists():
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=False)
    model.to(device)
    labels = [test_ds.idx_to_label[i] for i in range(len(test_ds.idx_to_label))]
    y_true, y_pred = predict(model, loader, device)
    metrics = classification_metrics(y_true, y_pred, labels)
    plot_confusion_matrix(metrics["confusion_matrix"], labels, Path(config["paths"]["figures_dir"]) / f"{output_stem}_confusion.png")
    embeddings, emb_labels = collect_embeddings(model, loader, device)
    plot_embeddings(embeddings, emb_labels, Path(config["paths"]["figures_dir"]) / f"{output_stem}_embeddings.png")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    set_seed(config["seed"])
    ensure_dirs(config)
    metrics = {
        "source_cnn": evaluate_checkpoint(config, "source_cnn.pt", "source_cnn"),
    }
    source = SpectrogramDataset(config["paths"]["index_csv"], split="test", domain="source_deepship")
    target = SpectrogramDataset(config["paths"]["index_csv"], split="test", domain="target_simulated")
    if len(source) and len(target):
        model = CNNClassifier(class_count(config["paths"]["index_csv"]), config["training"]["embedding_dim"], config["training"]["dropout"])
        checkpoint = Path(config["paths"]["models_dir"]) / "source_cnn.pt"
        if checkpoint.exists():
            model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=False)
        device = get_device(config["device"])
        model.to(device)
        source_emb, _ = collect_embeddings(model, DataLoader(source, batch_size=config["training"]["batch_size"]), device)
        target_emb, _ = collect_embeddings(model, DataLoader(target, batch_size=config["training"]["batch_size"]), device)
        metrics["domain_shift"] = {
            "embedding_centroid_distance": centroid_distance(source_emb, target_emb),
            "coral_distance": coral_distance(source_emb, target_emb),
        }
    first = SpectrogramDataset(config["paths"]["index_csv"])[0][0].squeeze().numpy()
    plot_spectrogram(first, Path(config["paths"]["figures_dir"]) / "example_spectrogram.png")
    write_json(Path(config["paths"]["metrics_dir"]) / "evaluation.json", metrics)
    print(f"Wrote metrics to {Path(config['paths']['metrics_dir']) / 'evaluation.json'}")


if __name__ == "__main__":
    main()
