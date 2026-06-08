from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from config import ensure_dirs, load_config, resolve_deepship_root
from data.preprocessing import label_from_path, preprocess_recording, wav_files
from data.splits import assign_recording_splits, assign_source_target_domains
from utils import set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["seed"])
    ensure_dirs(config)
    root = resolve_deepship_root(config)
    files = wav_files(root)
    if not files:
        raise FileNotFoundError(f"No audio files found under {root}")

    split_map = assign_recording_splits(
        files,
        config["seed"],
        config["splits"]["train_fraction"],
        config["splits"]["val_fraction"],
    )
    domain_map = assign_source_target_domains(files, config["seed"], config["splits"]["source_fraction"])
    feature_dir = Path(config["paths"]["feature_dir"])
    rows = []
    for idx, path in enumerate(tqdm(files, desc="preprocess DeepShip")):
        label_raw = path.parent.name
        label_mapped = label_from_path(path, config["labels"]["mapping"])
        rows.extend(
            preprocess_recording(
                path,
                feature_dir,
                config,
                idx,
                label_raw,
                label_mapped,
                split_map[path],
                domain_map[path],
            )
        )

    index = pd.DataFrame(rows)
    index.to_csv(config["paths"]["index_csv"], index=False)
    print(f"Wrote {len(index)} windows from {len(files)} recordings to {config['paths']['index_csv']}")


if __name__ == "__main__":
    main()
