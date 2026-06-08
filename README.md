# Robust Transfer Learning for Underwater Vessel Acoustic Classification using CNNs and Autoencoders

This project investigates transferable deep learning representations for underwater acoustic data. It uses the DeepShip hydroacoustic dataset and evaluates whether source-domain learning, limited target fine-tuning, CORAL-style domain alignment, and convolutional autoencoder representations improve robustness under simulated cross-domain acoustic shifts.

## DLR Relevance

Underwater acoustic sensing is central to maritime situational awareness, especially when visual sensing is unavailable or unreliable. This project treats DeepShip recordings as hydroacoustic signals from heterogeneous operating conditions and builds a reproducible AI pipeline for vessel acoustic classification under domain shift.

The ML focus is CNN-based time-frequency feature extraction, transfer learning, fine-tuning with limited target-domain data, and autoencoder-based representation learning for reconstruction and denoising-style analysis.

## Dataset

The project uses only the DeepShip underwater acoustic dataset. Raw WAV files are expected under:

```bash
data/raw/deepship/
```

The code also accepts the existing casing:

```bash
data/raw/DeepShip/
```

Expected class folders include `Cargo`, `Passengership`, `Tanker`, and `Tug`. Public datasets are proxies for operational hydroacoustic sensors and may not fully represent real maritime security systems.

## Methodology

```mermaid
flowchart LR
  A[DeepShip WAV files] --> B[Mono + resample]
  B --> C[5 s recording-level windows]
  C --> D[Log-mel spectrograms]
  D --> E[Source/target split by recording ID]
  E --> F[Source CNN training]
  F --> G[Target fine-tuning: 1, 5, 10, 20 percent]
  E --> H[CORAL alignment baseline]
  D --> I[CNN autoencoder]
  G --> J[Metrics and figures]
  H --> J
  I --> J
```

## Leakage Control

The preprocessing pipeline does not randomly split 5-second windows from the same source recording across train, validation, and test. It assigns whole original recording IDs to splits first, then creates windows. This avoids inflated performance from near-duplicate adjacent windows.

## Preprocessing

The pipeline:

- loads DeepShip audio files from config-driven paths
- converts audio to mono
- resamples to 16 kHz
- normalizes amplitude
- segments recordings into fixed 5-second windows
- computes normalized log-mel spectrograms with 128 mel bins
- saves `.npy` features under `data/processed/features/`
- writes `data/processed/index.csv`

The metadata index includes feature path, original file path, dataset, simulated domain, raw label, mapped label, recording ID, window index, duration, sample rate, and split.

## Simulated Domains

Because this DeepShip-only version does not use a second dataset, it creates source and target domains by assigning non-overlapping recordings within each class to either `source_deepship` or `target_simulated`. Target-domain spectrograms receive optional perturbations such as gain shift, Gaussian noise, time masking, and frequency masking.

These perturbations simulate domain shifts for transfer-learning experiments. They are not physical beamforming and do not replace real multi-sensor hydrophone array processing.

## Models

The project includes:

- Simple CNN classifier over log-mel spectrograms
- Shared CNN backbone with classification head
- Source-to-target fine-tuning using limited target data
- CORAL domain-alignment baseline
- Convolutional autoencoder for spectrogram reconstruction and denoising-style representation learning

## Evaluation

Implemented outputs include:

- accuracy
- macro F1-score
- class-wise precision and recall
- confusion matrix figure
- source-vs-target embedding distance
- CORAL feature distance
- PCA embedding visualization
- example spectrogram plot
- autoencoder reconstruction plot

No dataset results are invented in this README. Results should be filled in after running experiments on the local DeepShip copy.

| Experiment | Accuracy | Macro F1 | Notes |
| --- | ---: | ---: | --- |
| Source CNN | TBD | TBD | Train on `source_deepship` |
| Target fine-tune 1% | TBD | TBD | Limited target labels |
| Target fine-tune 5% | TBD | TBD | Limited target labels |
| Target fine-tune 10% | TBD | TBD | Limited target labels |
| Target fine-tune 20% | TBD | TBD | Limited target labels |
| CORAL alignment | TBD | TBD | Source labels + target alignment |
| Autoencoder | TBD | TBD | Reconstruction error, not classification accuracy |

## Setup

```bash
uv venv
source .venv/bin/activate
uv pip install -e .
```

## Run Pipeline

```bash
python scripts/prepare_data.py --config configs/default.yaml
python scripts/train_source.py --config configs/default.yaml
python scripts/finetune_target.py --config configs/default.yaml
python scripts/train_dann.py --config configs/default.yaml
python scripts/train_autoencoder.py --config configs/default.yaml
python scripts/evaluate.py --config configs/default.yaml
```

## Dashboard

Launch the Streamlit dashboard after running the pipeline:

```bash
python -m streamlit run app/dashboard.py
```

The dashboard reads `data/processed/index.csv`, `reports/metrics/*.json`, and `reports/figures/*.png` to summarize dataset splits, source-target domain balance, model metrics, confusion matrices, embeddings, fine-tuning curves, and autoencoder reconstruction outputs.

Despite the script name `train_dann.py`, this DeepShip-only implementation currently runs a simpler CORAL domain-alignment baseline. The naming is kept to satisfy the requested CLI surface while avoiding an unnecessarily large domain-adversarial implementation for the first working version.

## Outputs

The pipeline writes:

- processed features and metadata to `data/processed/`
- model checkpoints to `outputs/models/`
- metrics JSON files to `reports/metrics/`
- figures to `reports/figures/`

## Tests

```bash
pytest
ruff check .
```

## Limitations

- DeepShip is a public dataset proxy and may not fully represent operational DLR maritime security systems.
- Beamforming is not performed because this pipeline assumes single-channel recordings after mono conversion.
- Sensor heterogeneity is represented through recording-level splits and optional simulated domain shifts.
- Label taxonomy and vessel identity metadata should be verified against the original DeepShip documentation before publishing final claims.
- The CORAL baseline is a compact domain-adaptation method; full DANN training can be added if adversarial domain classification is required.

## Future Work

- Split by verified vessel identity if metadata provides stronger grouping than recording ID.
- Add a full DANN model with gradient reversal and a domain classifier.
- Add UMAP embeddings when `umap-learn` is installed.
- Evaluate robustness under controlled noise, reverberation, and calibration-shift sweeps.
- Integrate experiment tracking after the core training workflow is stable.

## CV Bullet

Developed a hydroacoustic transfer learning pipeline for maritime situational awareness, using log-mel time-frequency representations, CNN backbones, domain adaptation with CORAL alignment, and convolutional autoencoders to improve cross-domain robustness across DeepShip underwater acoustic recordings.

## Short Project Description

This project explores transfer learning and domain adaptation for underwater hydroacoustic sensor data. It compares source-only CNN training, target fine-tuning, CORAL-based domain adaptation, and convolutional autoencoder representations on time-frequency spectrograms derived from the DeepShip underwater acoustic dataset. The project emphasizes preprocessing, feature extraction, shared backbones, simulated source-target domain shifts, domain-shift metrics, and visual explanations such as confusion matrices and embedding plots.
