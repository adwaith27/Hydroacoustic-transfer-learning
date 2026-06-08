from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

try:
    import torchaudio
except Exception:  # pragma: no cover
    torchaudio = None

import librosa

from features.augmentations import simulated_target_shift
from features.spectrograms import log_mel_spectrogram


def load_audio(path: str | Path, target_sample_rate: int) -> tuple[np.ndarray, int]:
    """Load audio, convert to mono, resample, and amplitude-normalize."""
    path = Path(path)
    if torchaudio is not None:
        try:
            waveform, sample_rate = torchaudio.load(str(path))
            waveform = waveform.mean(dim=0).numpy()
            if sample_rate != target_sample_rate:
                waveform = librosa.resample(
                    waveform.astype(np.float32), orig_sr=sample_rate, target_sr=target_sample_rate
                )
        except Exception:
            waveform, sample_rate = librosa.load(path, sr=target_sample_rate, mono=True)
    else:
        waveform, sample_rate = librosa.load(path, sr=target_sample_rate, mono=True)
    waveform = waveform.astype(np.float32)
    peak = float(np.max(np.abs(waveform)) + 1e-9)
    waveform = waveform / peak
    return waveform, target_sample_rate


def fixed_windows(
    audio: np.ndarray,
    sample_rate: int,
    window_seconds: float,
    max_windows: int | None = None,
) -> list[np.ndarray]:
    """Split waveform into fixed windows without crossing recording split boundaries."""
    window_size = int(sample_rate * window_seconds)
    if len(audio) < window_size:
        padded = np.zeros(window_size, dtype=np.float32)
        padded[: len(audio)] = audio
        return [padded]
    starts = range(0, len(audio) - window_size + 1, window_size)
    windows = [audio[start : start + window_size].astype(np.float32) for start in starts]
    return windows[:max_windows] if max_windows else windows


def wav_files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.suffix.lower() in {".wav", ".flac", ".mp3"})


def label_from_path(path: Path, mapping: dict[str, str]) -> str:
    raw = path.parent.name
    return mapping.get(raw, raw.lower())


def preprocess_recording(
    path: Path,
    feature_dir: Path,
    config: dict[str, Any],
    dataset_index: int,
    label_raw: str,
    label_mapped: str,
    split: str,
    domain: str,
) -> list[dict[str, Any]]:
    audio_cfg = config["audio"]
    audio, sample_rate = load_audio(path, audio_cfg["sample_rate"])
    windows = fixed_windows(
        audio,
        sample_rate,
        audio_cfg["window_seconds"],
        audio_cfg.get("max_windows_per_recording"),
    )
    rows: list[dict[str, Any]] = []
    for window_idx, window in enumerate(windows):
        spec = log_mel_spectrogram(
            window,
            sample_rate=sample_rate,
            n_fft=audio_cfg["n_fft"],
            hop_length=audio_cfg["hop_length"],
            n_mels=audio_cfg["n_mels"],
            f_min=audio_cfg["f_min"],
            f_max=audio_cfg["f_max"],
            normalize=audio_cfg["normalize_spectrogram"],
        )
        if domain == "target_simulated":
            spec = simulated_target_shift(spec)
        feature_name = f"{dataset_index:05d}_{window_idx:04d}_{domain}.npy"
        feature_path = feature_dir / feature_name
        np.save(feature_path, spec.astype(np.float32))
        rows.append(
            {
                "feature_path": str(feature_path),
                "source_filepath": str(path),
                "dataset": "deepship",
                "domain": domain,
                "label_raw": label_raw,
                "label_mapped": label_mapped,
                "recording_id": f"{path.parent.name}/{path.stem}",
                "window_index": window_idx,
                "duration_sec": len(window) / sample_rate,
                "sample_rate": sample_rate,
                "split": split,
            }
        )
    return rows
