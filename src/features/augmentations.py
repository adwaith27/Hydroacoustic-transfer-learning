from __future__ import annotations

import numpy as np


def add_gaussian_noise(audio: np.ndarray, snr_db: float = 20.0) -> np.ndarray:
    signal_power = float(np.mean(audio**2) + 1e-12)
    noise_power = signal_power / (10 ** (snr_db / 10))
    return audio + np.random.normal(0.0, np.sqrt(noise_power), size=audio.shape).astype(np.float32)


def random_gain(audio: np.ndarray, min_gain: float = 0.7, max_gain: float = 1.3) -> np.ndarray:
    return audio * np.random.uniform(min_gain, max_gain)


def time_mask(spec: np.ndarray, max_width: int = 24) -> np.ndarray:
    out = spec.copy()
    width = np.random.randint(0, max_width + 1)
    if width and spec.shape[1] > width:
        start = np.random.randint(0, spec.shape[1] - width)
        out[:, start : start + width] = out.mean()
    return out


def frequency_mask(spec: np.ndarray, max_width: int = 16) -> np.ndarray:
    out = spec.copy()
    width = np.random.randint(0, max_width + 1)
    if width and spec.shape[0] > width:
        start = np.random.randint(0, spec.shape[0] - width)
        out[start : start + width, :] = out.mean()
    return out


def simulated_target_shift(spec: np.ndarray) -> np.ndarray:
    """Approximate sensor/domain differences for experiments, not beamforming physics."""
    shifted = spec * np.random.uniform(0.85, 1.15)
    shifted = time_mask(shifted, max_width=18)
    shifted = frequency_mask(shifted, max_width=10)
    noise = np.random.normal(0, 0.03, size=shifted.shape).astype(np.float32)
    return (shifted + noise).astype(np.float32)
