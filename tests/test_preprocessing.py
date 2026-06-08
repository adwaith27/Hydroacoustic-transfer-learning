from __future__ import annotations

import numpy as np

from data.preprocessing import fixed_windows
from features.spectrograms import log_mel_spectrogram


def test_fixed_windows_pads_short_audio() -> None:
    windows = fixed_windows(np.ones(100, dtype=np.float32), sample_rate=100, window_seconds=2)
    assert len(windows) == 1
    assert windows[0].shape == (200,)


def test_log_mel_shape() -> None:
    audio = np.random.default_rng(0).normal(0, 0.1, 16000).astype(np.float32)
    spec = log_mel_spectrogram(audio, sample_rate=16000, n_mels=64)
    assert spec.shape[0] == 64
    assert np.isfinite(spec).all()
