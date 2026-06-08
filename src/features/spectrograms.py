from __future__ import annotations

import numpy as np
import torch


def _mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float,
    f_max: float,
) -> torch.Tensor:
    def hz_to_mel(freq: torch.Tensor) -> torch.Tensor:
        return 2595.0 * torch.log10(1.0 + freq / 700.0)

    def mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mels = torch.linspace(hz_to_mel(torch.tensor(f_min)), hz_to_mel(torch.tensor(f_max)), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = torch.floor((n_fft + 1) * hz / sample_rate).long().clamp(0, n_fft // 2)
    fb = torch.zeros(n_mels, n_fft // 2 + 1)
    for mel_idx in range(n_mels):
        left, center, right = bins[mel_idx : mel_idx + 3]
        if center > left:
            fb[mel_idx, left:center] = torch.linspace(0, 1, center - left)
        if right > center:
            fb[mel_idx, center:right] = torch.linspace(1, 0, right - center)
    return fb


def log_mel_spectrogram(
    audio: np.ndarray,
    sample_rate: int,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 128,
    f_min: float = 20.0,
    f_max: float | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """Convert mono waveform samples into a normalized log-mel spectrogram."""
    f_max = f_max or sample_rate / 2
    waveform = torch.as_tensor(audio, dtype=torch.float32)
    window = torch.hann_window(n_fft)
    spec = torch.stft(
        waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        return_complex=True,
    ).abs().pow(2)
    mel_fb = _mel_filterbank(sample_rate, n_fft, n_mels, f_min, f_max)
    mel = mel_fb @ spec
    log_mel = torch.log1p(mel)
    if normalize:
        log_mel = (log_mel - log_mel.mean()) / (log_mel.std().clamp_min(1e-6))
    return log_mel.numpy().astype(np.float32)
