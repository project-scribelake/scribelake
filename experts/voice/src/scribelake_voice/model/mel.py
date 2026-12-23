"""Log-mel spectrogram frontend: turns raw audio into the image the encoder reads."""

import numpy as np
import torch
import torch.nn.functional as F

SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
CHUNK_LENGTH = 30
N_SAMPLES = CHUNK_LENGTH * SAMPLE_RATE  # 480000
N_FRAMES = N_SAMPLES // HOP_LENGTH  # 3000


def pad_or_trim(array, length: int = N_SAMPLES):
    """Force the last axis to exactly `length` samples (zero-pad or cut).

    Whisper's encoder always sees a fixed 30 s window, so every clip must be
    padded with silence or trimmed to that size first.
    """
    if array.shape[-1] > length:
        return array[..., :length]
    pad = length - array.shape[-1]
    if pad == 0:
        return array
    if isinstance(array, torch.Tensor):
        return F.pad(array, (0, pad))
    widths = [(0, 0)] * array.ndim
    widths[-1] = (0, pad)
    return np.pad(array, widths)


def _hz_to_mel(f):
    """Slaney mel scale: linear below 1 kHz, logarithmic above (like human hearing)."""
    f = np.asarray(f, dtype=np.float64)
    f_sp = 200.0 / 3
    mels = f / f_sp
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, mels)


def _mel_to_hz(m):
    """Inverse of `_hz_to_mel`."""
    m = np.asarray(m, dtype=np.float64)
    f_sp = 200.0 / 3
    freqs = f_sp * m
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), freqs)


def mel_filters(n_mels: int = 80) -> torch.Tensor:
    """Build the [n_mels, 201] matrix that squeezes FFT bins into mel bands.

    Each row is a triangle on the mel scale (narrow at low pitch, wide at high),
    mimicking how ears resolve pitch. Slaney normalisation divides each triangle
    by its width so every band carries comparable energy.
    """
    n_bins = N_FFT // 2 + 1
    fft_freqs = np.linspace(0, SAMPLE_RATE / 2, n_bins)
    # n_mels triangles need n_mels + 2 edge points, evenly spaced in mel.
    mel_pts = np.linspace(_hz_to_mel(0.0), _hz_to_mel(SAMPLE_RATE / 2), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    fdiff = np.diff(hz_pts)
    ramps = hz_pts[:, None] - fft_freqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0, np.minimum(lower, upper))
    weights *= (2.0 / (hz_pts[2 : n_mels + 2] - hz_pts[:n_mels]))[:, None]
    return torch.from_numpy(weights.astype(np.float32))


def log_mel_spectrogram(audio, n_mels: int = 80, padding: int = 0) -> torch.Tensor:
    """Convert a mono 16 kHz waveform into a [n_mels, frames] log-mel image.

    STFT shows which frequencies are present over time; the mel filters compress
    them to ear-like bands; the log mimics loudness perception; clamping to
    values more than 8 (log10 units, i.e. a factor of 1e8 in power) below the
    peak, then rescaling, keeps values in a small, stable range
    for the neural network.
    """
    if not isinstance(audio, torch.Tensor):
        audio = torch.from_numpy(np.asarray(audio, dtype=np.float32))
    if padding > 0:
        audio = F.pad(audio, (0, padding))
    window = torch.hann_window(N_FFT, device=audio.device)
    stft = torch.stft(audio, N_FFT, HOP_LENGTH, window=window, center=True, return_complex=True)
    power = stft[..., :-1].abs() ** 2  # drop the last frame, as Whisper does
    mel = mel_filters(n_mels).to(audio.device) @ power
    log_spec = torch.clamp(mel, min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    return (log_spec + 4.0) / 4.0
