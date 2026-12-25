"""Log-mel frontend: turns raw 32 kHz audio into the "sound picture" CNN14 reads.

This is our own copy, written with numpy and torch only, of what the PANNs
authors do with the `torchlibrosa` library. Step by step:

1. Cut the audio into short overlapping slices (1024 samples = 32 ms long,
   one new slice every 320 samples = 10 ms). Each slice is softened at its
   edges with a "hann" window so the cut does not create fake sounds.
2. For each slice, measure how strong every frequency is (a Fourier
   transform). PANNs does this with a 1-D convolution whose filters are
   cosine waves (real part) and sine waves (imaginary part). We do the same,
   because the original checkpoint stores exactly these filters.
3. Power = real^2 + imag^2 (how much energy each frequency has).
4. Squeeze the 513 frequencies into 64 "mel" bands, narrow at low pitch and
   wide at high pitch, the way human ears hear (Slaney mel scale, 50 Hz to
   14 kHz).
5. Take 10 * log10 (decibels), because ears hear loudness on a log scale.

Output shape: (batch, 1, time, 64). Time = samples // 320 + 1, so 1 s of audio
gives 101 frames and 10 s gives 1001 frames.

Checkpoint names (important for loading the original weights):
the PANNs checkpoint stores the frontend as
    spectrogram_extractor.stft.conv_real.weight   (513, 1, 1024)
    spectrogram_extractor.stft.conv_imag.weight   (513, 1, 1024)
    logmel_extractor.melW                         (1024 // 2 + 1, 64) = (513, 64)
So CNN14 must own two attributes with exactly these names:
    self.spectrogram_extractor = Spectrogram()
    self.logmel_extractor = LogMelFilterBank()
`LogMelFrontend` below bundles the two under the same names, so its own
state_dict has exactly those keys and it can be used directly or as a guide.
All frontend weights are frozen (not trained), as in PANNs.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE = 32000
N_FFT = 1024  # slice length in samples (32 ms); also the window length
WINDOW_SIZE = N_FFT
HOP_LENGTH = 320  # step between slices (10 ms)
N_MELS = 64
FMIN = 50.0
FMAX = 14000.0
N_BINS = N_FFT // 2 + 1  # 513 frequencies from 0 Hz to 16 kHz
AMIN = 1e-10  # smallest power allowed before the log, so log never sees 0
REF = 1.0  # 0 dB reference level


def hann_window(n: int = WINDOW_SIZE) -> np.ndarray:
    """Periodic hann window: a smooth bump that is 0 at the edges and 1 in the middle.

    "Periodic" (divide by n, not n - 1) is what librosa/scipy use for FFTs.
    """
    k = np.arange(n, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * k / n)


def stft_filters(n_fft: int = N_FFT) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the cosine (real) and sine (imaginary) convolution filters.

    Filter f is a wave that repeats f times per slice, multiplied by the hann
    window. Sliding it over the audio measures how much of frequency f is
    present. Returns two tensors of shape (513, 1, n_fft), the Conv1d layout.
    """
    n = np.arange(n_fft)
    f = np.arange(n_fft // 2 + 1)
    # (f * n) % n_fft keeps the angle small, so the cos/sin stay precise.
    angle = -2.0 * np.pi * ((f[:, None] * n[None, :]) % n_fft) / n_fft
    win = hann_window(n_fft)[None, :]
    real = np.cos(angle) * win
    imag = np.sin(angle) * win
    to_t = lambda a: torch.from_numpy(a.astype(np.float32))[:, None, :]
    return to_t(real), to_t(imag)


def _hz_to_mel(f):
    """Slaney mel scale: straight line below 1 kHz, logarithmic above."""
    f = np.asarray(f, dtype=np.float64)
    f_sp = 200.0 / 3
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, f / f_sp)


def _mel_to_hz(m):
    """Inverse of `_hz_to_mel`."""
    m = np.asarray(m, dtype=np.float64)
    f_sp = 200.0 / 3
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)


def mel_filters(
    sr: int = SAMPLE_RATE, n_fft: int = N_FFT, n_mels: int = N_MELS, fmin: float = FMIN, fmax: float = FMAX
) -> torch.Tensor:
    """Build the (513, 64) matrix that turns 513 frequencies into 64 mel bands.

    Each band is a triangle on the mel scale between fmin and fmax. Slaney
    normalisation divides each triangle by its width, so wide (high) bands do
    not get more energy just for being wide. Same result as
    `librosa.filters.mel(sr, n_fft, n_mels, fmin, fmax).T`.
    """
    fft_freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    # n_mels triangles need n_mels + 2 corner points, evenly spaced in mel.
    hz_pts = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))
    fdiff = np.diff(hz_pts)
    ramps = hz_pts[:, None] - fft_freqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0, np.minimum(lower, upper))
    weights *= (2.0 / (hz_pts[2 : n_mels + 2] - hz_pts[:n_mels]))[:, None]
    return torch.from_numpy(weights.T.astype(np.float32))


class STFT(nn.Module):
    """Fourier transform as two frozen Conv1d layers (keys conv_real / conv_imag)."""

    def __init__(self, n_fft: int = N_FFT, hop_length: int = HOP_LENGTH):
        super().__init__()
        self.n_fft = n_fft
        self.conv_real = nn.Conv1d(1, n_fft // 2 + 1, n_fft, stride=hop_length, bias=False)
        self.conv_imag = nn.Conv1d(1, n_fft // 2 + 1, n_fft, stride=hop_length, bias=False)
        real, imag = stft_filters(n_fft)
        with torch.no_grad():
            self.conv_real.weight.copy_(real)
            self.conv_imag.weight.copy_(imag)
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(batch, samples) -> real, imag, each (batch, 1, time, 513).

        center=True: pad n_fft/2 samples on both sides by mirroring the audio
        ("reflect"), so slice t is centred on sample t * hop.
        """
        x = F.pad(audio[:, None, :], (self.n_fft // 2, self.n_fft // 2), mode="reflect")
        real = self.conv_real(x)[:, None].transpose(2, 3)
        imag = self.conv_imag(x)[:, None].transpose(2, 3)
        return real, imag


class Spectrogram(nn.Module):
    """Power spectrogram. Holds `stft`, so its keys are stft.conv_real.weight etc."""

    def __init__(self, n_fft: int = N_FFT, hop_length: int = HOP_LENGTH):
        super().__init__()
        self.stft = STFT(n_fft, hop_length)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """(batch, samples) -> power (batch, 1, time, 513) = real^2 + imag^2."""
        real, imag = self.stft(audio)
        return real**2 + imag**2


class LogMelFilterBank(nn.Module):
    """Mel bands + decibels. Holds the frozen parameter `melW` of shape (513, 64)."""

    def __init__(self, n_mels: int = N_MELS):
        super().__init__()
        self.melW = nn.Parameter(mel_filters(n_mels=n_mels), requires_grad=False)

    def forward(self, power: torch.Tensor) -> torch.Tensor:
        """(batch, 1, time, 513) -> (batch, 1, time, 64) in dB.

        10 * log10(max(x, 1e-10)) - 10 * log10(ref). With ref = 1 the second
        part is 0. No top_db cut (PANNs uses top_db=None).
        """
        mel = torch.matmul(power, self.melW)
        db = 10.0 * torch.log10(torch.clamp(mel, min=AMIN))
        return db - 10.0 * np.log10(max(AMIN, REF))


class LogMelFrontend(nn.Module):
    """Raw audio -> log-mel picture, with checkpoint-compatible names.

    state_dict keys: spectrogram_extractor.stft.conv_real.weight,
    spectrogram_extractor.stft.conv_imag.weight, logmel_extractor.melW.
    """

    def __init__(self):
        super().__init__()
        self.spectrogram_extractor = Spectrogram()
        self.logmel_extractor = LogMelFilterBank()

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """(batch, samples) at 32 kHz -> (batch, 1, time, 64)."""
        return self.logmel_extractor(self.spectrogram_extractor(audio))


def log_mel_spectrogram(audio) -> torch.Tensor:
    """Convenience: mono 32 kHz audio (numpy or tensor, 1-D or batch) -> (batch, 1, time, 64)."""
    x = torch.as_tensor(np.asarray(audio, dtype=np.float32) if not isinstance(audio, torch.Tensor) else audio)
    if x.ndim == 1:
        x = x[None]
    with torch.no_grad():
        return LogMelFrontend()(x.float())
