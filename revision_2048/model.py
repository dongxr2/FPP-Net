"""2048-bin fixed-frequency FPP-Net. Inputs are [batch, channels, samples]."""
import numpy as np
import torch
from torch import nn

BINS = 2048
SPECS = {"kaist": (1, 25600, 5120, 10800), "ceitec": (3, 10000, 1710, 6717)}


def spectrum(raw, dataset, *, training_cache=False):
    """Return scaled L only, or [scaled L, scaled residual] for the training cache."""
    channels, fs, length, _ = SPECS[dataset]
    raw = np.asarray(raw)
    if raw.ndim != 3 or raw.shape[1:] != (channels, length) or not np.isfinite(raw).all():
        raise ValueError(f"Expected finite (N, {channels}, {length}) windows")
    x = raw - raw.mean(-1, keepdims=True)
    power = abs(np.fft.rfft(x * np.hanning(length), axis=-1)) ** 2
    source = np.fft.rfftfreq(length, 1 / fs)
    step = fs / (2 * BINS)
    grid = np.linspace(step, fs / 2, BINS)
    psd = np.array([np.interp(grid, source, v) for v in power.reshape(-1, len(source))])
    psd = psd.reshape(len(x), channels, BINS)
    psd /= psd.mean((1, 2), keepdims=True).clip(1e-20)
    log = np.log(psd.clip(1e-8))
    if training_cache:
        from scipy.ndimage import gaussian_filter1d
        residual = log - gaussian_filter1d(log, 50 / step, axis=-1, mode="reflect")
        log = np.concatenate([log, residual], axis=1)
    return np.clip(log / 5, -8, 8).astype("float32")


def training_pair(cache):
    """Build the second view from saved scaled L and residual channels."""
    x, residual = cache.chunk(2, dim=1)
    return x, x - 0.5 * (x - residual - x.mean(-1, keepdim=True))


class FPPNet(nn.Module):
    def __init__(self, dataset):
        super().__init__()
        channels = SPECS[dataset][0]
        self.encoder = nn.Sequential(
            nn.Conv1d(channels, 8, 7, 2, 3), nn.SiLU(),
            nn.Conv1d(8, 16, 5, 2, 2), nn.SiLU(),
            nn.AvgPool1d(8),
        )
        self.head = nn.Sequential(
            nn.Linear(16 * 64, 16), nn.SiLU(), nn.Dropout(0.2), nn.Linear(16, 2)
        )

    def forward(self, x):
        return self.head(self.encoder(x).flatten(1))
