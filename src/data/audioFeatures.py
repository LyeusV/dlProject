"""Shared OpenMIC waveform to log-Mel conversion."""

from functools import lru_cache
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, windows

SAMPLE_RATE = 22050
FRAME = 1024
HOP = 441
BANDS = 64
TARGET_CLASSES = ("guitar", "piano", "violin", "voice")


@lru_cache
def mel_filters():
    mel_max = 2595 * np.log10(1 + SAMPLE_RATE / 1400)
    edges = 700 * (10 ** (np.linspace(0, mel_max, BANDS + 2) / 2595) - 1)
    frequencies = np.fft.rfftfreq(FRAME, 1 / SAMPLE_RATE)
    lower, center, upper = (part[:, None] for part in (edges[:-2], edges[1:-1], edges[2:]))
    return np.maximum(0, np.minimum((frequencies - lower) / (center - lower),
                                    (upper - frequencies) / (upper - center)))


def log_mel(path):
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    divisor = gcd(rate, SAMPLE_RATE)
    mono = resample_poly(mono, SAMPLE_RATE // divisor, rate // divisor)
    frames = np.lib.stride_tricks.sliding_window_view(mono, FRAME)[::HOP]
    spectrum = np.fft.rfft(frames * windows.hann(FRAME, sym=False))
    power = np.abs(spectrum) ** 2 @ mel_filters().T
    return (10 * np.log10(np.maximum(power, 1e-10))).astype("float32")
