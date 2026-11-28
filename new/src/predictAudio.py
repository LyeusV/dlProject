"""Predict instrument presence probabilities for an audio file (MP3, WAV, OGG, FLAC)."""
import argparse
import io
import json
from functools import lru_cache
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly, windows

from audioFeatures import FRAME, HOP, SAMPLE_RATE, mel_filters
from evaluateModels import load_locked


@lru_cache(maxsize=2)
def get_models(width=20):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    networks, identities, locked = load_locked(width, device)
    return ({arch: (model, identities[arch]["classes"]) for arch, model in networks.items()},
            locked["thresholds"], device)


def decode_audio(source):
    if isinstance(source, (bytes, bytearray)):
        samples, rate = sf.read(io.BytesIO(source), dtype="float32", always_2d=True)
    else:
        samples, rate = sf.read(source, dtype="float32", always_2d=True)
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError("Audio is empty or contains nonfinite samples.")
    mono = samples.mean(axis=1)
    if rate != SAMPLE_RATE:
        divisor = gcd(rate, SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // divisor, rate // divisor).astype("float32")
    return mono


def extract_windows_from_mono(mono, window_sec=10.0, hop_sec=5.0):
    duration = len(mono) / SAMPLE_RATE
    win_samples = int(window_sec * SAMPLE_RATE)
    hop_samples = int(hop_sec * SAMPLE_RATE)
    padded = np.pad(mono, (0, max(0, win_samples - len(mono))))
    starts = list(range(0, max(1, len(padded) - win_samples + 1), hop_samples))
    if len(padded) > win_samples and starts[-1] + win_samples < len(padded):
        starts.append(len(padded) - win_samples)
    hann = windows.hann(FRAME, sym=False)
    filters = mel_filters().T
    mel_windows = []
    window_ranges = []
    for st in starts:
        chunk = padded[st : st + win_samples]
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        if len(starts) > 1 and rms < 0.003:
            continue
        frames = np.lib.stride_tricks.sliding_window_view(chunk, FRAME)[::HOP]
        spectrum = np.fft.rfft(frames * hann)
        power = np.abs(spectrum) ** 2 @ filters
        mel_windows.append((10 * np.log10(np.maximum(power, 1e-10))).astype("float32"))
        start_sec = round(st / SAMPLE_RATE, 1)
        end_sec = round(min(duration, (st + win_samples) / SAMPLE_RATE), 1)
        window_ranges.append((start_sec, max(start_sec + 0.1, end_sec)))
    if not mel_windows:
        chunk = padded[:win_samples]
        frames = np.lib.stride_tricks.sliding_window_view(chunk, FRAME)[::HOP]
        spectrum = np.fft.rfft(frames * hann)
        power = np.abs(spectrum) ** 2 @ filters
        mel_windows.append((10 * np.log10(np.maximum(power, 1e-10))).astype("float32"))
        window_ranges.append((0.0, round(min(duration, window_sec), 1)))
    return np.stack(mel_windows), window_ranges, duration


def analyze_audio(source, filename="audio.mp3", width=20):
    return analyze_experiments(source, filename, (width,))[str(width)]


def analyze_experiments(source, filename, widths):
    mono = decode_audio(source)
    windows_mel, window_ranges, duration = extract_windows_from_mono(mono)
    batch = torch.from_numpy(windows_mel)
    return {str(width): predict_windows(filename, width, batch, window_ranges, duration)
            for width in widths}


def predict_windows(filename, width, batch, window_ranges, duration):
    models, thresholds_map, device = get_models(width)
    predictions = {}
    timelines = {}
    with torch.inference_mode():
        for arch, (model, classes) in models.items():
            thresholds = thresholds_map[arch]
            window_probs = np.concatenate([model(chunk.to(device)).sigmoid().cpu().numpy()
                                           for chunk in batch.split(32)])
            song_probs = (
                np.quantile(window_probs, 0.75, axis=0)
                if len(window_probs) > 1
                else window_probs[0]
            )
            arch_pred = {}
            for cls, prob, th in zip(classes, song_probs, thresholds):
                arch_pred[cls] = dict(
                    percent=round(float(prob) * 100, 1),
                    threshold=round(float(th) * 100, 1),
                    present=bool(prob >= th),
                )
            predictions[arch] = arch_pred
            timelines[arch] = [
                dict(
                    start=start_sec,
                    end=end_sec,
                    scores={
                        cls: round(float(window_probs[w_idx, c_idx]) * 100, 1)
                        for c_idx, cls in enumerate(classes)
                    },
                    decisions={
                        cls: bool(window_probs[w_idx, c_idx] >= np.float32(thresholds[c_idx]))
                        for c_idx, cls in enumerate(classes)
                    },
                )
                for w_idx, (start_sec, end_sec) in enumerate(window_ranges)
            ]

    return dict(
        file=filename,
        classes=list(next(iter(models.values()))[1]),
        durationSeconds=round(duration, 2),
        windowsAnalyzed=len(batch),
        predictions=predictions,
        timelines=timelines,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--width", type=int, choices=(4, 20), default=20)
    args = parser.parse_args()
    print(json.dumps(analyze_audio(args.audio, filename=args.audio.name, width=args.width), ensure_ascii=False))


if __name__ == "__main__":
    main()
