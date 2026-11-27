"""Predict instrument presence probabilities for an audio file (MP3, WAV, OGG)."""
import argparse
import json
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly, windows

from audioFeatures import BANDS, FRAME, HOP, SAMPLE_RATE, TARGET_CLASSES, mel_filters
from trainLstm import ROOT, InstrumentCnn, InstrumentLstm, InstrumentRnn

MODELS = {
    "CNN": ("openMicCnn4c", InstrumentCnn),
    "LSTM": ("openMicLstm4c", InstrumentLstm),
    "RNN": ("openMicRnn4c", InstrumentRnn),
}
LABELS_TR = {
    "guitar": "Gitar",
    "piano": "Piyano",
    "violin": "Keman",
    "voice": "Vokal",
}


def extract_windows(path, window_sec=10.0, hop_sec=5.0):
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    if rate != SAMPLE_RATE:
        divisor = gcd(rate, SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // divisor, rate // divisor).astype("float32")
    peak = np.abs(mono).max()
    if peak > 1e-4:
        mono = mono * (0.5 / peak)
    win_samples = int(window_sec * SAMPLE_RATE)
    hop_samples = int(hop_sec * SAMPLE_RATE)
    if len(mono) < win_samples:
        mono = np.pad(mono, (0, win_samples - len(mono)))
    starts = list(range(0, max(1, len(mono) - win_samples + 1), hop_samples))
    if len(mono) > win_samples and starts[-1] + win_samples < len(mono):
        starts.append(len(mono) - win_samples)
    hann = windows.hann(FRAME, sym=False)
    filters = mel_filters().T
    mel_windows = []
    for st in starts:
        chunk = mono[st : st + win_samples]
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        if len(starts) > 1 and rms < 0.005:
            continue
        frames = np.lib.stride_tricks.sliding_window_view(chunk, FRAME)[::HOP]
        spectrum = np.fft.rfft(frames * hann)
        power = np.abs(spectrum) ** 2 @ filters
        mel_windows.append((10 * np.log10(np.maximum(power, 1e-10))).astype("float32"))
    if not mel_windows:
        chunk = mono[:win_samples]
        frames = np.lib.stride_tricks.sliding_window_view(chunk, FRAME)[::HOP]
        spectrum = np.fft.rfft(frames * hann)
        power = np.abs(spectrum) ** 2 @ filters
        mel_windows.append((10 * np.log10(np.maximum(power, 1e-10))).astype("float32"))
    return np.stack(mel_windows), len(mono) / SAMPLE_RATE


def predict_audio(path, arch="CNN"):
    run, constructor = MODELS[arch]
    ckpt_path = ROOT / "models" / f"{run}Best.pt"
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    config = state["config"]
    classes = config["classes"]
    lock_path = ROOT / "docs/validationThresholds.json"
    thresholds = (
        json.loads(lock_path.read_text())[arch]["thresholds"]
        if lock_path.exists()
        else [0.5] * len(classes)
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = constructor(config["hidden"], len(classes))
    model.load_state_dict(state["model"])
    model.to(device).eval()

    windows_mel, duration = extract_windows(path)
    with torch.inference_mode():
        batch = torch.from_numpy(windows_mel).to(device)
        window_probs = model(batch).sigmoid().cpu().numpy()

    song_probs = np.quantile(window_probs, 0.75, axis=0) if len(window_probs) > 1 else window_probs[0]
    results = []
    for cls, prob, th in zip(classes, song_probs, thresholds):
        results.append(
            dict(
                instrument=cls,
                label=LABELS_TR.get(cls, cls),
                probability=round(float(prob), 4),
                percent=round(float(prob) * 100, 1),
                threshold=round(float(th), 4),
                present=bool(prob >= th),
            )
        )
    results.sort(key=lambda r: r["probability"], reverse=True)
    return dict(
        file=Path(path).name,
        durationSeconds=round(duration, 2),
        windowsAnalyzed=len(windows_mel),
        model=arch,
        results=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", help="Path to MP3, WAV, or OGG file")
    parser.add_argument("--model", choices=list(MODELS), default="CNN")
    args = parser.parse_args()
    output = predict_audio(args.audio, args.model)
    print(f"\n{output['file']} ({output['durationSeconds']:.1f}s · {output['windowsAnalyzed']} kesit · {output['model']})")
    print("-" * 52)
    for item in output["results"]:
        bar = "█" * int(item["percent"] // 5)
        status = "VAR" if item["present"] else "YOK"
        print(f"{item['label']:<8} | {bar:<20} | %{item['percent']:5.1f} ({status}, eşik {item['threshold']:.2f})")


if __name__ == "__main__":
    main()
