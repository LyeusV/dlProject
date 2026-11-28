"""Predict instrument presence probabilities for an audio file (MP3, WAV, OGG, FLAC) across current, old, and try models."""
import argparse
import io
import json
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn
from scipy.signal import resample_poly, windows

from src.data.audioFeatures import BANDS, FRAME, HOP, SAMPLE_RATE, TARGET_CLASSES, mel_filters
from src.model.train.trainLstm import ROOT, InstrumentCnn, InstrumentLstm, InstrumentRnn


class HistoricalLstm(nn.Module):
    def __init__(self, hidden, outputs):
        super().__init__()
        self.lstm = nn.LSTM(BANDS, hidden, batch_first=True)
        self.classifier = nn.Linear(hidden, outputs)

    def forward(self, features):
        sequence, _ = self.lstm(features)
        return self.classifier(sequence.mean(dim=1))


class HistoricalRnn(nn.Module):
    def __init__(self, hidden, outputs):
        super().__init__()
        self.rnn = nn.RNN(BANDS, hidden, batch_first=True, nonlinearity="tanh")
        self.classifier = nn.Linear(hidden, outputs)

    def forward(self, features):
        sequence, _ = self.rnn(features)
        return self.classifier(sequence.mean(dim=1))


class HistoricalCnn(nn.Module):
    def __init__(self, hidden, outputs):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=(2, 1), padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 4)),
        )
        self.classifier = nn.Linear(hidden * 4, outputs)

    def forward(self, features):
        pooled = self.features(features.unsqueeze(1))
        return self.classifier(pooled.flatten(1))


MODELS = {
    "CNN": ("openMicCnn4c", InstrumentCnn),
    "LSTM": ("openMicLstm4c", InstrumentLstm),
    "RNN": ("openMicRnn4c", InstrumentRnn),
}
OLD_MODELS = {
    "CNN": ("openMicCnnFull01", HistoricalCnn),
    "LSTM": ("openMicLstmFull03", HistoricalLstm),
    "RNN": ("openMicRnnFull01", HistoricalRnn),
}
TRY_MODELS = {
    "CNN": ("openMicCnn20cMasked", InstrumentCnn),
    "LSTM": ("openMicLstm20cMasked", InstrumentLstm),
    "RNN": ("openMicRnn20cMasked", InstrumentRnn),
}
LABELS_TR = {
    "accordion": "Akordeon",
    "banjo": "Banjo",
    "bass": "Bas",
    "cello": "Viyolonsel",
    "clarinet": "Klarnet",
    "cymbals": "Zil",
    "drums": "Davul",
    "flute": "Flüt",
    "guitar": "Gitar",
    "mallet_percussion": "Tokmaklı Vurmalılar",
    "mandolin": "Mandolin",
    "organ": "Org",
    "piano": "Piyano",
    "saxophone": "Saksafon",
    "synthesizer": "Sentezleyici",
    "trombone": "Trombon",
    "trumpet": "Trompet",
    "ukulele": "Ukulele",
    "violin": "Keman",
    "voice": "Vokal",
}
DISPLAY_ORDER = ["guitar", "piano", "voice", "violin"]

_LOADED_MODELS = None
_THRESHOLDS = None
_OLD_MODELS = None
_TRY_MODELS = None
_TRY_THRESHOLDS = None
_DEVICE = None


def get_models():
    global _LOADED_MODELS, _THRESHOLDS, _DEVICE
    if _LOADED_MODELS is not None:
        return _LOADED_MODELS, _THRESHOLDS, _DEVICE
    _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lock_path = ROOT / "docs/model/validationThresholds.json"
    lock_data = json.loads(lock_path.read_text(encoding="utf8")) if lock_path.exists() else {}
    _LOADED_MODELS = {}
    _THRESHOLDS = {}
    for arch, (run, constructor) in MODELS.items():
        ckpt_path = ROOT / "models" / f"{run}Best.pt"
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        config = state["config"]
        classes = config["classes"]
        model = constructor(config["hidden"], len(classes))
        model.load_state_dict(state["model"])
        model.to(_DEVICE).eval()
        _LOADED_MODELS[arch] = (model, classes)
        _THRESHOLDS[arch] = (
            lock_data[arch]["thresholds"]
            if arch in lock_data
            else [0.5] * len(classes)
        )
    return _LOADED_MODELS, _THRESHOLDS, _DEVICE


def get_extra_models():
    global _OLD_MODELS, _TRY_MODELS, _TRY_THRESHOLDS
    _, _, device = get_models()
    if _OLD_MODELS is None:
        _OLD_MODELS = {}
        for arch, (run, constructor) in OLD_MODELS.items():
            ckpt_path = ROOT / "old/models" / f"{run}Best.pt"
            if ckpt_path.is_file():
                state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                classes = state["config"]["classes"]
                model = constructor(state["config"]["hidden"], len(classes))
                model.load_state_dict(state["model"])
                model.to(device).eval()
                _OLD_MODELS[arch] = (model, classes)
    if _TRY_MODELS is None:
        _TRY_MODELS = {}
        try_lock_path = ROOT / "try/docs/validationThresholds.json"
        _TRY_THRESHOLDS = (
            json.loads(try_lock_path.read_text(encoding="utf8")).get("thresholds", {})
            if try_lock_path.is_file()
            else {}
        )
        for arch, (run, constructor) in TRY_MODELS.items():
            ckpt_path = ROOT / "try/models" / f"{run}Best.pt"
            if ckpt_path.is_file():
                state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                classes = state["config"]["classes"]
                model = constructor(state["config"]["hidden"], len(classes))
                model.load_state_dict(state["model"])
                model.to(device).eval()
                _TRY_MODELS[arch] = (model, classes)
    return _OLD_MODELS, _TRY_MODELS, _TRY_THRESHOLDS


def decode_audio(source):
    if isinstance(source, (bytes, bytearray)):
        samples, rate = sf.read(io.BytesIO(source), dtype="float32", always_2d=True)
    else:
        samples, rate = sf.read(source, dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    if rate != SAMPLE_RATE:
        divisor = gcd(rate, SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // divisor, rate // divisor).astype("float32")
    return mono


def compute_waveform_bars(mono, count=72):
    abs_mono = np.abs(mono)
    chunks = np.array_split(abs_mono, count)
    peaks = np.array([float(np.sqrt(np.mean(c ** 2))) if len(c) else 0.0 for c in chunks])
    if peaks.max() > 1e-6:
        peaks = peaks / peaks.max()
    return [round(max(0.12, min(1.0, float(v))), 3) for v in peaks]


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


def _run_suite(models_dict, thresholds_dict, batch, window_ranges, device):
    preds, tlines = {}, {}
    with torch.inference_mode():
        for arch, (model, classes) in models_dict.items():
            thresholds = thresholds_dict.get(arch, [0.5] * len(classes))
            window_probs = np.concatenate([
                model(chunk.to(device)).sigmoid().cpu().numpy()
                for chunk in batch.split(32)
            ])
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
            preds[arch] = arch_pred
            tlines[arch] = [
                dict(
                    start=start_sec,
                    end=end_sec,
                    scores={
                        cls: round(float(window_probs[w_idx, c_idx]) * 100, 1)
                        for c_idx, cls in enumerate(classes)
                    },
                )
                for w_idx, (start_sec, end_sec) in enumerate(window_ranges)
            ]
    return preds, tlines


def analyze_audio(source, filename="audio.mp3"):
    models, thresholds_map, device = get_models()
    old_models, try_models, try_thresholds = get_extra_models()
    mono = decode_audio(source)
    bars = compute_waveform_bars(mono)
    windows_mel, window_ranges, duration = extract_windows_from_mono(mono)
    batch = torch.from_numpy(windows_mel)

    predictions, timelines = _run_suite(models, thresholds_map, batch, window_ranges, device)
    old_preds, old_timelines = (
        _run_suite(old_models, {}, batch, window_ranges, device)
        if old_models
        else ({}, {})
    )
    try_preds, try_timelines = (
        _run_suite(try_models, try_thresholds, batch, window_ranges, device)
        if try_models
        else ({}, {})
    )

    return dict(
        file=filename,
        durationSeconds=round(duration, 2),
        windowsAnalyzed=len(windows_mel),
        bars=bars,
        predictions=predictions,
        timelines=timelines,
        oldPredictions=old_preds,
        oldTimelines=old_timelines,
        tryPredictions=try_preds,
        tryTimelines=try_timelines,
    )


def predict_audio(path, arch="CNN"):
    analysis = analyze_audio(path, filename=Path(path).name)
    arch_preds = analysis["predictions"][arch]
    results = [
        dict(
            instrument=cls,
            label=LABELS_TR.get(cls, cls),
            probability=round(arch_preds[cls]["percent"] / 100.0, 4),
            percent=arch_preds[cls]["percent"],
            threshold=round(arch_preds[cls]["threshold"] / 100.0, 4),
            present=arch_preds[cls]["present"],
        )
        for cls in DISPLAY_ORDER
    ]
    results.sort(key=lambda r: r["percent"], reverse=True)
    return dict(
        file=analysis["file"],
        durationSeconds=analysis["durationSeconds"],
        windowsAnalyzed=analysis["windowsAnalyzed"],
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
