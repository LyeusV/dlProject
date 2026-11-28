"""Compare the historical and focused models on shared 10-second audio windows."""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

import historicalModels

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent


# The two standalone projects use the same absolute module names internally.
# Keep the current predictor's imports local to that predictor so a caller can
# also import the historical training scripts in the same Python process.
def load_current_predictor():
    module_names = ("predictAudio", "trainLstm", "audioFeatures", "prepareFeatures")
    previous = {name: sys.modules.pop(name) for name in module_names if name in sys.modules}
    write_setting = sys.dont_write_bytecode
    sys.path.insert(0, str(PROJECT / "src"))
    try:
        sys.dont_write_bytecode = True
        import predictAudio

        return predictAudio
    finally:
        for name in module_names:
            sys.modules.pop(name, None)
        sys.modules.update(previous)
        sys.dont_write_bytecode = write_setting
        sys.path.pop(0)

current = load_current_predictor()
HISTORICAL = {
    "CNN": ("openMicCnnFull01Best.pt", historicalModels.InstrumentCnn),
    "LSTM": ("openMicLstmFull03Best.pt", historicalModels.InstrumentLstm),
    "RNN": ("openMicRnnFull01Best.pt", historicalModels.InstrumentRnn),
}


def load_checkpoint(path, constructor, device):
    if not path.is_file():
        raise FileNotFoundError(f"Eğitilmiş model dosyası bulunamadı: {path}")
    state = torch.load(path, weights_only=True, map_location="cpu")
    config = state["config"]
    model = constructor(config["hidden"], len(config["classes"]))
    model.load_state_dict(state["model"])
    return model.to(device).eval(), config


@lru_cache(maxsize=1)
def load_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lock = json.loads((PROJECT / "docs/validationThresholds.json").read_text(encoding="utf8"))
    models = {}
    for arch, (filename, constructor) in HISTORICAL.items():
        historical, config = load_checkpoint(ROOT / "models" / filename, constructor, device)
        classes = config["classes"]
        historical_thresholds = [config["threshold"]] * len(classes)

        current_run, current_type = current.MODELS[arch]
        path = PROJECT / "models" / f"{current_run}Best.pt"
        focused, focused_config = load_checkpoint(path, current_type, device)
        frozen = lock[arch]
        if (
            frozen["model"]["checkpoint"] != path.name
            or frozen["model"]["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
            or frozen["classes"] != focused_config["classes"]
            or len(frozen["thresholds"]) != len(frozen["classes"])
        ):
            raise ValueError(f"{arch}: model ile doğrulama eşikleri eşleşmiyor.")
        models[arch] = {
            "historical": (historical, classes, historical_thresholds, filename),
            "current": (focused, frozen["classes"], frozen["thresholds"], path.name),
        }
    return models, device


def analyze_audio(source, filename="audio.mp3"):
    mono = current.decode_audio(source)
    if not len(mono) or not np.isfinite(mono).all():
        raise ValueError("Ses boş veya geçersiz örnekler içeriyor.")
    features, ranges, duration = current.extract_windows_from_mono(mono)
    windows = torch.from_numpy(features)
    models, device = load_models()
    predictions, timelines, checkpoints = {}, {}, {}

    with torch.inference_mode():
        for arch, editions in models.items():
            predictions[arch] = {}
            checkpoints[arch] = {}
            timeline = [{"start": start, "end": end} for start, end in ranges]
            for edition, (model, classes, thresholds, filename_pt) in editions.items():
                checkpoints[arch][edition] = filename_pt
                scores = np.concatenate([
                    model(batch.to(device)).sigmoid().cpu().numpy()
                    for batch in windows.split(8)
                ])
                song_scores = np.quantile(scores, 0.75, axis=0)
                predictions[arch][edition] = {
                    label: {
                        "percent": round(float(score) * 100, 1),
                        "threshold": round(float(threshold) * 100, 2),
                        "present": bool(score >= threshold),
                        "presentAtHalf": bool(score >= 0.5),
                    }
                    for label, score, threshold in zip(classes, song_scores, thresholds, strict=True)
                }
                for entry, row in zip(timeline, scores, strict=True):
                    entry[edition] = {
                        label: round(float(score) * 100, 1)
                        for label, score in zip(classes, row, strict=True)
                    }
            timelines[arch] = timeline
    return {
        "file": filename,
        "durationSeconds": round(duration, 2),
        "windowsAnalyzed": len(ranges),
        "bars": current.compute_waveform_bars(mono),
        "predictions": predictions,
        "timelines": timelines,
        "checkpoints": checkpoints,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze_audio(args.audio, args.audio.name), ensure_ascii=False, indent=2))
