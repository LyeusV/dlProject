"""Record training histories and run summaries without optimizer states."""
import argparse
import json

import torch

from evaluateModels import ARCHITECTURES, digest, experiment_docs
from trainModels import EXPERIMENT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, choices=(4, 20), default=20)
    width = parser.parse_args().width
    docs = experiment_docs(width)
    docs.mkdir(exist_ok=True)
    results = {}
    lines = [
        "# Eğitim koşuları",
        "",
        "| Model | Epoch | En iyi epoch | En iyi doğrulama macro F1 (@0,5) | Eğitim ve doğrulama (dk) | Duruş |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for arch in ARCHITECTURES:
        run = EXPERIMENT / "models" / f"openMic{arch.title()}{width}c"
        latest = run.with_name(run.name + "Latest.pt")
        best = run.with_name(run.name + "Best.pt")
        state = torch.load(latest, map_location="cpu", weights_only=True)
        chosen = torch.load(best, map_location="cpu", weights_only=True)
        config, history = state["config"], state["history"]
        if len(history) != config["epochs"] and state["stale"] < config["patience"]:
            raise ValueError(f"{arch} training is incomplete")
        selected = max(history, key=lambda row: row["macroF1"])
        if chosen["config"] != config or chosen["history"][-1] != selected:
            raise ValueError(f"{arch} Best and Latest disagree")
        seconds = sum(row["seconds"] for row in history)
        reason = "earlyStopping" if state["stale"] >= config["patience"] else "epochLimit"
        reason_label = "Erken durdurma" if reason == "earlyStopping" else "Epoch üst sınırı"
        lines.append(f"| {arch} | {len(history)} | {selected['epoch']} | "
                     f"{selected['macroF1']:.4f} | {seconds/60:.2f} | {reason_label} |")
        results[arch] = dict(config=config, history=history, bestEpoch=selected["epoch"],
                             checkpoint=best.name, sha256=digest(best), stopReason=reason)
    (docs / "trainingHistory.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    (docs / "trainingResults.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
