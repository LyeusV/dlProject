"""Audit frozen guitar and piano decisions on jointly annotated OpenMIC clips."""
import csv
import hashlib
import json

import numpy as np
import torch

from src.data.audioFeatures import log_mel
from src.model.predictAudio import MODELS, get_models
from src.data.prepareFeatures import DATA, ROOT, audio_path


def main():
    mapping = json.loads((DATA / "class-map.json").read_text())
    instruments = ("piano", "guitar")
    columns = [mapping[name] for name in instruments]
    with np.load(DATA / "openmic-2018.npz", allow_pickle=True, encoding="latin1") as labels:
        known = labels["Y_mask"][:, columns].all(axis=1)
        truth = labels["Y_true"][:, columns] >= 0.5
        pairs = dict(zip(labels["sample_key"][known], truth[known]))
    with (DATA / "openmic-2018-metadata.csv").open(encoding="utf8", newline="") as source:
        metadata = {row["sample_key"]: row for row in csv.DictReader(source)}

    models, thresholds, device = get_models()
    lock = json.loads((ROOT / "docs/model/validationThresholds.json").read_text())
    for arch, (_, classes) in models.items():
        identity = lock[arch]["model"]
        run, _ = MODELS[arch]
        checkpoint = ROOT / "models" / f"{run}Best.pt"
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if digest != identity["sha256"] or classes != lock[arch]["classes"]:
            raise ValueError(f"Checkpoint or class order differs from the threshold lock for {arch}")

    records = []
    for split in ("validation", "test"):
        manifest = ROOT / "dataset/preparedSplits" / f"{split}.csv"
        keys = [k for k in manifest.read_text().splitlines() if k in pairs and pairs[k].any()]
        for start in range(0, len(keys), 16):
            chunk = keys[start:start + 16]
            batch = torch.from_numpy(np.stack([log_mel(audio_path(k)) for k in chunk])).to(device)
            with torch.inference_mode():
                for arch, (model, classes) in models.items():
                    scores = model(batch).sigmoid().cpu().numpy()
                    for key, values in zip(chunk, scores):
                        meta = metadata[key]
                        row = dict(split=split, sampleKey=key, trackId=meta["track_id"],
                                   artistId=meta["artist_id"], title=meta["track_title"], model=arch)
                        for name, present in zip(instruments, pairs[key]):
                            i = classes.index(name)
                            row[name + "Label"] = int(present)
                            row[name + "Score"] = round(float(values[i]), 6)
                            row[name + "Decision"] = int(values[i] >= thresholds[arch][i])
                        records.append(row)
    with (ROOT / "docs/experiments/pianoGuitarDecisions.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
