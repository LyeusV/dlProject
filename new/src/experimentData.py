"""Read OpenMIC labels in the official class order."""
import json

import numpy as np

from readCache import DATA, ROOT

FOCUS = ("guitar", "piano", "violin", "voice")


def read_labels():
    mapping = json.loads((DATA / "class-map.json").read_text())
    classes = sorted(mapping, key=mapping.get)
    if len(classes) != 20 or [mapping[name] for name in classes] != list(range(20)):
        raise ValueError("Expected the official 20-class OpenMIC mapping")
    with np.load(DATA / "openmic-2018.npz", allow_pickle=True, encoding="latin1") as archive:
        lookup = {key: i for i, key in enumerate(archive["sample_key"])}
        known = archive["Y_mask"].astype(bool)
        targets = known & (archive["Y_true"] >= 0.5)
    return classes, lookup, targets, known


def split_keys(split):
    return (ROOT / "dataset/preparedSplits" / f"{split}.csv").read_text().splitlines()


if __name__ == "__main__":
    classes, lookup, targets, known = read_labels()
    for split in ("train", "validation"):
        rows = [lookup[key] for key in split_keys(split)]
        positives = targets[rows].sum(axis=0)
        negatives = (known[rows] & ~targets[rows]).sum(axis=0)
        unknown = (~known[rows]).sum(axis=0)
        print(split, len(rows), "clips", positives.sum(), negatives.sum(), unknown.sum(),
              "positive, explicit negative and unknown cells")
        for name, pos, neg, missing in zip(classes, positives, negatives, unknown):
            print(f"{name:20} {pos:5} {neg:5} {missing:5}")
