"""Cache validation and test probabilities of every archived model for the report figures."""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from src.data.prepareFeatures import DATA, ROOT, audio_path, log_mel, read_cache
from src.model.predictAudio import get_extra_models, get_models

SCORES = ROOT / "dataset/reportScores.npz"


def collect():
    models, _, device = get_models()
    old, new20, _ = get_extra_models()
    suites = dict(focus=models, old=old, new20=new20)
    mapping = json.loads((DATA / "class-map.json").read_text())
    with np.load(DATA / "openmic-2018.npz", allow_pickle=True, encoding="latin1") as archive:
        lookup = {key: i for i, key in enumerate(archive["sample_key"])}
        truth, mask = archive["Y_true"], archive["Y_mask"].astype(bool)
    cache = read_cache()
    splits = {
        "validation": lambda key: cache[key][0][cache[key][1]],
        "test": lambda key: log_mel(audio_path(key)),
    }
    result = dict(classes=np.array(sorted(mapping, key=mapping.get)))
    for split, feature in splits.items():
        keys = (ROOT / "dataset/preparedSplits" / f"{split}.csv").read_text().splitlines()
        scores = {}
        with torch.inference_mode(), ThreadPoolExecutor(6) as pool:
            for start in range(0, len(keys), 64):
                batch = torch.from_numpy(np.stack(list(pool.map(feature, keys[start:start + 64])))).to(device)
                for suite, members in suites.items():
                    for arch, (model, _) in members.items():
                        scores.setdefault(f"{split}_{suite}_{arch}", []).append(model(batch).sigmoid().cpu().numpy())
        result.update({name: np.concatenate(parts) for name, parts in scores.items()})
        rows = [lookup[key] for key in keys]
        result[f"{split}_truth"], result[f"{split}_mask"] = truth[rows], mask[rows]
    np.savez(SCORES, **result)


if __name__ == "__main__":
    collect()
