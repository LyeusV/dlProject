"""Compare frozen OpenMIC log-Mel and VGGish features on the 4 target classes."""
import argparse
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from src.data.audioFeatures import TARGET_CLASSES
from src.data.prepareFeatures import DATA, ROOT, read_cache

CLASSES = list(TARGET_CLASSES)
PENALTY = 0.02


def load_data():
    keys = {
        s: (ROOT / "dataset/preparedSplits" / f"{s}.csv").read_text().splitlines()
        for s in ("train", "validation")
    }
    mapping = json.loads((DATA / "class-map.json").read_text())
    columns = [mapping[name] for name in CLASSES]
    cache = read_cache()
    result = {}
    with np.load(DATA / "openmic-2018.npz", allow_pickle=True, encoding="latin1") as archive:
        lookup = {key: row for row, key in enumerate(archive["sample_key"])}
        vectors = archive["X"]
        for split, split_keys in keys.items():
            rows = [lookup[key] for key in split_keys]
            mask = archive["Y_mask"][rows][:, columns]
            keep = mask.any(axis=1)
            valid_rows = np.asarray(rows)[keep]
            mel = []
            for key, used in zip(split_keys, keep):
                if used:
                    shard, i = cache[key]
                    mel.append(summary(shard[i]))
            result[split] = (
                {"logMel": np.stack(mel), "vggish": summary(vectors[valid_rows])},
                archive["Y_true"][valid_rows][:, columns] >= 0.5,
                mask[keep],
            )
    return result


def summary(sequence):
    seq = sequence.astype(np.float64)
    return np.concatenate((seq.mean(axis=-2), seq.std(axis=-2), seq.max(axis=-2)), axis=-1)


def objective(weights, x, y, pos_weight):
    logits = x @ weights[:-1] + weights[-1]
    prob = expit(logits)
    sample_weights = np.where(y >= 0.5, pos_weight, 1.0)
    loss = np.mean(sample_weights * (np.logaddexp(0, logits) - y * logits))
    loss += 0.5 * PENALTY * np.dot(weights[:-1], weights[:-1])
    error = sample_weights * (prob - y)
    grad = x.T @ error / len(y) + PENALTY * weights[:-1]
    return loss, np.r_[grad, error.mean()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Check features and labels without fitting")
    args = parser.parse_args()
    data = load_data()
    train, y, known = data["train"]
    val, actual, mask = data["validation"]
    piano_only_guitar = mask[:, 0] & mask[:, 1] & ~actual[:, 0] & actual[:, 1]
    print("Clips with at least one target label:", len(y), "train,", len(actual), "validation")
    print("Known validation positives:", dict(zip(CLASSES, (actual & mask).sum(0).tolist())))
    if args.check_only:
        return
    report = [
        "# Dört hedef kaynak için ses temsili karşılaştırması",
        "",
        "Gitar (`guitar`), piyano (`piano`), keman (`violin`) ve vokal (`voice`) için yalnızca bilinen doğrulama etiketleri puanlandı. "
        "Zaman ekseni ortalama, standart sapma ve maksimum ile özetlendi; sınıf dengesizliği için `pos_weight = N_neg / N_pos` kullanıldı. "
        "Karar eşiği 0,5.",
        "",
        "| Temsil | Gitar F1 | Piyano F1 | Keman F1 | Vokal F1 | Macro F1 | Gitar FP / negatif | Piyanolu alt kümede gitar FP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, features in train.items():
        center = features.mean(0, dtype=np.float64)
        scale = features.std(0, dtype=np.float64)
        scale[scale < 1e-8] = 1.0
        x = (features - center) / scale
        weights = []
        for i in range(len(CLASSES)):
            used = known[:, i]
            yi = y[used, i].astype(float)
            pos_w = (len(yi) - yi.sum()) / max(yi.sum(), 1.0)
            fit = minimize(
                objective,
                np.zeros(x.shape[1] + 1),
                args=(x[used], yi, pos_w),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 400},
            )
            if not fit.success:
                raise RuntimeError(f"{name} {CLASSES[i]}: {fit.message}")
            weights.append(fit.x)
        weights = np.stack(weights)
        probs = expit(((val[name] - center) / scale) @ weights[:, :-1].T + weights[:, -1])
        pred = (probs >= 0.5) & mask
        positive = actual & mask
        tp = (pred & positive).sum(0)
        f1 = 2 * tp / (pred.sum(0) + positive.sum(0))
        alarms = pred[piano_only_guitar, 0].sum()
        row = [
            name,
            *(f"{score:.4f}" for score in f1),
            f"{f1.mean():.4f}",
            f"{(pred[:, 0] & ~actual[:, 0]).sum()}/{(mask[:, 0] & ~actual[:, 0]).sum()}",
            f"{alarms}/{piano_only_guitar.sum()}",
        ]
        report.append("| " + " | ".join(row) + " |")
        print(report[-1])
        np.savez(
            ROOT / "models" / f"{name}FourSources.npz",
            classes=CLASSES,
            center=center,
            scale=scale,
            weights=weights,
            threshold=0.5,
            penalty=PENALTY,
        )
    (ROOT / "docs/experiments/representationResults.md").write_text("\n".join(report) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
