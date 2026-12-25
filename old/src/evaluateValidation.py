"""Compare six frozen checkpoints on the same masked OpenMIC validation labels."""
import json

import numpy as np
import torch

from compareAudio import PROJECT, ROOT, load_models
from readCache import read_cache


def main():
    source = PROJECT / "dataset/openmic-2018"
    class_map = json.loads((source / "class-map.json").read_text())
    validation_keys = (PROJECT / "dataset/preparedSplits/validation.csv").read_text().splitlines()
    with np.load(source / "openmic-2018.npz", allow_pickle=True, encoding="latin1") as labels:
        lookup = {key: row for row, key in enumerate(labels["sample_key"])}
        rows = [lookup[key] for key in validation_keys]
        truth = labels["Y_true"][rows] >= 0.5
        known = labels["Y_mask"][rows]

    models, device = load_models()
    cache = read_cache()
    focus = ["guitar", "piano", "violin", "voice"]
    focus_known = known[:, [class_map[name] for name in focus]]
    report = [
        "# Yeniden eğitilen modellerin doğrulama sonuçları",
        "",
        f"Toplam {len(rows)} doğrulama kesitinin {focus_known.any(axis=1).sum()} tanesinde "
        f"en az bir odak sınıf etiketi biliniyor ({focus_known.sum()} kesit-sınıf çifti). "
        "Tüm satırlarda eşik 0,5. Her sınıfın F1 hesabına yalnızca bilinen etiketler girer. "
        "Macro F1, ilgili sınıfların F1 değerlerinin aritmetik ortalamasıdır.",
        "",
        "| Model | Sürüm | Tüm 20 macro F1 | Ortak 4 macro F1 | Gitar F1 | Piyano F1 | Keman F1 | Vokal F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    reproduction = []
    original_scores = {"CNN": 0.6822, "RNN": 0.6078, "LSTM": 0.6409}
    with torch.inference_mode():
        for arch, editions in models.items():
            for edition, (model, classes, _, filename) in editions.items():
                columns = [class_map[name] for name in classes]
                counts = np.zeros((3, len(columns)), dtype=np.int64)
                for start in range(0, len(rows), 16):
                    keys = validation_keys[start:start + 16]
                    frames = [array[row] for array, row in (cache[key] for key in keys)]
                    features = torch.from_numpy(np.stack(frames)).to(device)
                    prediction = (model(features) >= 0).cpu().numpy()
                    actual = truth[start:start + len(keys), columns]
                    mask = known[start:start + len(keys), columns]
                    counts[0] += (prediction & actual & mask).sum(axis=0)
                    counts[1] += (prediction & ~actual & mask).sum(axis=0)
                    counts[2] += (~prediction & actual & mask).sum(axis=0)
                tp, fp, fn = counts
                f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
                focus_f1 = f1[[classes.index(name) for name in focus]]
                historical = edition == "historical"
                full = f"{f1.mean():.4f}" if historical else "—"
                cells = [arch, "Yeniden eğitilen" if historical else "Güncel", full,
                         f"{focus_f1.mean():.4f}", *(f"{score:.4f}" for score in focus_f1)]
                report.append("| " + " | ".join(cells) + " |")
                if historical:
                    checkpoint = torch.load(ROOT / "models" / filename, map_location="cpu", weights_only=True)
                    best = checkpoint["history"][-1]
                    reproduction.append(
                        f"| {arch} | {best['epoch']} | {best['validationLoss']:.4f} "
                        f"| {original_scores[arch]:.4f} | {f1.mean():.4f} |"
                    )
    report.extend([
        "", "## Tarihsel koşularla karşılaştırma", "",
        "Referans değerler `f1b8922:docs/plans.md` içindeki 20 sınıflı doğrulama tablosundan "
        "alındı. Yeni değerler bu dizindeki Best ağırlıkları tekrar yüklenerek hesaplandı. "
        "Epoch ve kayıp aynı ağırlık dosyasındaki eğitim geçmişindendir.", "",
        "| Model | Yeni en iyi epoch | Yeni doğrulama kaybı | Referans macro F1 | Yeni macro F1 |",
        "|---|---:|---:|---:|---:|", *reproduction, "",
    ])
    output = ROOT / "docs/validationResults.md"
    output.parent.mkdir(exist_ok=True)
    output.write_text("\n".join(report), encoding="utf8")
    print(output)


if __name__ == "__main__":
    main()
