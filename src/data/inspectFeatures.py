"""Inspect the 4 target classes and shared log-Mel features on OpenMIC-2018."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.audioFeatures import BANDS, FRAME, HOP, SAMPLE_RATE, TARGET_CLASSES, log_mel


def main():
    root = Path(__file__).resolve().parents[2]
    data = root / "dataset/openmic-2018"
    docs = root / "docs/data"
    mapping = json.loads((data / "class-map.json").read_text())
    classes = [(name, mapping[name]) for name in TARGET_CLASSES]
    with np.load(data / "openmic-2018.npz", allow_pickle=True, encoding="latin1") as labels:
        indices = {key: i for i, key in enumerate(labels["sample_key"])}
        known = labels["Y_mask"]
        positive = labels["Y_true"] >= 0.5

    counts = []
    split_sizes = []
    for split in ("train", "validation", "test"):
        path = (
            root / "dataset/preparedSplits" / f"{split}.csv"
            if split != "test"
            else data / "partitions/split01_test.csv"
        )
        keys = path.read_text().splitlines()
        rows = [indices[key] for key in keys]
        cols = [i for _, i in classes]
        mask_sub = known[rows][:, cols]
        pos_sub = positive[rows][:, cols]
        pos = (mask_sub & pos_sub).sum(axis=0)
        neg = (mask_sub & ~pos_sub).sum(axis=0)
        unk = len(rows) - pos - neg
        counts.append((pos, neg, unk))
        split_sizes.append((len(rows), int(mask_sub.any(axis=1).sum()), int(mask_sub.sum())))
        if split == "train":
            train = set(keys)

    key = "001383_134400"
    examples = [key, *sorted(train)[:2]]
    for example in examples:
        if example not in train:
            raise ValueError(f"Missing training sample {example}")
        features = log_mel(data / "audio" / example[:3] / f"{example}.ogg")
        if features.shape != (498, BANDS) or not np.isfinite(features).all():
            raise ValueError(f"Invalid features for {example}")
        observed = {
            name: bool(positive[indices[example], i])
            for name, i in classes
            if known[indices[example], i]
        }
        print(example, features.shape, observed)
        if example == key:
            fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
            end = (features.shape[0] * HOP) / SAMPLE_RATE
            plot = ax.imshow(
                features.T,
                origin="lower",
                aspect="auto",
                extent=(0, end, -0.5, BANDS - 0.5),
                cmap="magma",
            )
            ax.set(
                xlabel="Zaman (s)",
                ylabel="Mel bandı",
                title=f"{key}  ·  Gitar pozitif eğitim kesiti",
            )
            fig.colorbar(plot, ax=ax, label="Log-Mel gücü (dB)")
            fig.savefig(docs / "logMelExample.png", dpi=150)
            plt.close(fig)

    report = [
        "# Odak sınıflar için ses girdisi ve etiket kontrolü",
        "",
        "Projenin odaklandığı dört hedef kaynak: **gitar (`guitar`), piyano (`piano`), keman (`violin`) ve vokal (`voice`)**. "
        "Kaynaklar OpenMIC-2018 v1.0.0 ses dosyaları, NPZ etiket matrisi, sınıf haritası ve yerel bölüm listeleridir. "
        "Maskesi açık hücrelerde 0,5 ve üzeri uzlaşma skoru ikili değerlendirmede pozitif sayıldı.",
        "",
        "## Bölüm bazında hedef sınıf kapsama özeti",
        "",
        "| Bölüm | Toplam kesit | En az 1 hedefi bilinen kesit | Bilinen hedef hücre sayısı |",
        "|---|---:|---:|---:|",
        f"| Eğitim | {split_sizes[0][0]} | {split_sizes[0][1]} | {split_sizes[0][2]} |",
        f"| Doğrulama | {split_sizes[1][0]} | {split_sizes[1][1]} | {split_sizes[1][2]} |",
        f"| Resmî test | {split_sizes[2][0]} | {split_sizes[2][1]} | {split_sizes[2][2]} |",
        f"| **Toplam** | {sum(s[0] for s in split_sizes)} | {sum(s[1] for s in split_sizes)} | {sum(s[2] for s in split_sizes)} |",
        "",
        "## Sınıf bazında etiket dağılımı",
        "",
        "| Sınıf | Eğitim var | Eğitim yok | Eğitim bilinmeyen | Doğrulama var | Doğrulama yok | Doğrulama bilinmeyen | Test var | Test yok | Test bilinmeyen |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, (name, _) in enumerate(classes):
        values = [str(column[idx]) for split in counts for column in split]
        report.append("| " + " | ".join([name, *values]) + " |")
    totals = [str(column.sum()) for split in counts for column in split]
    report.append("| **Toplam** | " + " | ".join(totals) + " |")
    report.extend(
        [
            "",
            "## Pozitif seçim yanlılığı ve dengeli kayıp kararı",
            "",
            "OpenMIC-2018'de bilinen etiketler arasında pozitif oranı gitar için %68,8, piyano için %69,0, vokal için %63,8 ve keman için %56,0'dır. "
            "Ağırlıksız ikili çapraz entropi kullanıldığında modeller belirsiz kesitlerde pozitif sınıfa yönelmekte ve yüksek yanlış pozitif üretmektedir. "
            "Bu nedenle eğitimde her sınıf için bilinen negatif/pozitif oranından hesaplanan `pos_weight = N_neg / N_pos` ağırlığı ve "
            "eğitim kümesi üzerinden hesaplanan Mel bandı standardizasyonu `(x - mean) / std` kullanılır.",
            "",
            "## Ortak ses dönüşümü",
            "",
            f"Kanalların ortalaması alınarak mono sinyal üretildi. Polifaz filtreyle {SAMPLE_RATE} Hz örnekleme hızına dönüştürüldü. "
            f"{FRAME} örnekli periyodik Hann penceresi ve {HOP} örnekli adım (20 ms) kullanıldı. "
            f"Doldurma yapılmadan güç spektrumu 0–11.025 Hz arası {BANDS} üçgen HTK Mel filtresinde toplandı. "
            "10 × log10 dönüşümünden önce güç için 1e-10 alt sınırı uygulandı. Her 10 saniyelik kesit 498 × 64 boyutunda tablo üretir.",
            "",
            "![Gitar etiketli eğitim kesitinin log-Mel spektrogramı](logMelExample.png)",
            "",
            "Kontrol edilen üç eğitim kesiti: " + ", ".join(examples) + ". "
            "Yeniden üretmek için proje Python ortamında `python -m src.data.inspectFeatures` çalıştırılır.",
        ]
    )
    path = docs / "openMicDataset.md"
    prefix, marker, _ = path.read_text(encoding="utf8").partition("<!-- featureAudit -->")
    if not marker:
        raise ValueError(f"Feature audit section is missing from {path}")
    section = ["## Odak sınıfların etiketleri ve ses dönüşümü", *report[1:]]
    section = [f"#{line}" if line.startswith("## ") and i else line for i, line in enumerate(section)]
    path.write_text(prefix + marker + "\n\n" + "\n".join(section) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
