import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from audioFeatures import BANDS, FRAME, HOP, SAMPLE_RATE, log_mel


def main():
    root = Path(__file__).resolve().parents[1]
    data = root / "dataset/openmic-2018"
    docs = root / "docs"
    classes = sorted(json.loads((data / "class-map.json").read_text()).items(), key=lambda item: item[1])
    with np.load(data / "openmic-2018.npz", allow_pickle=True, encoding="latin1") as labels:
        indices = {key: i for i, key in enumerate(labels["sample_key"])}
        known = labels["Y_mask"]
        positive = labels["Y_true"] >= 0.5

    counts = []
    for split in ("train", "validation"):
        keys = (root / "dataset/preparedSplits" / f"{split}.csv").read_text().splitlines()
        rows = [indices[key] for key in keys]
        pos = (known[rows] & positive[rows]).sum(axis=0)
        neg = (known[rows] & ~positive[rows]).sum(axis=0)
        counts.append((pos, neg, len(rows) - pos - neg))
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
        observed = {name: bool(positive[indices[example], i]) for name, i in classes
                    if known[indices[example], i]}
        print(example, features.shape, observed)
        if example == key:
            if observed != {"guitar": True, "clarinet": False, "flute": False}:
                raise ValueError("NPZ labels disagree with audited CSV example")
            fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
            end = (features.shape[0] * HOP) / SAMPLE_RATE
            plot = ax.imshow(features.T, origin="lower", aspect="auto",
                             extent=(0, end, -0.5, BANDS - 0.5), cmap="magma")
            ax.set(xlabel="Zaman (s)", ylabel="Mel bandı", title=f"{key}  ·  Gitar var, flüt ve klarnet yok")
            fig.colorbar(plot, ax=ax, label="Log-Mel gücü (dB)")
            fig.savefig(docs / "logMelExample.png", dpi=150)
            plt.close(fig)

    report = [
        "# Ses girdisi ve etiket kontrolü", "",
        "Kaynaklar OpenMIC-2018 v1.0.0 ses dosyaları, NPZ, sınıf haritası ve yerel bölüm listeleridir. "
        "Tabloda sayım birimi kesit-sınıf çiftidir. Maskesi açık hücrelerde 0,5 ve üzeri skor pozitif sayıldı.",
        "", "| Sınıf | Eğitim var | Eğitim yok | Eğitim bilinmeyen | Doğrulama var | Doğrulama yok | Doğrulama bilinmeyen |",
        "|---|---:|---:|---:|---:|---:|---:|"
    ]
    for name, i in classes:
        values = [str(column[i]) for split in counts for column in split]
        report.append("| " + " | ".join([name, *values]) + " |")
    totals = [str(column.sum()) for split in counts for column in split]
    report.append("| **Toplam** | " + " | ".join(totals) + " |")
    report.extend(["", "## Ortak ses dönüşümü", "",
        f"Kanalların ortalaması alınarak mono sinyal üretildi. Polifaz filtreyle {SAMPLE_RATE} Hz örnekleme hızına dönüştürüldü. "
        f"{FRAME} örnekli periyodik Hann penceresi ve {HOP} örnekli adım (20 ms) kullanıldı. "
        f"Doldurma yapılmadan güç spektrumu 0–11.025 Hz arası {BANDS} üçgen HTK Mel filtresinde toplandı. "
        "10 × log10 dönüşümünden önce güç için 1e-10 alt sınırı uygulandı. Her zaman adımı 64 değer içerir. "
        "Bu ayarlar iki mimarinin aynı girdiyi kullanması için başlangıç seçimi olarak belirlendi.",
        "", "![Gitar etiketli eğitim kesitinin log-Mel spektrogramı](logMelExample.png)", "",
        "Açık renk ilgili zaman ve frekans bandındaki daha yüksek gücü gösterir. Etiketler kesitin tamamına aittir. "
        "Grafikteki her bölgeyi belirli bir enstrümana atayamayız.",
        "", "Kontrol edilen üç eğitim kesiti: " + ", ".join(examples) + ". "
        "Üçünde de çıktı 498 × 64 ve tüm değerler sonludur. Görseldeki kesitin NPZ hedefleri ve maskesi toplu CSV incelemesiyle uyuştu. "
        "Yeniden üretmek için bölüm listelerini hazırladıktan sonra proje Python ortamında `python src/inspectFeatures.py` çalıştırılır. "
        "Gerekli paketler NumPy, SciPy, SoundFile ve Matplotlib’dir."])
    (docs / "featureAudit.md").write_text("\n".join(report) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
