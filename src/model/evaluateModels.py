"""Select validation thresholds and evaluate frozen 4-class models on official test clips."""
import hashlib
import json
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"

from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import torch

from src.data.audioFeatures import TARGET_CLASSES
from src.data.prepareFeatures import audio_path, feature_hash, log_mel, read_cache
from src.model.train.trainLstm import DATA, ROOT, InstrumentCnn, InstrumentLstm, InstrumentRnn

MODELS = {
    "RNN": ("openMicRnn4c", InstrumentRnn),
    "LSTM": ("openMicLstm4c", InstrumentLstm),
    "CNN": ("openMicCnn4c", InstrumentCnn),
}
LOCK = ROOT / "docs/model/validationThresholds.json"


def rank_counts(target, score):
    order = np.argsort(-score, kind="stable")
    sorted_scores = score[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(score) - 1]
    tp = np.cumsum(target[order])[ends]
    return sorted_scores[ends], tp, ends + 1 - tp


def select_balanced_threshold(y_true, probs):
    """Select threshold maximizing macro-average of Positive F1 and Negative Specificity-F1, with [0.35, 0.75] bounds."""
    values, tp, fp = rank_counts(y_true, probs)
    pos_total = y_true.sum()
    neg_total = (~y_true).sum()
    fn = pos_total - tp
    tn = neg_total - fp
    f1_pos = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    tpr = tp / max(pos_total, 1)
    tnr = tn / max(neg_total, 1)
    balanced_score = 0.65 * f1_pos + 0.35 * (0.5 * (tpr + tnr))
    valid = (values >= 0.35) & (values <= 0.75)
    if valid.any():
        idx = np.flatnonzero(valid)[np.argmax(balanced_score[valid])]
    else:
        idx = int(np.argmax(balanced_score))
    return float(np.clip(values[idx], 0.35, 0.75))


def main(phase):
    lock = {} if phase == "select" else json.loads(LOCK.read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = list(TARGET_CLASSES)
    mapping = json.loads((DATA / "class-map.json").read_text())
    columns = [mapping[name] for name in classes]
    models = {}
    identifiers = {}
    for name, (run, constructor) in MODELS.items():
        path = ROOT / "models" / f"{run}Best.pt"
        state = torch.load(path, weights_only=True, map_location="cpu")
        config = state["config"]
        if config["classes"] != classes or config["featureCodeHash"] != feature_hash():
            raise ValueError("Class order or feature implementation changed")
        best_ep = max(state["history"], key=lambda h: h["macroF1"])["epoch"]
        identifiers[name] = dict(
            checkpoint=path.name,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            epoch=best_ep,
        )
        if phase == "test" and (lock[name]["model"] != identifiers[name] or lock[name]["classes"] != classes):
            raise ValueError("Frozen model or class order mismatch")
        model = constructor(config["hidden"], len(classes))
        model.load_state_dict(state["model"])
        models[name] = model.to(device).eval()

    with np.load(DATA / "openmic-2018.npz", allow_pickle=True, encoding="latin1") as labels:
        index = {k: i for i, k in enumerate(labels["sample_key"])}
        all_masks = labels["Y_mask"][:, columns]
        all_truth = labels["Y_true"][:, columns] >= 0.5

    if phase == "select":
        cache = read_cache()
        raw_keys = (ROOT / "dataset/preparedSplits/validation.csv").read_text().splitlines()
        def feature(key):
            shard, row = cache[key]
            return shard[row]
    else:
        raw_keys = (DATA / "partitions/split01_test.csv").read_text().splitlines()
        def feature(key):
            return log_mel(audio_path(key))

    raw_rows = [index[k] for k in raw_keys]
    keep = all_masks[raw_rows].any(axis=1)
    keys = [k for k, u in zip(raw_keys, keep) if u]
    rows = [index[k] for k in keys]
    known = all_masks[rows]
    truth = all_truth[rows]

    scores = {name: [] for name in models}
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(keys), 32):
            batch = torch.from_numpy(np.stack(list(pool.map(feature, keys[start : start + 32])))).to(device)
            for name, model in models.items():
                scores[name].append(model(batch).sigmoid().cpu().numpy())

    if phase == "select":
        report_val = [
            "# Odak sınıflar için doğrulama sonuçları (RNN, LSTM, CNN)",
            "",
            f"Doğrulama kümesinde en az bir hedef etiketi bilinen {len(keys)} kesit ({known.sum()} bilinen kesit-sınıf çifti) değerlendirildi. "
            "Tablo hem standart 0,5 eşiğindeki hem de dengeli doğrulama eşiklerindeki F1 ve özgüllük (Specificity = TN / (TN + FP)) değerlerini gösterir.",
            "",
            "| Model | En iyi epoch | Macro F1 (@0,5) | Macro F1 (Seçilen eşik) | Ortalama Özgüllük (TNR) |",
            "|---|---:|---:|---:|---:|",
        ]
        per_class_lines = [
            "",
            "## Sınıf bazında doğrulama performansı (Seçilen eşiklerle)",
            "",
            "| Model | Sınıf | Eşik | Bilinen | Precision | Recall | F1 | Özgüllük (TNR) | TN | FP | FN | TP |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, batches in scores.items():
            probabilities = np.concatenate(batches)
            thresholds = []
            f1_05, f1_tuned, tnrs = [], [], []
            for i, cls_name in enumerate(classes):
                mask = known[:, i]
                y = truth[mask, i]
                th = select_balanced_threshold(y, probabilities[mask, i])
                thresholds.append(round(th, 4))
                p05 = probabilities[mask, i] >= 0.5
                pt = probabilities[mask, i] >= th
                tp05 = (p05 & y).sum()
                f1_05.append(2 * tp05 / max(p05.sum() + y.sum(), 1))
                tp = int((pt & y).sum())
                fp = int((pt & ~y).sum())
                fn = int((~pt & y).sum())
                tn = int((~pt & ~y).sum())
                prec = tp / max(tp + fp, 1)
                rec = tp / max(tp + fn, 1)
                f1 = 2 * tp / max(2 * tp + fp + fn, 1)
                tnr = tn / max(tn + fp, 1)
                f1_tuned.append(f1)
                tnrs.append(tnr)
                per_class_lines.append(
                    f"| {name} | {cls_name} | {th:.4f} | {len(y)} | {prec:.4f} | {rec:.4f} | {f1:.4f} | {tnr:.4f} | {tn} | {fp} | {fn} | {tp} |"
                )
            lock[name] = dict(model=identifiers[name], classes=classes, thresholds=thresholds)
            report_val.append(
                f"| {name} | {identifiers[name]['epoch']} | {np.mean(f1_05):.4f} | {np.mean(f1_tuned):.4f} | {np.mean(tnrs):.4f} |"
            )
        LOCK.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf8")
        (ROOT / "docs/model/modelValidation.md").write_text("\n".join(report_val + per_class_lines) + "\n", encoding="utf8")
        print("Validation thresholds and docs/model/modelValidation.md saved.")
        return
    report_test(classes, scores, lock, truth, known)


def report_test(classes, scores, lock, truth, known):
    report = [
        "# Resmî OpenMIC test sonuçları (Gitar, Piyano, Keman, Vokal)",
        "",
        f"En az bir hedef sınıfı bilinen {len(truth)} resmî test kesiti ({known.sum()} bilinen kesit-sınıf çifti). "
        "Her model için sınıf eşikleri doğrulama kümesinde F1 ve özgüllük dengesini en yükseğe çıkaracak şekilde seçildi ve testte sabit tutuldu.",
        "",
        "[Sabit eşikler ve model kayıtları](validationThresholds.json) · [Doğrulama karşılaştırması](modelValidation.md) · [ROC ve karışıklık matrisleri](testFigures.pdf)",
        "",
        "| Model | Macro F1 | Micro F1 | mAP | Ortalama AUC | Accuracy | Ortalama Özgüllük (TNR) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    details = []
    with PdfPages(ROOT / "docs/model/testFigures.pdf") as pdf:
        for name, batches in scores.items():
            probabilities = np.concatenate(batches)
            thresholds = np.array(lock[name]["thresholds"])
            decisions = probabilities >= thresholds
            details.extend(
                [
                    "",
                    f"## {name}",
                    "",
                    "| Sınıf | Eşik | Bilinen | Precision | Recall | F1 | AP | AUC | Özgüllük (TNR) | TN | FP | FN | TP |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            f1s, aps, aucs, tnrs, counts = [], [], [], [], []
            fig, axes = plt.subplots(4, 2, figsize=(8, 11), layout="constrained")
            fig.suptitle(f"{name} · OpenMIC resmî test (4 odak sınıf)")
            for i, instrument in enumerate(classes):
                roc, matrix = axes[i]
                mask = known[:, i]
                y, p = truth[mask, i], decisions[mask, i]
                tp, fp, fn, tn = (int(a.sum()) for a in (p & y, p & ~y, ~p & y, ~p & ~y))
                counts.append((tp, fp, fn, tn))
                precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
                f1 = 2 * tp / max(2 * tp + fp + fn, 1)
                tnr = tn / max(tn + fp, 1)
                _, hits, false_hits = rank_counts(y, probabilities[mask, i])
                ap = np.sum(np.diff(np.r_[0, hits]) * hits / (hits + false_hits)) / max(y.sum(), 1)
                tpr = np.r_[0, hits / y.sum()]
                fpr = np.r_[0, false_hits / (~y).sum()]
                auc = float(np.trapezoid(tpr, fpr))
                roc.plot(fpr, tpr, lw=1.5)
                roc.plot([0, 1], [0, 1], "k:", linewidth=0.7)
                roc.set(
                    title=f"{instrument} · AUC {auc:.3f} · F1 {f1:.3f}",
                    xlabel="Yanlış pozitif oranı (FPR)",
                    ylabel="Doğru pozitif oranı (TPR)",
                )
                cells = np.array([[tn, fp], [fn, tp]])
                matrix.imshow(cells, cmap="Blues", vmin=0)
                for (r, c), n in np.ndenumerate(cells):
                    matrix.text(
                        c,
                        r,
                        str(n),
                        ha="center",
                        va="center",
                        color="white" if n > cells.max() * 0.6 else "black",
                    )
                matrix.set(
                    xticks=[0, 1],
                    yticks=[0, 1],
                    xticklabels=["Yok", "Var"],
                    yticklabels=["Yok", "Var"],
                    xlabel="Tahmin",
                    ylabel="Gerçek",
                )
                f1s.append(f1)
                aps.append(ap)
                aucs.append(auc)
                tnrs.append(tnr)
                details.append(
                    f"| {instrument} | {thresholds[i]:.4f} | {len(y)} | {precision:.4f} | {recall:.4f} | {f1:.4f} | "
                    f"{ap:.4f} | {auc:.4f} | {tnr:.4f} | {tn} | {fp} | {fn} | {tp} |"
                )
            pdf.savefig(fig)
            plt.close(fig)
            tp, fp, fn, tn = np.sum(counts, axis=0)
            report.append(
                f"| {name} | {np.mean(f1s):.4f} | {2*tp/(2*tp+fp+fn):.4f} | {np.mean(aps):.4f} | "
                f"{np.mean(aucs):.4f} | {(tp+tn)/known.sum():.4f} | {np.mean(tnrs):.4f} |"
            )
    (ROOT / "docs/model/testResults.md").write_text("\n".join(report + details) + "\n", encoding="utf8")
    print("\n".join(report[-3:]))


if __name__ == "__main__":
    if sys.argv[1:] not in (["select"], ["test"]):
        raise SystemExit("Usage: evaluateModels.py select|test")
    main(sys.argv[1])
