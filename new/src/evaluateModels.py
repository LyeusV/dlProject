"""Choose thresholds on validation and evaluate locked models on official test."""
import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

from audioFeatures import log_mel
from experimentData import FOCUS, read_labels, split_keys
from readCache import ROOT, audio_path, read_cache
from trainModels import EXPERIMENT, InstrumentCnn, InstrumentLstm, InstrumentRnn

ARCHITECTURES = {"CNN": InstrumentCnn, "LSTM": InstrumentLstm, "RNN": InstrumentRnn}
DOCS = EXPERIMENT / "docs"
LOCK = DOCS / "validationThresholds.json"


def experiment_docs(width):
    return DOCS / "focus4" if width == 4 else DOCS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_checkpoints(project, classes, width, device):
    loaded, identities = {}, {}
    for arch, constructor in ARCHITECTURES.items():
        path = project / "models" / f"openMic{arch.title()}{width}cBest.pt"
        state = torch.load(path, weights_only=True, map_location="cpu")
        config = state["config"]
        if tuple(config["classes"]) != tuple(classes):
            raise ValueError(f"Unexpected class order in {path}")
        model = constructor(config["hidden"], width)
        model.load_state_dict(state["model"])
        loaded[arch] = model.to(device).eval()
        identities[arch] = dict(checkpoint=path.name, sha256=digest(path),
                                epoch=state["history"][-1]["epoch"], classes=list(classes))
        if project == EXPERIMENT and (
            config["labelPolicy"] != "unknownAsNegative" or
            config["featureCodeHash"] != digest(EXPERIMENT / "src/audioFeatures.py")
        ):
            raise ValueError(f"Feature or label policy mismatch in {path}")
    return loaded, identities


def load_locked(width, device):
    path = experiment_docs(width) / LOCK.name
    locked = json.loads(path.read_text(encoding="utf8"))
    classes = locked["models"]["CNN"]["classes"]
    models, identities = load_checkpoints(EXPERIMENT, classes, width, device)
    if locked["models"] != identities:
        raise ValueError("The checkpoint files differ from the validation lock")
    return models, identities, locked


def rank_counts(truth, scores):
    order = np.argsort(-scores, kind="stable")
    values = scores[order]
    ends = np.r_[np.flatnonzero(np.diff(values)), len(values) - 1]
    tp = np.cumsum(truth[order])[ends]
    return values[ends], tp, ends + 1 - tp


def threshold(truth, scores):
    if not truth.any() or truth.all():
        return 0.5
    values, tp, fp = rank_counts(truth, scores)
    candidates = np.unique(np.r_[0.35, values[(values >= 0.35) & (values <= 0.75)], 0.75])
    sizes = np.searchsorted(-values, -candidates, side="right")
    tp, fp = np.r_[0, tp][sizes], np.r_[0, fp][sizes]
    positives, negatives = truth.sum(), (~truth).sum()
    quality = 0.65 * (2 * tp / (tp + fp + positives))
    quality += 0.35 * (tp / positives + (negatives - fp) / negatives) / 2
    return float(candidates[np.flatnonzero(quality == quality.max())[-1]])


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def average(values):
    defined = [value for value in values if value is not None]
    return float(np.mean(defined)) if defined else None


def class_metrics(truth, scores, decision):
    tp = int((truth & decision).sum())
    tn = int((~truth & ~decision).sum())
    fp = int((~truth & decision).sum())
    fn = int((truth & ~decision).sum())
    ap = auc = None
    if len(truth) and tp + fn:
        _, ranked_tp, ranked_fp = rank_counts(truth, scores)
        recall = np.r_[0, ranked_tp / (tp + fn)]
        ap = float(np.diff(recall) @ (ranked_tp / (ranked_tp + ranked_fp)))
        if tn + fp:
            auc = float(np.trapezoid(recall, np.r_[0, ranked_fp / (tn + fp)]))
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, positive=tp+fn, negative=tn+fp,
                precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
                f1=ratio(2*tp, 2*tp+fp+fn), specificity=ratio(tn, tn+fp), ap=ap, auc=auc)


def evaluate(classes, truth, known, scores, thresholds):
    decisions = scores >= np.asarray(thresholds, dtype=scores.dtype)
    rows = {}
    for i, name in enumerate(classes):
        mask = known[:, i]
        rows[name] = class_metrics(truth[mask, i], scores[mask, i], decisions[mask, i])
    out = {"classes": rows}
    for group, names in (("all", classes), ("focus", FOCUS)):
        selected = [rows[name] for name in names]
        tp, fp, fn = (sum(row[k] for row in selected) for k in ("tp", "fp", "fn"))
        out[group] = dict(macroF1=average(row["f1"] for row in selected),
                          microF1=ratio(2*tp, 2*tp+fp+fn),
                          mAP=average(row["ap"] for row in selected))
    piano, guitar = (classes.index(name) for name in ("piano", "guitar"))
    paired = known[:, piano] & known[:, guitar]
    p, g = truth[:, piano], truth[:, guitar]
    dp, dg = decisions[:, piano], decisions[:, guitar]
    out["pianoGuitar"] = {
        name: {"count": int(mask.sum()), "total": int(subset.sum())}
        for name, subset, mask in (
            ("guitarFalseAlarm", paired & p & ~g, paired & p & ~g & dg),
            ("missedGuitar", paired & ~p & g, paired & ~p & g & ~dg),
            ("bothDetected", paired & p & g, paired & p & g & dp & dg),
        )
    }
    return out


def infer(keys, models, device, phase):
    if phase == "validation":
        cache = read_cache()

        def feature(key):
            shard, row = cache[key]
            return shard[row]
    else:
        def feature(key):
            return log_mel(audio_path(key))

    scores = {name: [] for name in models}
    with ThreadPoolExecutor(max_workers=6) as pool, torch.inference_mode():
        for start in range(0, len(keys), 32):
            chunk = keys[start:start+32]
            batch = torch.from_numpy(np.stack(list(pool.map(feature, chunk)))).to(device)
            for name, model in models.items():
                scores[name].append(model(batch).sigmoid().cpu().numpy())
            if start % 1024 == 0:
                print(f"{phase}: {start+len(chunk)}/{len(keys)}", flush=True)
    return {name: np.concatenate(batches) for name, batches in scores.items()}


def write_report(docs, phase, width, report):
    (docs / f"{phase}Metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    split_title = {"validation": "Doğrulama", "test": "Resmî test"}[phase]
    policy_titles = {"unknownAsNegative": "Bilinmeyen = 0", "knownOnly": "Özgün bilinen etiketler",
                     "previousKnown": "Önceki maskeli 4 sınıflı model",
                     "fullKnown": "20 sınıflı model · bilinen",
                     "fullUnknownAsNegative": "20 sınıflı model · bilinmeyen = 0"}
    lines = [f"# OpenMIC {width} sınıflı deney · {split_title}", "",
             f"Değerlendirilen kesit sayısı {report['clips']}. Skorlar sınıf başına kilitli eşiklerle hesaplandı.",
             "", "| Model | Puanlama | Sınıflar | Macro F1 | Micro F1 | mAP |",
             "|---|---|---|---:|---:|---:|"]
    for policy, results in report["results"].items():
        for model, metrics in results.items():
            for group in (("all", "focus") if width == 20 else ("focus",)):
                if group == "all" and policy == "previousKnown":
                    continue
                row = metrics[group]
                size = 20 if group == "all" else 4
                lines.append(f"| {model} | {policy_titles[policy]} | {size} | {row['macroF1']:.4f} | "
                             f"{row['microF1']:.4f} | {row['mAP']:.4f} |")
    lines.extend(["", "## Odak sınıfların F1 skorları", "",
                  "| Model | Puanlama | Gitar | Piyano | Keman | Vokal |",
                  "|---|---|---:|---:|---:|---:|"])
    for policy, results in report["results"].items():
        for model, metrics in results.items():
            scores = " | ".join(f"{metrics['classes'][name]['f1']:.4f}" for name in FOCUS)
            lines.append(f"| {model} | {policy_titles[policy]} | {scores} |")
    lines.extend(["", "## İki etiketi de bilinen piyano ve gitar kesitleri", "",
                  "| Model | Yanlış gitar uyarısı | Kaçırılan gitar | İkisi de bulundu |",
                  "|---|---:|---:|---:|"])
    for policy in ("knownOnly", "previousKnown", "fullKnown"):
        if policy not in report["results"]:
            continue
        for model, metrics in report["results"][policy].items():
            counts = [f"{row['count']}/{row['total']}" for row in metrics["pianoGuitar"].values()]
            lines.append(f"| {model} ({policy_titles[policy]}) | " + " | ".join(counts) + " |")
    lines.extend(["", f"[Sınıf bazında metrikler ve karışıklık matrisleri]({phase}Metrics.json)",
                  "", "Bilinmeyen = 0 puanlaması deney varsayımına dayanır. Özgün bilinen etiketler, OpenMIC'te yanıt birleştirilmiş çiftleri içerir.",
                  "Maskeli dört sınıflı model farklı etiket kuralı ve eğitim kapsamı kullanır."])
    (docs / f"{phase}Results.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def plot_test(docs, classes, truth, mask, scores, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(docs / "testFigures.pdf") as pdf:
        for policy in ("unknownAsNegative", "knownOnly"):
            rows = results[policy]
            for arch, metrics in rows.items():
                for start in range(0, len(classes), 5):
                    fig, axes = plt.subplots(min(5, len(classes)-start), 2, figsize=(8.3, 11.7),
                                             layout="constrained", squeeze=False)
                    fig.suptitle(f"{arch} · {policy}")
                    for i, (roc, matrix) in enumerate(axes, start):
                        name = classes[i]
                        row = metrics["classes"][name]
                        used = mask[:, i] if policy == "knownOnly" else slice(None)
                        if row["auc"] is not None:
                            _, tp, fp = rank_counts(truth[used, i], scores[arch][used, i])
                            roc.plot(np.r_[0, fp / row["negative"]], np.r_[0, tp / row["positive"]])
                        roc.plot([0, 1], [0, 1], linestyle=":", color="gray")
                        roc.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate",
                                ylabel="True positive rate", title=f"{name} · AUC {row['auc'] if row['auc'] is None else format(row['auc'], '.3f')}")
                        counts = [[row["tn"], row["fp"]], [row["fn"], row["tp"]]]
                        matrix.imshow(counts, cmap="Blues")
                        matrix.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Absent", "Present"],
                                   yticklabels=["Absent", "Present"], xlabel="Predicted", ylabel="Label")
                        for r in range(2):
                            for c in range(2):
                                val = counts[r][c]
                                matrix.text(c, r, str(val), ha="center", va="center",
                                            color="white" if val > max(map(max, counts))/2 else "black")
                    pdf.savefig(fig)
                    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("validation", "test"))
    parser.add_argument("--width", type=int, choices=(4, 20), default=20)
    args = parser.parse_args()
    phase, width = args.phase, args.width
    docs = experiment_docs(width)
    docs.mkdir(exist_ok=True)
    lock_path = docs / LOCK.name
    classes, lookup, targets, known = read_labels()
    full_classes = classes
    full_focus_cols = [classes.index(name) for name in FOCUS]
    if width == 4:
        classes = list(FOCUS)
        targets, known = targets[:, full_focus_cols], known[:, full_focus_cols]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if phase == "test":
        models, identities, locked = load_locked(width, device)
        if identities["CNN"]["classes"] != classes:
            raise ValueError("Validation lock class order differs from the dataset")
    else:
        models, identities = load_checkpoints(EXPERIMENT, classes, width, device)
    full_models = {}
    if width == 4:
        full_models, full_ids, full_lock = load_locked(20, device)
        if full_ids["CNN"]["classes"] != full_classes:
            raise ValueError("20-class validation lock class order differs from the dataset")
    old_models, old_id = load_checkpoints(ROOT, FOCUS, 4, device)
    old_lock = json.loads((ROOT / "docs/validationThresholds.json").read_text())
    for arch, identity in old_id.items():
        if identity["sha256"] != old_lock[arch]["model"]["sha256"] or identity["classes"] != old_lock[arch]["classes"]:
            raise ValueError(f"Previous checkpoint differs from the threshold lock: {arch}")
    keys = split_keys(phase)
    if phase == "test":
        official = (ROOT / "dataset/openmic-2018/partitions/split01_test.csv").read_text().splitlines()
        if sorted(keys) != sorted(official):
            raise ValueError("Prepared test manifest differs from the official one")
    indices = [lookup[key] for key in keys]
    truth, mask = targets[indices], known[indices]
    scores = infer(keys, {**models, **{name+"Old": model for name, model in old_models.items()},
                          **{name+"Full": model for name, model in full_models.items()}}, device, phase)
    if phase == "validation":
        locked = {"models": identities, "thresholds": {
            name: [threshold(truth[:, i], scores[name][:, i]) for i in range(len(classes))]
            for name in models}}
    results = {"unknownAsNegative": {}, "knownOnly": {}, "previousKnown": {}}
    comparison_models = {"previousKnown": old_id}
    if width == 4:
        results.update(fullUnknownAsNegative={}, fullKnown={})
        comparison_models["full"] = full_ids
    focus_cols = [classes.index(name) for name in FOCUS]
    for name in models:
        th = locked["thresholds"][name]
        results["unknownAsNegative"][name] = evaluate(classes, truth, np.ones_like(mask), scores[name], th)
        results["knownOnly"][name] = evaluate(classes, truth, mask, scores[name], th)
        results["previousKnown"][name] = evaluate(FOCUS, truth[:, focus_cols], mask[:, focus_cols],
                                                  scores[name+"Old"], old_lock[name]["thresholds"])
        if width == 4:
            full_scores = scores[name+"Full"][:, full_focus_cols]
            full_thresholds = [full_lock["thresholds"][name][i] for i in full_focus_cols]
            results["fullUnknownAsNegative"][name] = evaluate(classes, truth, np.ones_like(mask),
                                                              full_scores, full_thresholds)
            results["fullKnown"][name] = evaluate(classes, truth, mask, full_scores, full_thresholds)
    if phase == "validation":
        temporary = lock_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(locked, indent=2) + "\n", encoding="utf8")
        temporary.replace(lock_path)
    write_report(docs, phase, width, {"clips": len(keys), "models": identities,
                                      "comparisonModels": comparison_models,
                                      "thresholds": locked["thresholds"], "results": results})
    if phase == "test":
        plot_test(docs, classes, truth, mask, scores, results)


if __name__ == "__main__":
    main()
