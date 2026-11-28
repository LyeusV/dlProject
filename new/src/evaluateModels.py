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
        if width == 20 and (
            config["labelPolicy"] != "unknownAsNegative" or
            config["featureCodeHash"] != digest(EXPERIMENT / "src/audioFeatures.py")
        ):
            raise ValueError(f"Feature or label policy mismatch in {path}")
    return loaded, identities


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


def write_report(phase, report):
    (DOCS / f"{phase}Metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    lines = [f"# OpenMIC 20-class experiment · {phase}", "", f"Clips: {report['clips']}", "",
             "| Model | Scoring | Classes | Macro F1 | Micro F1 | mAP |",
             "|---|---|---|---:|---:|---:|"]
    for policy, results in report["results"].items():
        for model, metrics in results.items():
            for group in ("all", "focus"):
                if group == "all" and policy == "previousKnown":
                    continue
                row = metrics[group]
                lines.append(f"| {model} | {policy} | {group} | {row['macroF1']:.4f} | "
                             f"{row['microF1']:.4f} | {row['mAP']:.4f} |")
    lines.extend(["", "Per-class support, metrics and confusion matrices are in the JSON report.",
                  "Unknown-as-negative results use assumed labels. Known results use original annotations.",
                  "Both class count and training coverage changed relative to the previous four-class run."])
    (DOCS / f"{phase}Results.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("validation", "test"))
    phase = parser.parse_args().phase
    classes, lookup, targets, known = read_labels()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, identities = load_checkpoints(EXPERIMENT, classes, 20, device)
    if phase == "test":
        locked = json.loads(LOCK.read_text(encoding="utf8"))
        if locked["models"] != identities:
            raise ValueError("The checkpoint files differ from the validation lock")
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
    scores = infer(keys, {**models, **{name+"4c": model for name, model in old_models.items()}},
                   device, phase)
    if phase == "validation":
        locked = {"models": identities, "thresholds": {
            name: [threshold(truth[:, i], scores[name][:, i]) for i in range(len(classes))]
            for name in models}}
    results = {"unknownAsNegative": {}, "knownOnly": {}, "previousKnown": {}}
    focus_cols = [classes.index(name) for name in FOCUS]
    for name in models:
        th = locked["thresholds"][name]
        results["unknownAsNegative"][name] = evaluate(classes, truth, np.ones_like(mask), scores[name], th)
        results["knownOnly"][name] = evaluate(classes, truth, mask, scores[name], th)
        results["previousKnown"][name] = evaluate(FOCUS, truth[:, focus_cols], mask[:, focus_cols],
                                                  scores[name+"4c"], old_lock[name]["thresholds"])
    if phase == "validation":
        temporary = LOCK.with_suffix(".tmp")
        temporary.write_text(json.dumps(locked, indent=2) + "\n", encoding="utf8")
        temporary.replace(LOCK)
    write_report(phase, {"clips": len(keys), "models": identities, "thresholds": locked["thresholds"],
                         "results": results})


if __name__ == "__main__":
    main()
