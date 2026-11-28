"""Isolated 20-class masked + normalized experiment in try/ directory."""
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
TRY_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.audioFeatures import BANDS, FRAME, HOP, SAMPLE_RATE, TARGET_CLASSES, log_mel
from src.model.evaluateModels import rank_counts, select_balanced_threshold
from src.data.prepareFeatures import DATA, audio_path, read_cache
from src.model.train.trainLstm import InstrumentCnn, InstrumentLstm, InstrumentRnn

ARCHITECTURES = {
    "RNN": InstrumentRnn,
    "LSTM": InstrumentLstm,
    "CNN": InstrumentCnn,
}
FOCUS = list(TARGET_CLASSES)


class Clips(Dataset):
    def __init__(self, keys, features, targets, masks, augment=False):
        self.keys = keys
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)
        self.masks = torch.tensor(masks, dtype=torch.bool)
        self.augment = augment

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        x = self.features[index]
        if self.augment:
            x = x.clone()
            t0 = torch.randint(0, max(1, x.shape[0] - 48), (1,)).item()
            x[t0 : t0 + 48, :] = 0.0
            f0 = torch.randint(0, max(1, x.shape[1] - 8), (1,)).item()
            x[:, f0 : f0 + 8] = 0.0
        return x, self.targets[index], self.masks[index]


def load_split(split, lookup, targets, masks, seed, cache):
    path = ROOT / "dataset/preparedSplits" / f"{split}.csv"
    keys = path.read_text(encoding="utf8").splitlines()
    random.Random(seed).shuffle(keys)
    rows = [lookup[key] for key in keys]
    features = np.stack([cache[key][0][cache[key][1]] for key in keys]).astype(np.float32)
    return keys, features, targets[rows], masks[rows]


def run_epoch(model, loader, device, pos_weight, optimizer=None):
    model.train(optimizer is not None)
    loss_sum = 0.0
    known_count = 0
    num_classes = len(pos_weight)
    totals = torch.zeros(3, num_classes, device=device)
    with torch.set_grad_enabled(optimizer is not None):
        for features, targets, mask in loader:
            logits = model(features.to(device))
            targets, mask = targets.to(device), mask.to(device)
            loss_matrix = nn.functional.binary_cross_entropy_with_logits(
                logits, targets, pos_weight=pos_weight, reduction="none"
            )
            masked_loss = loss_matrix[mask]
            count = mask.sum().item()
            if optimizer is not None and count > 0:
                optimizer.zero_grad()
                masked_loss.mean().backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
            loss_sum += masked_loss.sum().item()
            known_count += count
            prediction = logits.detach() >= 0.0
            truth = targets >= 0.5
            totals += torch.stack(
                [
                    (prediction & truth & mask).sum(0),
                    (prediction & ~truth & mask).sum(0),
                    (~prediction & truth & mask).sum(0),
                ]
            )
    tp, fp, fn = totals
    present = tp + fn > 0
    f1_all = (2 * tp[present] / (2 * tp + fp + fn)[present]).mean().item()
    return loss_sum / max(known_count, 1), f1_all


def train_and_evaluate():
    models_dir = TRY_DIR / "models"
    docs_dir = TRY_DIR / "docs"
    models_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)

    t0 = time.perf_counter()
    cache = read_cache()
    mapping = json.loads((DATA / "class-map.json").read_text(encoding="utf8"))
    classes = sorted(mapping, key=mapping.get)
    focus_cols = [classes.index(c) for c in FOCUS]

    with np.load(DATA / "openmic-2018.npz", allow_pickle=True, encoding="latin1") as archive:
        lookup = {k: i for i, k in enumerate(archive["sample_key"])}
        targets = archive["Y_true"].astype(np.float32)
        masks = archive["Y_mask"].astype(bool)

    tr_keys, tr_feat, tr_y, tr_m = load_split("train", lookup, targets, masks, seed, cache)
    va_keys, va_feat, va_y, va_m = load_split("validation", lookup, targets, masks, seed, cache)
    mean = torch.from_numpy(tr_feat.mean(axis=(0, 1)))
    std = torch.from_numpy(tr_feat.std(axis=(0, 1)) + 1e-6)

    pos_counts = ((tr_y >= 0.5) & tr_m).sum(axis=0).astype(np.float32)
    neg_counts = ((tr_y < 0.5) & tr_m).sum(axis=0).astype(np.float32)
    pos_weight_np = neg_counts / np.maximum(pos_counts, 1.0)
    print(f"Loaded 12,006 train & 2,906 val clips in {time.perf_counter()-t0:.2f}s")

    train_ds = Clips(tr_keys, tr_feat, tr_y, tr_m, augment=True)
    val_ds = Clips(va_keys, va_feat, va_y, va_m, augment=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pos_weight = torch.tensor(pos_weight_np, dtype=torch.float32, device=device)

    epochs = 35
    patience = 10
    batch_size = 32
    hidden = 64
    lr = 0.001

    trained_models = {}
    val_thresholds = {}
    val_summary = {}

    for arch, constructor in ARCHITECTURES.items():
        best_path = models_dir / f"openMic{arch.title()}20cMaskedBest.pt"
        latest_path = models_dir / f"openMic{arch.title()}20cMaskedLatest.pt"
        torch.manual_seed(seed)
        model = constructor(hidden, len(classes), mean=mean, std=std).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        history, best_score, stale = [], -1.0, 0
        print(f"\n--- Training {arch} (20-class masked + normalized) ---")
        for ep in range(1, epochs + 1):
            ep_start = time.perf_counter()
            gen = torch.Generator().manual_seed(seed + ep)
            tr_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)
            tr_loss, _ = run_epoch(model, tr_loader, device, pos_weight, optimizer)
            scheduler.step()
            va_loss, score = run_epoch(model, DataLoader(val_ds, batch_size=batch_size), device, pos_weight)
            improved = score > best_score
            stale = 0 if improved else stale + 1
            best_score = max(score, best_score)
            elapsed = time.perf_counter() - ep_start
            history.append(
                dict(
                    epoch=ep,
                    trainLoss=tr_loss,
                    validationLoss=va_loss,
                    macroF1=score,
                    seconds=elapsed,
                )
            )
            state = dict(
                config=dict(
                    hidden=hidden,
                    lr=lr,
                    batchSize=batch_size,
                    seed=seed,
                    patience=patience,
                    classes=classes,
                    threshold=0.5,
                    architecture=f"{arch}-20c-masked-norm",
                    posWeight=pos_weight_np.tolist(),
                    sampleRate=SAMPLE_RATE,
                    frame=FRAME,
                    hop=HOP,
                    bands=BANDS,
                ),
                history=history,
                model=model.state_dict(),
                bestScore=best_score,
                stale=stale,
            )
            if improved:
                torch.save(state, best_path)
            torch.save(state, latest_path)
            if ep % 5 == 0 or improved or ep == epochs:
                print(f"  Epoch {ep:02d}: tr_loss={tr_loss:.4f} val_loss={va_loss:.4f} val_20c_F1={score:.4f} ({elapsed:.1f}s)", flush=True)
            if stale >= patience:
                print(f"  Early stopping at epoch {ep}.")
                break

        best_state = torch.load(best_path, map_location="cpu", weights_only=True)
        model.load_state_dict(best_state["model"])
        model.to(device).eval()
        trained_models[arch] = model

        # Compute validation probabilities and select balanced thresholds per class
        with torch.inference_mode():
            val_probs = np.concatenate([
                model(bx.to(device)).sigmoid().cpu().numpy()
                for bx, _, _ in DataLoader(val_ds, batch_size=64)
            ])
        va_truth = va_y >= 0.5
        ths = []
        f1_20, f1_4 = [], []
        for i in range(len(classes)):
            m = va_m[:, i]
            y = va_truth[m, i]
            th = select_balanced_threshold(y, val_probs[m, i])
            ths.append(round(th, 4))
            p = val_probs[m, i] >= th
            tp = (p & y).sum()
            f1 = 2 * tp / max(p.sum() + y.sum(), 1)
            f1_20.append(f1)
            if i in focus_cols:
                f1_4.append(f1)
        val_thresholds[arch] = ths
        best_ep = max(best_state["history"], key=lambda h: h["macroF1"])["epoch"]
        val_summary[arch] = dict(epoch=best_ep, val20F1=float(np.mean(f1_20)), val4F1=float(np.mean(f1_4)))
        print(f"  {arch} Best Ep {best_ep}: Val 20-class F1 = {np.mean(f1_20):.4f} | Val 4-focus F1 = {np.mean(f1_4):.4f}")

    (docs_dir / "validationThresholds.json").write_text(
        json.dumps({"classes": classes, "thresholds": val_thresholds, "summary": val_summary}, indent=2) + "\n",
        encoding="utf8",
    )

    # Evaluate on official test set (5,085 clips)
    print("\n--- Evaluating on Official Test Set (5,085 clips) ---")
    test_keys = (DATA / "partitions/split01_test.csv").read_text(encoding="utf8").splitlines()
    test_rows = [lookup[k] for k in test_keys]
    test_known = masks[test_rows]
    test_truth = targets[test_rows] >= 0.5

    test_scores = {arch: [] for arch in ARCHITECTURES}
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(test_keys), 32):
            batch = torch.from_numpy(
                np.stack(list(pool.map(lambda k: log_mel(audio_path(k)), test_keys[start : start + 32])))
            ).to(device)
            for arch, model in trained_models.items():
                test_scores[arch].append(model(batch).sigmoid().cpu().numpy())

    report_lines = [
        "# Yeni Mimariyle 20 Sınıflı Maskeli Eğitim (`try/`) vs. Diğer Kategoriler",
        "",
        "12.006 eğitim, 2.906 doğrulama ve 5.085 resmî test kesitinin tamamında 2. aşama mimarisi "
        "(gömülü Mel standardizasyonu `(x - mean) / std`, bilinen etiketlerden `pos_weight = N_neg / N_pos`, "
        "`BatchNorm2d`/`LayerNorm`, `SpecAugment` ve `Attention + Mean + Max` havuzlaması) ve **`Y_mask` maskeli kayıp** ile eğitildi.",
        "",
        "## Resmî Test Kümesi Özet Karşılaştırması (5.085 Kesit)",
        "",
        "| Model | 20 Sınıf Macro F1 | 20 Sınıf mAP | 4 Odak Sınıf Macro F1 | 4 Odak Sınıf mAP | 4 Odak Sınıf Özgüllük (TNR) | Gitar F1 | Piyano F1 | Keman F1 | Vokal F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for arch in ("CNN", "LSTM", "RNN"):
        probs = np.concatenate(test_scores[arch])
        ths = np.array(val_thresholds[arch])
        dec = probs >= ths
        f1_all, ap_all = [], []
        f1_foc, ap_foc, tnr_foc = {}, [], []
        for i, cls_name in enumerate(classes):
            m = test_known[:, i]
            y = test_truth[m, i]
            p = dec[m, i]
            tp = int((p & y).sum())
            fp = int((p & ~y).sum())
            fn = int((~p & y).sum())
            tn = int((~p & ~y).sum())
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            tnr = tn / max(tn + fp, 1)
            _, hits, false_hits = rank_counts(y, probs[m, i])
            ap = float(np.sum(np.diff(np.r_[0, hits]) * hits / (hits + false_hits)) / max(y.sum(), 1))
            f1_all.append(f1)
            ap_all.append(ap)
            if cls_name in FOCUS:
                f1_foc[cls_name] = f1
                ap_foc.append(ap)
                tnr_foc.append(tnr)
        line = (
            f"| **{arch} (20c Yeni Mimari)** | {np.mean(f1_all):.4f} | {np.mean(ap_all):.4f} | "
            f"**{np.mean(list(f1_foc.values())):.4f}** | **{np.mean(ap_foc):.4f}** | {np.mean(tnr_foc):.4f} | "
            f"{f1_foc['guitar']:.4f} | {f1_foc['piano']:.4f} | {f1_foc['violin']:.4f} | {f1_foc['voice']:.4f} |"
        )
        report_lines.append(line)
        print(line)

    (docs_dir / "testResults.md").write_text("\n".join(report_lines) + "\n", encoding="utf8")
    print(f"\nSaved report to {docs_dir / 'testResults.md'}")


if __name__ == "__main__":
    train_and_evaluate()
