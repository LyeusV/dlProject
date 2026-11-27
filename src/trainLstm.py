"""OpenMIC 4-class (guitar, piano, violin, voice) model training."""
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from audioFeatures import BANDS, FRAME, HOP, SAMPLE_RATE, TARGET_CLASSES
from prepareFeatures import read_cache

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset/openmic-2018"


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


def load_split(split, limit, lookup, targets, masks, seed, cache):
    path = ROOT / "dataset/preparedSplits" / f"{split}.csv"
    all_keys = path.read_text().splitlines()
    rows = [lookup[key] for key in all_keys]
    split_masks = masks[rows]
    keep = split_masks.any(axis=1)
    keys = [k for k, used in zip(all_keys, keep) if used]
    random.Random(seed).shuffle(keys)
    if limit:
        keys = keys[:limit]
    kept_rows = [lookup[key] for key in keys]
    features = np.stack([cache[key][0][cache[key][1]] for key in keys]).astype(np.float32)
    return keys, features, targets[kept_rows], masks[kept_rows]


class TemporalAttentionPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, sequence):
        weights = torch.softmax(self.attn(sequence), dim=1)
        attn_pool = (sequence * weights).sum(dim=1)
        mean_pool = sequence.mean(dim=1)
        max_pool = sequence.amax(dim=1)
        return torch.cat([attn_pool, mean_pool, max_pool], dim=-1)


class InstrumentRnn(nn.Module):
    def __init__(self, hidden, outputs, mean=None, std=None):
        super().__init__()
        self.register_buffer("mean", torch.zeros(1, 1, BANDS) if mean is None else mean.view(1, 1, BANDS))
        self.register_buffer("std", torch.ones(1, 1, BANDS) if std is None else std.view(1, 1, BANDS))
        self.input_norm = nn.LayerNorm(BANDS)
        self.rnn = nn.RNN(
            BANDS,
            hidden,
            num_layers=2,
            batch_first=True,
            nonlinearity="tanh",
            bidirectional=True,
            dropout=0.2,
        )
        self.pool = TemporalAttentionPool(hidden * 2)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden * 6),
            nn.Dropout(0.25),
            nn.Linear(hidden * 6, hidden),
            nn.ReLU(),
            nn.Linear(hidden, outputs),
        )

    def forward(self, features):
        x = (features - self.mean) / self.std
        x = self.input_norm(x)
        sequence, _ = self.rnn(x)
        return self.classifier(self.pool(sequence))


class InstrumentLstm(nn.Module):
    def __init__(self, hidden, outputs, mean=None, std=None):
        super().__init__()
        self.register_buffer("mean", torch.zeros(1, 1, BANDS) if mean is None else mean.view(1, 1, BANDS))
        self.register_buffer("std", torch.ones(1, 1, BANDS) if std is None else std.view(1, 1, BANDS))
        self.input_norm = nn.LayerNorm(BANDS)
        self.lstm = nn.LSTM(
            BANDS,
            hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        self.pool = TemporalAttentionPool(hidden * 2)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden * 6),
            nn.Dropout(0.25),
            nn.Linear(hidden * 6, hidden),
            nn.ReLU(),
            nn.Linear(hidden, outputs),
        )

    def forward(self, features):
        x = (features - self.mean) / self.std
        x = self.input_norm(x)
        sequence, _ = self.lstm(x)
        return self.classifier(self.pool(sequence))


class InstrumentCnn(nn.Module):
    def __init__(self, hidden, outputs, mean=None, std=None):
        super().__init__()
        self.register_buffer("mean", torch.zeros(1, 1, BANDS) if mean is None else mean.view(1, 1, BANDS))
        self.register_buffer("std", torch.ones(1, 1, BANDS) if std is None else std.view(1, 1, BANDS))
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Dropout2d(0.1),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Dropout2d(0.15),
            nn.Conv2d(64, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden * 16),
            nn.Dropout(0.25),
            nn.Linear(hidden * 16, hidden),
            nn.ReLU(),
            nn.Linear(hidden, outputs),
        )

    def forward(self, features):
        x = (features - self.mean) / self.std
        h = self.features(x.unsqueeze(1))
        mean_t = h.mean(dim=2)
        max_t = h.amax(dim=2)
        pooled = torch.cat([mean_t, max_t], dim=1).flatten(1)
        return self.classifier(pooled)


def run_epoch(model, loader, device, pos_weight, optimizer=None):
    model.train(optimizer is not None)
    loss_sum = 0.0
    known_count = 0
    num_classes = len(TARGET_CLASSES)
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
    f1 = (2 * tp[present] / (2 * tp + fp + fn)[present]).mean().item()
    return loss_sum / max(known_count, 1), f1


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def main(architecture="LSTM"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--train-limit", type=int, default=0, help="0 uses all target training clips")
    parser.add_argument("--validation-limit", type=int, default=0, help="0 uses all target validation clips")
    parser.add_argument("--run", default=f"openMic{architecture.title()}4c")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.run.isascii() or not args.run.isalnum():
        parser.error("Use an ASCII alphanumeric run name")
    if min(args.epochs, args.batch_size, args.hidden, args.patience) < 1 or args.lr <= 0:
        parser.error("Training parameters must be positive")
    if min(args.train_limit, args.validation_limit) < 0:
        parser.error("Subset sizes must be nonnegative")
    latest = ROOT / "models" / f"{args.run}Latest.pt"
    best = latest.with_name(f"{args.run}Best.pt")
    if args.resume and not latest.exists():
        parser.error("No latest checkpoint for this run")
    if not args.resume and (latest.exists() or best.exists()):
        parser.error("Run exists. Use --resume or choose a new --run name")

    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    started = time.perf_counter()
    cache = read_cache()
    cache_seconds = time.perf_counter() - started
    mapping = json.loads((DATA / "class-map.json").read_text())
    classes = list(TARGET_CLASSES)
    columns = [mapping[name] for name in classes]
    with np.load(DATA / "openmic-2018.npz", allow_pickle=True, encoding="latin1") as labels:
        lookup = {key: i for i, key in enumerate(labels["sample_key"])}
        targets = labels["Y_true"][:, columns].astype(np.float32)
        masks = labels["Y_mask"][:, columns]

    tr_keys, tr_feat, tr_y, tr_m = load_split("train", args.train_limit, lookup, targets, masks, seed, cache)
    va_keys, va_feat, va_y, va_m = load_split("validation", args.validation_limit, lookup, targets, masks, seed, cache)
    mean = torch.from_numpy(tr_feat.mean(axis=(0, 1)))
    std = torch.from_numpy(tr_feat.std(axis=(0, 1)) + 1e-6)
    pos_counts = ((tr_y >= 0.5) & tr_m).sum(axis=0).astype(np.float32)
    neg_counts = ((tr_y < 0.5) & tr_m).sum(axis=0).astype(np.float32)
    pos_weight_np = neg_counts / np.maximum(pos_counts, 1.0)

    train = Clips(tr_keys, tr_feat, tr_y, tr_m, augment=True)
    validation = Clips(va_keys, va_feat, va_y, va_m, augment=False)
    print(f"Cache checks {cache_seconds:.2f}s, dataset loaded in {time.perf_counter()-started-cache_seconds:.2f}s")
    config = dict(
        hidden=args.hidden,
        lr=args.lr,
        batchSize=args.batch_size,
        seed=seed,
        patience=args.patience,
        classes=classes,
        threshold=0.5,
        architecture=f"{architecture}-4c-attn-norm",
        posWeight=pos_weight_np.tolist(),
        sampleRate=SAMPLE_RATE,
        frame=FRAME,
        hop=HOP,
        bands=BANDS,
        featureCodeHash=hashlib.sha256((ROOT / "src/audioFeatures.py").read_bytes()).hexdigest(),
        splitHashes=[
            hashlib.sha256("\n".join(ds.keys).encode()).hexdigest()
            for ds in (train, validation)
        ],
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pos_weight = torch.tensor(pos_weight_np, dtype=torch.float32, device=device)
    model_type = {"RNN": InstrumentRnn, "LSTM": InstrumentLstm, "CNN": InstrumentCnn}[architecture]
    model = model_type(args.hidden, len(classes), mean=mean, std=std).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    history, best_score, stale = [], -1.0, 0
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["config"] != config:
            parser.error("Checkpoint settings or dataset differ")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best_score, stale = state["history"], state["bestScore"], state["stale"]
        for _ in range(len(history)):
            scheduler.step()
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Device: {device} | arch: {architecture} ({param_count} params) | train: {len(train)} | validation: {len(validation)}", flush=True)
    if stale >= args.patience:
        print("Early stopping already reached.")
        return
    for epoch in range(len(history) + 1, args.epochs + 1):
        started = time.perf_counter()
        generator = torch.Generator().manual_seed(seed + epoch)
        train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=generator)
        train_loss, _ = run_epoch(model, train_loader, device, pos_weight, optimizer)
        scheduler.step()
        train_seconds = time.perf_counter() - started
        val_loss, score = run_epoch(model, DataLoader(validation, batch_size=args.batch_size), device, pos_weight)
        if not np.isfinite([train_loss, val_loss, score]).all():
            raise ValueError("Nonfinite loss or F1. Check label coverage and audio.")
        improved = score > best_score
        stale = 0 if improved else stale + 1
        best_score = max(score, best_score)
        seconds = time.perf_counter() - started
        history.append(
            dict(
                epoch=epoch,
                trainLoss=train_loss,
                validationLoss=val_loss,
                macroF1=score,
                seconds=seconds,
                trainSeconds=train_seconds,
                validationSeconds=seconds - train_seconds,
            )
        )
        state = dict(
            config=config,
            history=history,
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            bestScore=best_score,
            stale=stale,
        )
        if improved:
            save_checkpoint(best, state)
        save_checkpoint(latest, state)
        print(
            f"Epoch {epoch:02d}: train loss {train_loss:.4f}, validation loss {val_loss:.4f}, "
            f"macro F1 {score:.4f}, {seconds:.1f}s (train {train_seconds:.1f}s, val {seconds-train_seconds:.1f}s)",
            flush=True,
        )
        if stale >= args.patience:
            print("Early stopping.")
            break


if __name__ == "__main__":
    main()
