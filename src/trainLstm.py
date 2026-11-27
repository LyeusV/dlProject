"""OpenMIC recurrent model training. Run from the project environment."""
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

from audioFeatures import BANDS, FRAME, HOP, SAMPLE_RATE
from prepareFeatures import read_cache

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset/openmic-2018"


class Clips(Dataset):
    def __init__(self, keys, targets, masks, cache):
        self.keys = keys
        self.cache = cache
        self.targets = torch.tensor(targets, dtype=torch.float32)
        self.masks = torch.tensor(masks, dtype=torch.bool)

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        key = self.keys[index]
        array, row = self.cache[key]
        features = array[row].copy()
        return torch.from_numpy(features), self.targets[index], self.masks[index]


def read_data(split, limit, lookup, targets, masks, seed, cache):
    path = ROOT / "dataset/preparedSplits" / f"{split}.csv"
    keys = path.read_text().splitlines()
    random.Random(seed).shuffle(keys)
    if limit:
        keys = keys[:limit]
    rows = [lookup[key] for key in keys]
    return Clips(keys, targets[rows], masks[rows], cache)


class InstrumentLstm(nn.Module):
    def __init__(self, hidden, outputs):
        super().__init__()
        self.lstm = nn.LSTM(BANDS, hidden, batch_first=True)
        self.classifier = nn.Linear(hidden, outputs)

    def forward(self, features):
        sequence, _ = self.lstm(features)
        return self.classifier(sequence.mean(dim=1))


class InstrumentRnn(nn.Module):
    def __init__(self, hidden, outputs):
        super().__init__()
        self.rnn = nn.RNN(BANDS, hidden, batch_first=True, nonlinearity="tanh")
        self.classifier = nn.Linear(hidden, outputs)

    def forward(self, features):
        sequence, _ = self.rnn(features)
        return self.classifier(sequence.mean(dim=1))


class InstrumentCnn(nn.Module):
    def __init__(self, hidden, outputs):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=(2, 1), padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 4)),
        )
        self.classifier = nn.Linear(hidden * 4, outputs)

    def forward(self, features):
        pooled = self.features(features.unsqueeze(1))
        return self.classifier(pooled.flatten(1))


def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    loss_sum = 0.0
    known_count = 0
    totals = torch.zeros(3, model.classifier.out_features, device=device)
    with torch.set_grad_enabled(optimizer is not None):
        for features, targets, mask in loader:
            logits = model(features.to(device))
            targets, mask = targets.to(device), mask.to(device)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits[mask], targets[mask], reduction="sum"
            )
            count = mask.sum().item()
            if optimizer is not None:
                optimizer.zero_grad()
                (loss / count).backward()
                optimizer.step()
            loss_sum += loss.item()
            known_count += count
            prediction = logits.detach() >= 0
            truth = targets.bool()
            totals += torch.stack([(prediction & truth & mask).sum(0),
                                   (prediction & ~truth & mask).sum(0),
                                   (~prediction & truth & mask).sum(0)])
    tp, fp, fn = totals
    present = tp + fn > 0
    f1 = (2 * tp[present] / (2 * tp + fp + fn)[present]).mean().item()
    return loss_sum / known_count, f1


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def main(architecture="LSTM"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--train-limit", type=int, default=512, help="0 uses all training clips")
    parser.add_argument("--validation-limit", type=int, default=256, help="0 uses all validation clips")
    parser.add_argument("--run", default=f"openMic{architecture.title()}Pilot01")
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
    started = time.perf_counter()
    cache = read_cache()
    cache_seconds = time.perf_counter() - started
    mapping = json.loads((DATA / "class-map.json").read_text())
    classes = sorted(mapping, key=mapping.get)
    with np.load(DATA / "openmic-2018.npz", allow_pickle=True, encoding="latin1") as labels:
        lookup = {key: i for i, key in enumerate(labels["sample_key"])}
        targets, masks = labels["Y_true"] >= 0.5, labels["Y_mask"]
    train = read_data("train", args.train_limit, lookup, targets, masks, seed, cache)
    validation = read_data("validation", args.validation_limit, lookup, targets, masks, seed, cache)
    print(f'Cache checks {cache_seconds:.2f}s, labels and split loading {time.perf_counter()-started-cache_seconds:.2f}s')
    config = dict(hidden=args.hidden, lr=args.lr, batchSize=args.batch_size, seed=seed,
                  patience=args.patience, classes=classes, threshold=0.5,
                  architecture="CNN-2d-pool4" if architecture == "CNN" else f"{architecture}-mean",
                  sampleRate=SAMPLE_RATE, frame=FRAME, hop=HOP, bands=BANDS,
                  featureCodeHash=hashlib.sha256((ROOT / "src/audioFeatures.py").read_bytes()).hexdigest(),
                  splitHashes=[hashlib.sha256("\n".join(ds.keys).encode()).hexdigest()
                               for ds in (train, validation)])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_type = {"RNN": InstrumentRnn, "LSTM": InstrumentLstm, "CNN": InstrumentCnn}[architecture]
    model = model_type(args.hidden, len(classes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    history, best_score, stale = [], -1.0, 0
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["config"] != config:
            parser.error("Checkpoint settings or dataset differ")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best_score, stale = state["history"], state["bestScore"], state["stale"]
    print(f"Device: {device} | train: {len(train)} | validation: {len(validation)}", flush=True)
    if stale >= args.patience:
        print("Early stopping already reached.")
        return
    for epoch in range(len(history) + 1, args.epochs + 1):
        started = time.perf_counter()
        generator = torch.Generator().manual_seed(seed + epoch)
        train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=generator)
        train_loss, _ = run_epoch(model, train_loader, device, optimizer)
        train_seconds = time.perf_counter() - started
        val_loss, score = run_epoch(model, DataLoader(validation, batch_size=args.batch_size), device)
        if not np.isfinite([train_loss, val_loss, score]).all():
            raise ValueError("Nonfinite loss or F1. Check label coverage and audio.")
        improved = score > best_score
        stale = 0 if improved else stale + 1
        best_score = max(score, best_score)
        seconds = time.perf_counter() - started
        history.append(dict(epoch=epoch, trainLoss=train_loss, validationLoss=val_loss,
                            macroF1=score, seconds=seconds, trainSeconds=train_seconds,
                            validationSeconds=seconds-train_seconds))
        state = dict(config=config, history=history, model=model.state_dict(),
                     optimizer=optimizer.state_dict(), bestScore=best_score, stale=stale)
        if improved:
            save_checkpoint(best, state)
        save_checkpoint(latest, state)
        print(f"Epoch {epoch}: train loss {train_loss:.4f}, validation loss {val_loss:.4f}, "
              f"macro F1 {score:.4f}, {seconds:.1f}s (train {train_seconds:.1f}s, validation {seconds-train_seconds:.1f}s)", flush=True)
        if stale >= args.patience:
            print("Early stopping.")
            break


if __name__ == "__main__":
    main()
