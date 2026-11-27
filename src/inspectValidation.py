"""Compare the best LSTM with training-set class frequencies on validation."""
import torch
from trainLstm import DATA, ROOT, InstrumentLstm, read_cache, read_data
from torch.utils.data import DataLoader
import json
import numpy as np


def main():
    state = torch.load(ROOT / "models/openMicLstmFull03Best.pt", map_location="cpu", weights_only=True)
    config = state["config"]
    classes = sorted((mapping := json.loads((DATA / "class-map.json").read_text())), key=mapping.get)
    assert classes == config["classes"]
    cache = read_cache()
    with np.load(DATA / "openmic-2018.npz", allow_pickle=True, encoding="latin1") as labels:
        index = {k: i for i, k in enumerate(labels["sample_key"])}
        datasets = [read_data(s, 0, index, labels["Y_true"] >= 0.5, labels["Y_mask"], config["seed"], cache)
                    for s in ("train", "validation")]
    train, val = datasets
    prior = (train.targets * train.masks).sum(0) / train.masks.sum(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = InstrumentLstm(config["hidden"], len(classes)).to(device).eval()
    model.load_state_dict(state["model"])
    with torch.inference_mode():
        scores = torch.cat([model(x.to(device)).sigmoid().cpu() for x, _, _ in DataLoader(val, batch_size=16)])
    rows = []
    for probs in (scores, prior.expand_as(scores)):
        predicted = (probs >= config["threshold"]) & val.masks
        actual = val.targets.bool() & val.masks
        tp = (predicted & actual).sum(0)
        pos, guesses = actual.sum(0), predicted.sum(0)
        precision = tp / guesses.clamp_min(1)
        recall = tp / pos
        f1 = 2 * tp / (pos + guesses)
        loss = torch.nn.functional.binary_cross_entropy(probs[val.masks], val.targets[val.masks])
        accuracy = (predicted[val.masks] == actual[val.masks]).float().mean().item()
        rows.append((f1, loss.item(), accuracy))
        if len(rows) == 1:
            details = list(zip(classes, val.masks.sum(0), pos, guesses, precision, recall, f1))
    summary = [f"{name}: macro F1 {f.mean():.4f}, kayıp {loss:.4f}, accuracy %{accuracy*100:.2f}" for name, (f, loss, accuracy) in zip(("LSTM", "Sınıf sıklığı"), rows)]
    report = ["# Seçilen LSTM için doğrulama sonuçları", "",
              "openMicLstmFull03Best.pt (epoch 47), 2.906 doğrulama kesiti. Yalnızca bilinen etiketler puanlandı. "
              "Her iki yöntemde de eşik 0,5. Referans her sınıf için 12.006 eğitim kesitindeki bilinen etiketler arasında pozitif oranını kullanır. "
              "Pozitif tahmin yoksa precision ve F1 sıfır yazıldı.", "", *("- " + line for line in summary), "",
              "| Sınıf | Bilinen | Gerçek var | Tahmin var | Precision | Recall | F1 | Referans F1 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for detail, baseline in zip(details, rows[1][0]):
        name, known, pos, guesses, precision, recall, f1 = detail
        report.append(f"| {name} | {known} | {pos} | {guesses} | {precision:.3f} | {recall:.3f} | {f1:.3f} | {baseline:.3f} |")
    (ROOT / "docs/lstmValidation.md").write_text("\n".join(report) + "\n", encoding="utf8")
    print("Report saved to docs/lstmValidation.md")


if __name__ == "__main__":
    main()
