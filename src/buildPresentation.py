"""Build a 15-slide professional PowerPoint presentation (docs/projectPresentation.pptx) with rich ML charts."""
import io
import json
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from audioFeatures import TARGET_CLASSES
from evaluateModels import MODELS, rank_counts
from prepareFeatures import audio_path, log_mel
from trainLstm import DATA, ROOT

# Color Palette (Clean Modern Dark/Light Academic Contrast)
C_NAVY = RGBColor(15, 23, 42)       # Header & primary dark
C_BG = RGBColor(244, 246, 250)      # Slide background
C_CARD = RGBColor(255, 255, 255)    # White card
C_BORDER = RGBColor(214, 222, 235)  # Card border
C_TEXT = RGBColor(28, 37, 54)       # Primary body text
C_MUTED = RGBColor(100, 116, 139)   # Subtitle / caption
C_BLUE = RGBColor(37, 99, 235)      # Accent blue (CNN)
C_GREEN = RGBColor(22, 163, 74)     # Accent green (Success / LSTM)
C_AMBER = RGBColor(217, 119, 6)     # Accent amber (RNN / Warning)
C_RED = RGBColor(220, 38, 38)       # Error / Stage 1 trap
C_LIGHT_BLUE = RGBColor(239, 246, 255)
C_LIGHT_GREEN = RGBColor(240, 253, 244)
C_LIGHT_RED = RGBColor(254, 242, 242)
C_LIGHT_AMBER = RGBColor(255, 251, 235)

LABELS_TR = {
    "guitar": "Gitar",
    "piano": "Piyano",
    "violin": "Keman",
    "voice": "Vokal",
}


def compute_all_metrics():
    """Load checkpoints, histories, and official test predictions to compute BCE, MSE, MAE, ROC, PR, CM."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = list(TARGET_CLASSES)
    mapping = json.loads((DATA / "class-map.json").read_text(encoding="utf8"))
    columns = [mapping[name] for name in classes]
    lock = json.loads((ROOT / "docs/validationThresholds.json").read_text(encoding="utf8"))

    histories = {}
    models = {}
    for name, (run, constructor) in MODELS.items():
        latest_state = torch.load(ROOT / "models" / f"{run}Latest.pt", map_location="cpu", weights_only=True)
        histories[name] = latest_state["history"]
        best_state = torch.load(ROOT / "models" / f"{run}Best.pt", map_location="cpu", weights_only=True)
        model = constructor(best_state["config"]["hidden"], len(classes))
        model.load_state_dict(best_state["model"])
        models[name] = model.to(device).eval()

    with np.load(DATA / "openmic-2018.npz", allow_pickle=True, encoding="latin1") as labels:
        index = {k: i for i, k in enumerate(labels["sample_key"])}
        all_masks = labels["Y_mask"][:, columns]
        all_soft = labels["Y_true"][:, columns].astype(np.float32)
        all_truth = all_soft >= 0.5

    raw_keys = (DATA / "partitions/split01_test.csv").read_text(encoding="utf8").splitlines()
    raw_rows = [index[k] for k in raw_keys]
    keep = all_masks[raw_rows].any(axis=1)
    keys = [k for k, u in zip(raw_keys, keep) if u]
    rows = [index[k] for k in keys]
    known = all_masks[rows]
    truth = all_truth[rows]
    soft_y = all_soft[rows]

    scores = {name: [] for name in models}
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(keys), 32):
            batch_mel = list(pool.map(lambda k: log_mel(audio_path(k)), keys[start : start + 32]))
            batch = torch.from_numpy(np.stack(batch_mel)).to(device)
            for name, model in models.items():
                scores[name].append(model(batch).sigmoid().cpu().numpy())

    probs = {name: np.concatenate(batches) for name, batches in scores.items()}

    # Compute per-model and per-class BCE, MSE (Brier), MAE, F1, Precision, Recall, Specificity, AP, AUC
    metrics = {}
    for name in ("RNN", "LSTM", "CNN"):
        p = probs[name]
        p_clip = np.clip(p, 1e-6, 1 - 1e-6)
        th = np.array(lock[name]["thresholds"])
        dec = p >= th
        per_class = {}
        f1s, aps, aucs, tnrs, mses, maes, bces = [], [], [], [], [], [], []
        for i, cls in enumerate(classes):
            m = known[:, i]
            y_bin = truth[m, i].astype(np.float32)
            y_s = soft_y[m, i]
            pi = p_clip[m, i]
            di = dec[m, i]
            tb = truth[m, i]

            tp = int((di & tb).sum())
            fp = int((di & ~tb).sum())
            fn = int((~di & tb).sum())
            tn = int((~di & ~tb).sum())
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            tnr = tn / max(tn + fp, 1)

            # Error metrics (against binary ground truth and soft consensus)
            mse = float(np.mean((pi - y_bin) ** 2))
            mae = float(np.mean(np.abs(pi - y_bin)))
            mse_soft = float(np.mean((pi - y_s) ** 2))
            mae_soft = float(np.mean(np.abs(pi - y_s)))
            bce = float(-np.mean(y_bin * np.log(pi) + (1 - y_bin) * np.log(1 - pi)))

            _, hits, false_hits = rank_counts(tb, pi)
            ap = float(np.sum(np.diff(np.r_[0, hits]) * hits / (hits + false_hits)) / max(tb.sum(), 1))
            tpr = np.r_[0, hits / tb.sum()]
            fpr = np.r_[0, false_hits / (~tb).sum()]
            auc = float(np.trapezoid(tpr, fpr))
            prec_curve = np.r_[1.0, hits / np.maximum(hits + false_hits, 1)]
            rec_curve = tpr

            per_class[cls] = dict(
                threshold=float(th[i]),
                known=int(m.sum()),
                tp=tp, fp=fp, fn=fn, tn=tn,
                precision=prec, recall=rec, f1=f1, tnr=tnr,
                mse=mse, mae=mae, mse_soft=mse_soft, mae_soft=mae_soft, bce=bce,
                ap=ap, auc=auc,
                fpr=fpr, tpr=tpr, rec_curve=rec_curve, prec_curve=prec_curve,
                pos_probs=pi[tb], neg_probs=pi[~tb],
            )
            f1s.append(f1); aps.append(ap); aucs.append(auc); tnrs.append(tnr)
            mses.append(mse); maes.append(mae); bces.append(bce)

        metrics[name] = dict(
            macro_f1=float(np.mean(f1s)),
            mAP=float(np.mean(aps)),
            macro_auc=float(np.mean(aucs)),
            macro_tnr=float(np.mean(tnrs)),
            macro_mse=float(np.mean(mses)),
            macro_mae=float(np.mean(maes)),
            macro_bce=float(np.mean(bces)),
            per_class=per_class,
        )
    return histories, metrics


def fig_to_stream(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf


def make_chart_stage1_vs_stage2():
    """Chart comparing Stage 1 (20 classes, unnormalized) vs Stage 2 (4 focus classes, normalized)."""
    plt.rcParams["font.sans-serif"] = "Segoe UI"
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), facecolor="white")

    # Left: Validation BCE Loss drop
    models = ["Standart RNN", "LSTM / BiLSTM", "2D CNN"]
    s1_loss = [0.5170, 0.5298, 0.4708]
    s2_loss = [0.3096, 0.3256, 0.2248]
    x = np.arange(len(models))
    w = 0.34
    ax = axes[0]
    b1 = ax.bar(x - w/2, s1_loss, w, label="1. Aşama (20 Sınıf · Ham dB)", color="#ef4444", alpha=0.88, edgecolor="#b91c1c")
    b2 = ax.bar(x + w/2, s2_loss, w, label="2. Aşama (4 Sınıf · Normalize + pos_weight)", color="#2563eb", alpha=0.92, edgecolor="#1d4ed8")
    ax.axhline(0.6295, color="#64748b", linestyle="--", linewidth=1.2, label="Sabit Öncül Tahmin Kaybı (0.6295)")
    ax.set_title("Doğrulama Kaybı (Validation BCE Loss ↓ Düşük İyi)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xticks(x, models, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 0.72)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(fontsize=8.5, loc="upper right")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.012, f"{h:.4f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    # Right: Official Test Macro F1 & mAP
    ax2 = axes[1]
    s1_f1 = [0.6735, 0.6796, 0.7060]
    s2_f1 = [0.8706, 0.8772, 0.9133]
    s2_map = [0.9306, 0.9278, 0.9671]
    w2 = 0.26
    b3 = ax2.bar(x - w2, s1_f1, w2, label="1. Aşama Test Macro F1 (20 Sınıf)", color="#94a3b8")
    b4 = ax2.bar(x, s2_f1, w2, label="2. Aşama Test Macro F1 (4 Sınıf)", color="#16a34a")
    b5 = ax2.bar(x + w2, s2_map, w2, label="2. Aşama Test mAP (4 Sınıf)", color="#2563eb")
    ax2.set_title("Resmî OpenMIC Test Kümesi Başarısı (↑ Yüksek İyi)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xticks(x, models, fontsize=10, fontweight="bold")
    ax2.set_ylim(0.5, 1.06)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.legend(fontsize=8.5, loc="lower right")
    for bar in list(b3) + list(b4) + list(b5):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    fig.tight_layout()
    return fig_to_stream(fig)


def make_chart_learning_curves(histories):
    """Training vs Validation Loss and Validation Macro F1 over 35 epochs (Overfitting analysis)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), facecolor="white")
    colors = {"RNN": "#d97706", "LSTM": "#16a34a", "CNN": "#2563eb"}
    labels = {"RNN": "BiRNN (75K param)", "LSTM": "BiLSTM (200K param)", "CNN": "2D CNN (207K param)"}

    ax1, ax2 = axes
    for name in ("RNN", "LSTM", "CNN"):
        h = histories[name]
        eps = [row["epoch"] for row in h]
        tr_l = [row["trainLoss"] for row in h]
        va_l = [row["validationLoss"] for row in h]
        va_f1 = [row["macroF1"] for row in h]
        best_row = max(h, key=lambda r: r["macroF1"])

        ax1.plot(eps, tr_l, linestyle="--", color=colors[name], alpha=0.55, linewidth=1.4, label=f"{name} Eğitim Kaybı")
        ax1.plot(eps, va_l, linestyle="-", color=colors[name], linewidth=2.2, label=f"{name} Doğrulama Kaybı")
        ax2.plot(eps, va_f1, linestyle="-", color=colors[name], linewidth=2.2, label=labels[name])
        ax2.scatter([best_row["epoch"]], [best_row["macroF1"]], color=colors[name], s=55, zorder=5)
        ax2.annotate(
            f"{name} Ep.{best_row['epoch']} ({best_row['macroF1']:.3f})",
            (best_row["epoch"], best_row["macroF1"]),
            textcoords="offset points",
            xytext=(-18, 8 if name != "RNN" else -14),
            fontsize=8.5,
            fontweight="bold",
            color=colors[name],
        )

    ax1.set_title("Eğitim vs. Doğrulama Kaybı (Overfitting & Genelleme Analizi)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Ağırlıklı Maskeli BCE Kaybı", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8, ncol=2, loc="upper right")

    ax2.set_title("Epoch Bazında Doğrulama Macro F1 Gelişimi (@0.5 Eşiği)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10)
    ax2.set_ylabel("Doğrulama Macro F1", fontsize=10)
    ax2.set_ylim(0.75, 0.96)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(fontsize=9, loc="lower right")

    fig.tight_layout()
    return fig_to_stream(fig)


def make_chart_error_metrics(metrics):
    """Per-instrument and per-model Error Analysis: MSE (Brier Score), MAE, and BCE Loss on official test set."""
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.2), facecolor="white")
    classes = list(TARGET_CLASSES)
    cls_labels = [LABELS_TR[c] for c in classes]
    x = np.arange(len(classes))
    w = 0.26
    colors = {"RNN": "#f59e0b", "LSTM": "#10b981", "CNN": "#2563eb"}

    specs = [
        ("mse", "Test MSE (Brier Skoru ↓ Düşük İyi)", (0, 0.20)),
        ("mae", "Test MAE (Mutlak Olasılık Hatası ↓)", (0, 0.34)),
        ("bce", "Test BCE (İkili Çapraz Entropi Kaybı ↓)", (0, 0.62)),
    ]
    for ax, (metric_key, title, ylim) in zip(axes, specs):
        for idx, name in enumerate(("RNN", "LSTM", "CNN")):
            vals = [metrics[name]["per_class"][c][metric_key] for c in classes]
            bars = ax.bar(x + (idx - 1) * w, vals, w, label=name, color=colors[name], alpha=0.92)
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width()/2, h + ylim[1]*0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xticks(x, cls_labels, fontsize=9.5, fontweight="bold")
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.legend(fontsize=8.5, loc="upper left")

    fig.tight_layout()
    return fig_to_stream(fig)


def make_chart_roc_pr(metrics):
    """ROC Curves and Precision-Recall Curves for all 4 instruments comparing CNN, LSTM, RNN."""
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.0), facecolor="white")
    colors = {"CNN": "#2563eb", "LSTM": "#16a34a", "RNN": "#d97706"}
    classes = list(TARGET_CLASSES)

    for i, cls in enumerate(classes):
        ax_roc = axes[0, i]
        ax_pr = axes[1, i]
        for name in ("CNN", "LSTM", "RNN"):
            d = metrics[name]["per_class"][cls]
            lw = 2.2 if name == "CNN" else 1.5
            ax_roc.plot(d["fpr"], d["tpr"], color=colors[name], lw=lw, label=f"{name} (AUC={d['auc']:.3f})")
            ax_pr.plot(d["rec_curve"], d["prec_curve"], color=colors[name], lw=lw, label=f"{name} (AP={d['ap']:.3f})")

        ax_roc.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
        ax_roc.set_title(f"{LABELS_TR[cls]} · ROC Eğrisi", fontsize=10.5, fontweight="bold")
        ax_roc.set_xlabel("Yanlış Pozitif Oranı (FPR)", fontsize=8.5)
        ax_roc.set_ylabel("Doğru Pozitif Oranı (TPR)", fontsize=8.5)
        ax_roc.grid(True, linestyle=":", alpha=0.5)
        ax_roc.legend(fontsize=7.8, loc="lower right")

        ax_pr.set_title(f"{LABELS_TR[cls]} · Precision-Recall", fontsize=10.5, fontweight="bold")
        ax_pr.set_xlabel("Duyarlılık (Recall)", fontsize=8.5)
        ax_pr.set_ylabel("Kesinlik (Precision)", fontsize=8.5)
        ax_pr.set_ylim(0.45, 1.03)
        ax_pr.grid(True, linestyle=":", alpha=0.5)
        ax_pr.legend(fontsize=7.8, loc="lower left")

    fig.tight_layout()
    return fig_to_stream(fig)


def make_chart_confusion_and_calibration(metrics):
    """2x2 Confusion Matrices for 2D CNN + Probability Separation Box/Violin Histograms."""
    fig, axes = plt.subplots(2, 4, figsize=(13.0, 5.8), facecolor="white")
    classes = list(TARGET_CLASSES)
    cnn = metrics["CNN"]["per_class"]

    for i, cls in enumerate(classes):
        d = cnn[cls]
        ax_cm = axes[0, i]
        mat = np.array([[d["tn"], d["fp"]], [d["fn"], d["tp"]]])
        pct = mat / mat.sum(axis=1, keepdims=True) * 100
        ax_cm.imshow(mat, cmap="Blues", vmin=0, vmax=max(mat.max(), 1))
        for (r, c), val in np.ndenumerate(mat):
            p_val = pct[r, c]
            txt_color = "white" if val > mat.max() * 0.55 else "#0f172a"
            ax_cm.text(c, r, f"{val}\n(%{p_val:.1f})", ha="center", va="center", color=txt_color, fontsize=9.5, fontweight="bold")
        ax_cm.set_xticks([0, 1], ["Tahmin: Yok", "Tahmin: Var"], fontsize=8.5)
        ax_cm.set_yticks([0, 1], ["Gerçek: Yok", "Gerçek: Var"], fontsize=8.5)
        ax_cm.set_title(f"2D CNN · {LABELS_TR[cls]} (F1={d['f1']:.3f})", fontsize=10.5, fontweight="bold")

        # Bottom row: Probability density / histogram for Negative vs Positive ground truth
        ax_hist = axes[1, i]
        bins = np.linspace(0, 1, 21)
        ax_hist.hist(d["neg_probs"], bins=bins, alpha=0.75, color="#ef4444", label=f"Gerçek Yok (n={d['tn']+d['fp']})", density=True)
        ax_hist.hist(d["pos_probs"], bins=bins, alpha=0.75, color="#16a34a", label=f"Gerçek Var (n={d['tp']+d['fn']})", density=True)
        ax_hist.axvline(d["threshold"], color="#1d4ed8", linestyle="--", lw=1.8, label=f"Eşik ({d['threshold']:.2f})")
        ax_hist.set_title(f"{LABELS_TR[cls]} · Olasılık Ayrışımı", fontsize=10, fontweight="bold")
        ax_hist.set_xlabel("Model Tahmin Olasılığı", fontsize=8.5)
        ax_hist.set_ylabel("Yoğunluk", fontsize=8.5)
        ax_hist.legend(fontsize=7.2, loc="upper center")
        ax_hist.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    return fig_to_stream(fig)


def make_chart_real_songs():
    """Real-world song test comparison including Mutlu Ol Yeter window timeline analysis."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), facecolor="white")

    # Left: Tolgahan Bas - Sigara (Acoustic Guitar + Vocal Cover) vs Mutlu Ol Yeter
    ax1 = axes[0]
    cats = ["Gitar", "Piyano", "Keman", "Vokal"]
    x = np.arange(len(cats))
    w = 0.25
    sigara_cnn = [87.9, 5.4, 26.0, 98.7]
    sigara_lstm = [87.9, 7.0, 69.1, 99.3]
    didomido_cnn = [75.9, 2.1, 73.2, 99.7]

    b1 = ax1.bar(x - w, sigara_cnn, w, label="Sigara Akustik Cover (2D CNN)", color="#2563eb")
    b2 = ax1.bar(x, sigara_lstm, w, label="Sigara Akustik Cover (BiLSTM)", color="#16a34a")
    b3 = ax1.bar(x + w, didomido_cnn, w, label="Didomido - Bahsetmem Lazım (2D CNN)", color="#8b5cf6")
    ax1.axhline(50, color="#64748b", linestyle="--", lw=1, label="Ortalama Karar Eşiği (~%50)")
    ax1.set_title("Gerçek Şarkı Testleri: Şarkı Geneli Tahmin Oranları (%)", fontsize=10.8, fontweight="bold")
    ax1.set_xticks(x, cats, fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 112)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8, loc="upper center")
    for b in list(b1) + list(b2) + list(b3):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width()/2, h + 1.5, f"%{h:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    # Right: Mutlu Ol Yeter timeline across song sections
    ax2 = axes[1]
    windows_sec = [5, 10, 15, 25, 35, 50, 70, 90, 110, 135, 145, 165, 190, 220, 250]
    cnn_violin = [41.1, 65.1, 78.7, 88.6, 78.5, 81.5, 40.2, 26.3, 36.5, 84.1, 81.2, 46.5, 61.1, 44.8, 83.2]
    cnn_voice = [25.5, 93.6, 71.2, 6.3, 0.5, 97.9, 96.6, 99.3, 98.8, 10.4, 1.0, 99.5, 97.6, 98.6, 98.6]
    cnn_guitar = [12.5, 75.2, 78.9, 9.1, 0.5, 77.3, 47.6, 26.2, 55.2, 28.2, 1.1, 60.0, 26.7, 42.4, 6.3]
    lstm_guitar = [71.7, 84.8, 31.9, 5.4, 0.1, 9.2, 10.8, 2.3, 31.1, 2.8, 0.7, 22.9, 25.3, 38.4, 3.6]

    ax2.plot(windows_sec, cnn_voice, "-o", color="#16a34a", lw=2, markersize=4, label="CNN Vokal (%98.6 VAR)")
    ax2.plot(windows_sec, cnn_violin, "-s", color="#2563eb", lw=2, markersize=4, label="CNN Keman (%78.8 VAR)")
    ax2.plot(windows_sec, cnn_guitar, "--^", color="#ef4444", lw=1.8, markersize=4, label="CNN Gitar/Mızrap (%48.6 YOK < %53.9)")
    ax2.plot(windows_sec, lstm_guitar, ":d", color="#d97706", lw=1.8, markersize=4, label="BiLSTM Gitar (%19.8 YOK)")
    ax2.axvspan(20, 40, color="#dbeafe", alpha=0.45, label="Yaylı Solosu (Gitar=%0.5)")
    ax2.axvspan(135, 155, color="#dbeafe", alpha=0.45)
    ax2.set_title("İbrahim Tatlıses - Mutlu Ol Yeter · Zaman Çizelgesi Analizi", fontsize=10.8, fontweight="bold")
    ax2.set_xlabel("Şarkı Süresi (Saniye)", fontsize=9.5)
    ax2.set_ylabel("Kesit Olasılığı (%)", fontsize=9.5)
    ax2.set_ylim(-3, 108)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(fontsize=7.5, loc="lower left", ncol=2)

    fig.tight_layout()
    return fig_to_stream(fig)


# --- PowerPoint Helper Functions ---
def set_slide_bg(slide, color=C_BG):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title_text, subtitle_text, slide_num, total_slides=15):
    # Top banner
    banner = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    banner.fill.solid()
    banner.fill.fore_color.rgb = C_NAVY
    banner.line.fill.background()

    # Accent bottom stripe
    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.02), Inches(13.333), Inches(0.05))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = C_BLUE
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.45), Inches(0.1), Inches(11.3), Inches(0.88))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title_text
    p.font.size = Pt(21)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    p.font.name = "Segoe UI"

    p2 = tf.add_paragraph()
    p2.text = subtitle_text
    p2.font.size = Pt(11.5)
    p2.font.color.rgb = RGBColor(186, 204, 235)
    p2.font.name = "Segoe UI"

    # Slide number pill
    num_box = slide.shapes.add_textbox(Inches(11.9), Inches(0.28), Inches(1.1), Inches(0.45))
    ntf = num_box.text_frame
    np_par = ntf.paragraphs[0]
    np_par.alignment = PP_ALIGN.RIGHT
    np_par.text = f"{slide_num} / {total_slides}"
    np_par.font.size = Pt(12)
    np_par.font.bold = True
    np_par.font.color.rgb = RGBColor(147, 197, 253)
    np_par.font.name = "Segoe UI"


def add_card(slide, left, top, width, height, title=None, bg_color=C_CARD, border_color=C_BORDER, title_color=C_NAVY):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.adjustments[0] = 0.02
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    card.line.color.rgb = border_color
    card.line.width = Pt(1)

    if title:
        tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.12), Inches(width - 0.36), Inches(0.4))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(13.5)
        p.font.bold = True
        p.font.color.rgb = title_color
        p.font.name = "Segoe UI"
    return card


def add_bullets(slide, left, top, width, height, items, font_size=11.5, text_color=C_TEXT, spacing=6):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(spacing)
        p.font.name = "Segoe UI"
        p.font.size = Pt(font_size)
        if isinstance(item, tuple):
            lead, body = item
            run1 = p.add_run()
            run1.text = f"▸ {lead}: "
            run1.font.bold = True
            run1.font.color.rgb = C_NAVY
            run2 = p.add_run()
            run2.text = body
            run2.font.color.rgb = text_color
        else:
            p.text = f"▸ {item}"
            p.font.color.rgb = text_color


def add_styled_table(slide, left, top, width, height, headers, rows, col_widths=None, font_size=10):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table
    if col_widths:
        for i, w in enumerate(col_widths):
            table.columns[i].width = Inches(w)

    for c_idx, h in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = RGBColor(255, 255, 255)
        p.font.name = "Segoe UI"
        p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER

    for r_idx, row in enumerate(rows):
        is_highlight = str(row[0]).startswith("★") or "2D CNN" in str(row[0]) or "Toplam" in str(row[0])
        bg = C_LIGHT_BLUE if is_highlight else (RGBColor(255, 255, 255) if r_idx % 2 == 0 else RGBColor(241, 245, 249))
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.size = Pt(font_size)
            p.font.bold = is_highlight or c_idx == 0
            p.font.color.rgb = C_BLUE if is_highlight else C_TEXT
            p.font.name = "Segoe UI"
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
    return table


def build_presentation():
    print("Computing model histories and test error metrics (MSE, MAE, BCE, ROC, PR)...")
    histories, metrics = compute_all_metrics()

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]
    total_slides = 15

    # =========================================================================
    # SLIDE 1: COVER SLIDE (Editable template for Student / Logo / Advisor)
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s1, C_NAVY)

    # Decorative geometric accent bars
    bar1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.35), Inches(7.5))
    bar1.fill.solid(); bar1.fill.fore_color.rgb = C_BLUE; bar1.line.fill.background()

    logo_box = add_card(s1, 9.8, 0.6, 2.9, 1.4, bg_color=RGBColor(24, 35, 58), border_color=RGBColor(59, 130, 246))
    tb_logo = s1.shapes.add_textbox(Inches(9.9), Inches(0.95), Inches(2.7), Inches(0.8))
    p_logo = tb_logo.text_frame.paragraphs[0]
    p_logo.alignment = PP_ALIGN.CENTER
    p_logo.text = "[Üniversite / Bölüm Logosu Alanı]"
    p_logo.font.size = Pt(11); p_logo.font.color.rgb = RGBColor(147, 197, 253)

    tb_title = s1.shapes.add_textbox(Inches(0.9), Inches(1.4), Inches(11.2), Inches(2.8))
    tf1 = tb_title.text_frame; tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = "DERİN ÖĞRENMEYE GİRİŞ DERS PROJESİ"
    p.font.size = Pt(14); p.font.bold = True; p.font.color.rgb = RGBColor(96, 165, 250)

    p2 = tf1.add_paragraph()
    p2.text = "Derin Öğrenme Tabanlı Çoklu Müzik Enstrümanı ve Vokal Tespiti"
    p2.font.size = Pt(34); p2.font.bold = True; p2.font.color.rgb = RGBColor(255, 255, 255)
    p2.space_before = Pt(10); p2.space_after = Pt(12)

    p3 = tf1.add_paragraph()
    p3.text = "OpenMIC-2018 Üzerinde 2D CNN, BiLSTM ve BiRNN Mimarilerinin Karşılaştırmalı Analizi,\nKısmi Etiket Yanlılığı Kalibrasyonu ve Web Tabanlı Çıkarım Sistemi"
    p3.font.size = Pt(16); p3.font.color.rgb = RGBColor(203, 213, 225)

    add_card(s1, 0.9, 4.65, 11.5, 2.1, bg_color=RGBColor(23, 33, 53), border_color=RGBColor(51, 65, 85))
    add_bullets(
        s1, 1.15, 4.85, 11.0, 1.8,
        [
            ("Öğrenci Adı Soyadı / No", "[Ad Soyad]  ·  [Öğrenci Numarası]"),
            ("Ders ve Öğretim Elemanı", "Derin Öğrenmeye Giriş  ·  [Yeşim Hoca Tam Adı / Unvanı]"),
            ("Veri Seti ve Odak Kaynaklar", "OpenMIC-2018 (20.000 Kesit)  ·  Gitar, Piyano, Keman ve Vokal"),
            ("Ana Başarı Özeti", "Resmî Test Macro F1: %91.33 (2D CNN) vs. %87.72 (BiLSTM) vs. %87.06 (BiRNN)  ·  mAP: 0.9671"),
        ],
        font_size=13,
        text_color=RGBColor(226, 232, 240),
        spacing=8,
    )

    # =========================================================================
    # SLIDE 2: PROBLEM TANIMI, AMAÇ VE MİMARİ YOL HARİTASI
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s2)
    add_header(s2, "1. Problem Tanımı, Amaç ve Proje Yol Haritası", "Polifonik müzik kayıtlarında çok etiketli (multi-label) ses kaynağı tespiti", 2, total_slides)

    add_card(s2, 0.45, 1.3, 6.1, 2.85, "Polifonik Enstrüman Tespiti Neden Zordur?")
    add_bullets(
        s2, 0.65, 1.8, 5.7, 2.2,
        [
            ("Üst Üste Binen Harmonikler", "Gerçek şarkılarda gitar, piyano, keman ve vokal 100 Hz – 4 kHz bandını aynı anda paylaşır; tek etiketli (softmax) sınıflandırma kullanılamaz."),
            ("Bağımsız Olasılık Çıkışı", "Her kaynak için bağımsız Sigmoid aktivasyonu ve ikili çapraz entropi (BCEWithLogitsLoss) ile çoklu varlık tahmini yapılır."),
            ("Akustik Çeşitlilik", "Gitar (mızrap transient atağı), Piyano (eşzamanlı dikey akor vuruşu), Keman (kesintisiz yay harmonikleri + vibrato), Vokal (formant geçişleri)."),
        ],
        font_size=11.2,
    )

    add_card(s2, 6.75, 1.3, 6.1, 2.85, "Ders Gereksinimleri ve Mimari Evrim")
    add_bullets(
        s2, 6.95, 1.8, 5.7, 2.2,
        [
            ("Başlangıç Tasarımı (2D CNN)", "Proje ilk aşamada Log-Mel spektrogramlarını zaman-frekans görüntüsü olarak işleyen sıfırdan eğitilmiş 2D CNN üzerine kurgulandı."),
            ("Zamansal Karşılaştırma (RNN & LSTM)", "Ders yönergesi doğrultusunda aynı 498 × 64 girdi dizisini zaman adımı bazında işleyen Standart RNN ve LSTM modelleri eklendi."),
            ("≥ 10.000 Veri Şartı", "OpenMIC-2018 (20.000 kesit) seçilerek önce 19.997 kesit × 20 sınıfta temel deney, ardından 4 odak sınıfta derinlemesine optimizasyon yapıldı."),
        ],
        font_size=11.2,
    )

    add_card(s2, 0.45, 4.35, 12.4, 2.75, "Uçtan Uca Sistem Boru Hattı (Eğitim ve Çıkarım Ortaklığı)", bg_color=C_LIGHT_BLUE, border_color=C_BLUE)
    steps_flow = [
        ("1. Ham Ses Girdisi", "MP3 / WAV / OGG\nMono · 22.050 Hz\n10 sn Pencereler"),
        ("2. STFT & Log-Mel", "1024 Hann · 441 Hop\n64 HTK Mel Bandı\n498 × 64 Matris (dB)"),
        ("3. Standardizasyon", "Eğitim Kümesi (μ, σ)\nKanal Bazlı Ölçekleme\n(x − μ) / σ"),
        ("4. Derin Modeller", "2D CNN (BatchNorm)\nBiLSTM (Attention)\nBiRNN (Attention)"),
        ("5. Kalibre Çıkarım", "Doğrulama Eşikleri\n%75 Yüzdelik Havuz\nWeb Arayüzü & Rapor"),
    ]
    for idx, (st_title, st_desc) in enumerate(steps_flow):
        bx = 0.7 + idx * 2.42
        bcard = add_card(s2, bx, 4.95, 2.22, 1.85, st_title, bg_color=C_CARD, border_color=C_BLUE)
        tb = s2.shapes.add_textbox(Inches(bx + 0.12), Inches(5.45), Inches(1.98), Inches(1.2))
        tf = tb.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]; p.text = st_desc; p.font.size = Pt(10.5); p.font.color.rgb = C_TEXT; p.font.name = "Segoe UI"

    # =========================================================================
    # SLIDE 3: VERİ SETİ (OPENMIC-2018) VE SANATÇI AYRIK BÖLÜMLEME
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s3)
    add_header(s3, "2. Veri Seti Araştırması ve OpenMIC-2018 Denetimi", "Neden OpenMIC-2018 seçildi? Sanatçı sızıntısı önleme ve kısmi etiket (Y_mask) yapısı", 3, total_slides)

    add_card(s3, 0.45, 1.3, 6.1, 3.1, "Literatürdeki Veri Setlerinin Karşılaştırması")
    add_styled_table(
        s3, 0.6, 1.8, 5.8, 2.4,
        ["Veri Seti", "Örnek Sayısı", "Kapsam & Etiket Türü", "Proje Uygunluğu"],
        [
            ["★ OpenMIC-2018", "20.000 Kesit (10 sn)", "20 Sınıf · Gerçek Polifonik · Kısmi", "Tam Uygun (≥10K şartı + 4 sınıf)"],
            ["IRMAS", "9.579 Kesit (3-20 sn)", "11 Sınıf · Baskın Enstrüman", "Eğitim tek etiketli, <10K"],
            ["MedleyDB / MUSDB18", "122 – 150 Şarkı", "Kanal (Stem) Bazlı Kayıtlar", "Şarkı çeşitliliği az, keman ayrı değil"],
            ["Slakh2100 / NSynth", "2.100 Şarkı / 305K Nota", "Sentetik MIDI / Tek Nota", "Gerçek vokal yok, sentetik"],
            ["MusicNet", "330 Klasik Eser", "11 Klasik Enstrüman (Nota)", "Gitar ve Vokal sınıfı yok"],
        ],
        col_widths=[1.45, 1.25, 1.65, 1.45],
        font_size=8.8,
    )

    add_card(s3, 6.75, 1.3, 6.1, 3.1, "Sanatçı Ayrık Veri Bölümü (prepareSplits.py)")
    add_styled_table(
        s3, 6.9, 1.8, 5.8, 1.75,
        ["Bölüm", "Toplam Kesit", "Oran", "Sanatçı Sayısı", "4 Odak Sınıfı Bilinen Kesit"],
        [
            ["Eğitim (Train)", "12.006", "%60.03", "4.094", "3.604 (4.116 Etiket)"],
            ["Doğrulama (Val)", "2.906", "%14.53", "1.024", "863 (994 Etiket)"],
            ["Resmî Test (Test)", "5.085", "%25.43", "1.709", "1.595 (1.856 Etiket)"],
            ["Deney Dışı (Sızıntı)", "3", "%0.015", "1 (ID: 15155)", "Ayrıldı (Sanatçı çakışması)"],
            ["★ Toplam", "20.000", "%100.0", "6.828", "6.062 (6.966 Etiket)"],
        ],
        col_widths=[1.3, 0.95, 0.75, 1.15, 1.65],
        font_size=8.8,
    )
    add_bullets(
        s3, 6.9, 3.62, 5.8, 0.75,
        [("Sanatçı Sızıntısı Denetimi", "Aynı sanatçının hem eğitim hem doğrulama/testte yer alması ezberlemeyi önlemek için engellendi (Tohum: 42).")],
        font_size=9.8,
    )

    add_card(s3, 0.45, 4.55, 12.4, 2.55, "OpenMIC-2018 Kısmi Etiket (Y_mask) ve Pozitif Seçim Yanlılığı Tuzağı", bg_color=C_LIGHT_AMBER, border_color=C_AMBER)
    add_bullets(
        s3, 0.65, 5.05, 12.0, 1.95,
        [
            ("%89.7 Eksik Etiket (Missing Labels)", "20.000 kesit × 20 sınıf = 400.000 hücrenin yalnızca 41.262'si (%10.32) insan dinleyiciler tarafından etiketlenmiştir. Bilinmeyen hücreler negatif (0) değildir; kayıp ve metriklerden Y_mask ile maskelenir."),
            ("Pozitif Seçim Yanlılığı (Selection Bias)", "Veri seti oluşturulurken dinleyicilere rastgele kesitler yerine aday pozitif kesitler sorulduğu için, bilinen etiketler arasında pozitif oranı Gitar'da %68.8 (647 Var / 293 Yok), Piyano'da %69.0 (750 Var / 337 Yok), Vokal'de %63.8 (611 Var / 346 Yok) ve Keman'da %56.0'dır."),
            ("Kritik Sonuç", "Maskeli kayıp ağırlıksız kullanıldığında model belirsiz her müzik kesitine '%65+ ihtimalle gitar/piyano vardır' tahmini üretmektedir."),
        ],
        font_size=10.8,
    )

    # =========================================================================
    # SLIDE 4: ORTAK SES ÖN İŞLEME VE LOG-MEL SPEKTROGRAM ÖNBELLEĞİ
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s4)
    add_header(s4, "3. Ortak Ses Ön İşleme ve Log-Mel Spektrogram Önbelleği", "Eğitim, değerlendirme ve web arayüzünde birebir aynı sinyal işleme hattı", 4, total_slides)

    add_card(s4, 0.45, 1.3, 5.6, 5.8, "Sinyal İşleme Parametreleri ve Hızlanma")
    add_bullets(
        s4, 0.65, 1.8, 5.2, 3.1,
        [
            ("Örnekleme ve Kanal", "Stereo kayıtlar aritmetik ortalamayla mono kanala indirgenir ve polifaz filtreyle 22.050 Hz'e örneklenir (10 sn = 220.500 örnek)."),
            ("Kısa Zamanlı Fourier (STFT)", "1024 örnek (~46.4 ms) periyodik Hann penceresi, 441 örnek (tam 20.0 ms) kaydırma adımı (hop), sıfır doldurmasız 498 zaman karesi."),
            ("Mel Filtre Bankası", "0 – 11.025 Hz arasında 64 üçgen HTK Mel bandı; güç spektrumu 10·log10(max(P, 1e-10)) ile desibel (dB) ölçeğine çevrilir."),
            ("Tensör Boyutu", "Her 10 saniyelik kesit (498, 64) boyutunda float32 matris üretir."),
        ],
        font_size=10.8,
    )
    add_styled_table(
        s4, 0.65, 4.95, 5.2, 1.9,
        ["Önbellek ve Hız Ölçümü (RTX 3070 Laptop)", "Ölçülen Değer"],
        [
            ["Önbelleksiz 1 Epoch Süresi (Ham OGG'den)", "500.4 saniye (8 dk 24 sn)"],
            ["Log-Mel Önbellek Üretimi (14.912 Kesit, 156 Dosya)", "5 dk 57 sn (1.90 GB Disk)"],
            ["Önbellekli 1 Epoch Süresi (20 Sınıf, 14.912 Kesit)", "14.7 saniye (~34x Hızlanma)"],
            ["★ 4 Odak Sınıf 1 Epoch Süresi (Bellek İçi)", "1.1 – 5.1 saniye"],
        ],
        col_widths=[3.4, 1.8],
        font_size=9.2,
    )

    add_card(s4, 6.25, 1.3, 6.6, 5.8, "Örnek Eğitim Kesiti: 001383_134400 (Gitar Var, Flüt ve Klarnet Yok)")
    img_path = ROOT / "docs/logMelExample.png"
    if img_path.exists():
        s4.shapes.add_picture(str(img_path), Inches(6.45), Inches(1.85), width=Inches(6.2))
    add_bullets(
        s4, 6.45, 5.15, 6.2, 1.8,
        [
            ("Spektrogram Yorumu", "Yatay eksen 10 saniyelik zamanı (498 kare), dikey eksen 64 Mel frekans bandını, parlaklık ise desibel (dB) gücünü gösterir."),
            ("Problem", "Ham desibel değerleri [-100.0, +49.2] dB aralığında (ortalama +3.94, standart sapma 16.77) dağılmaktadır. Doğrudan sinir ağına verildiğinde aktivasyon kapılarını doyuma (saturation) uğratmaktadır."),
        ],
        font_size=10.3,
    )

    # =========================================================================
    # SLIDE 5: 1. AŞAMA (20 SINIF, 19.997 KESİT) TEMEL DENEYLER VE PATLAMA NOKTASI
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s5)
    add_header(s5, "4. Birinci Aşama: 20 Sınıflı Temel Modeller (19.997 Kesit) ve Sorunlar", "Tam veri seti üzerinde ilk RNN, LSTM ve 2D CNN deneyleri neden gerçek şarkılarda başarısız oldu?", 5, total_slides)

    add_card(s5, 0.45, 1.3, 7.1, 3.05, "1. Aşama: 20 Sınıf Üzerinde Doğrulama ve Resmî Test Sonuçları")
    add_styled_table(
        s5, 0.6, 1.8, 6.8, 2.3,
        ["1. Aşama Modeli (20 Sınıf)", "Parametre", "En İyi Epoch", "Val Loss", "Val F1 (@0.5)", "Test Macro F1", "Test mAP", "Ort. Tahmin / Kesit"],
        [
            ["Sabit Sınıf Sıklığı (Öncül)", "—", "—", "0.6295", "0.2745", "—", "—", "—"],
            ["Standart RNN (1 Katman)", "9.620", "14 / 24", "0.5170", "0.6078", "0.6735", "0.6411", "10.0 Enstrüman!"],
            ["LSTM (1 Katman)", "34.580", "47 / 57", "0.5298", "0.6409", "0.6796", "0.6663", "8.48 Enstrüman!"],
            ["★ 2D CNN (3 Katman)", "28.436", "9 / 19", "0.4708", "0.6822", "0.7060", "0.7137", "6.70 Enstrüman!"],
        ],
        col_widths=[1.75, 0.75, 0.75, 0.7, 0.75, 0.75, 0.65, 0.7],
        font_size=8.6,
    )

    add_card(s5, 7.75, 1.3, 5.1, 3.05, "1. Aşama LSTM Sabır (Patience) Deneyleri")
    add_styled_table(
        s5, 7.9, 1.8, 4.8, 2.3,
        ["Koşu Adı", "Veri Boyutu", "Sabır", "En İyi Ep.", "Val Loss", "Val Macro F1"],
        [
            ["Pilot01", "512 / 256", "2", "3", "0.5927", "0.4369"],
            ["Full01", "12.006 / 2.906", "2", "1", "0.5492", "0.4893"],
            ["Full02", "12.006 / 2.906", "5", "10", "0.5056", "0.6061"],
            ["Full03", "12.006 / 2.906", "10", "47 (MinL:26)", "0.5298", "0.6409"],
        ],
        col_widths=[0.85, 1.1, 0.55, 0.85, 0.7, 0.75],
        font_size=8.8,
    )

    add_card(s5, 0.45, 4.5, 12.4, 2.6, "Teşhis Edilen 4 Kök Neden (Neden Loss ~0.50'de Takıldı ve Her Şarkıda 7-10 Enstrüman Çıktı?)", bg_color=C_LIGHT_RED, border_color=C_RED)
    add_bullets(
        s5, 0.65, 5.0, 12.0, 2.0,
        [
            ("1. Giriş Normalizasyonu Eksikliği", "[-100, +49] dB (σ=16.8) ham değerler doğrudan RNN/LSTM tanh ve sigmoid kapılarına girince ilk adımda gradyan doyumu (vanishing gradient) oluştu; doğrulama kaybı 0.6295 öncül kaybından sadece ~0.10 aşağı inebildi."),
            ("2. Eşik Çökmesi (Threshold Collapse)", "Pozitif yanlı (%68) alt kümede saf F1 maksimize edildiğinde karar eşikleri dibe çöktü (LSTM Gitar eşiği: 0.2069, Klarnet: 0.1408, CNN Mallet: 0.1703). Modeller her 10 sn kesitte ortalama 6.7 ile 10.0 enstrüman aynı anda var dedi!"),
            ("3. Çapraz Enstrüman Halüsinasyonu", "Piyano olduğu bilinen 135 doğrulama kesitinin %55.6'sında 1. aşama CNN 'Gitar da var', %60.0'ında 'Keman da var' dedi."),
            ("4. Düz Zaman Ortalaması (mean(dim=1))", "498 zaman adımının düz ortalamasını almak, 10 saniyenin sadece 2 saniyesinde giren solo enstrümanı arka plan gürültüsünde eritti."),
        ],
        font_size=10.3,
    )

    # =========================================================================
    # SLIDE 6: 2. AŞAMA MİMARİ DÖNÜŞÜM VE ÇÖZÜM TASARIMI
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s6)
    add_header(s6, "5. İkinci Aşama: Odak Sınıflar ve Mimari Yeniden Tasarım", "Gitar, Piyano, Keman ve Vokal için yapılan 5 temel matematiksel ve mimari iyileştirme", 6, total_slides)

    fixes = [
        ("1. Odak Sınıf Seçimi (4 Kaynak)", "Uzun kuyruklu ve düşük uzlaşmalı sınıflar (mandolin/ukulele/banjo) ayrıldı; akustik mekanizması net ayrışan Gitar, Piyano, Keman ve Vokal seçildi (6.062 kesit, 6.966 bilinen etiket).", C_LIGHT_BLUE, C_BLUE),
        ("2. Gömülü Mel Standardizasyonu", "Eğitim kümesinden hesaplanan 64 Mel bandı (μ, σ) vektörleri model içine register_buffer ile gömüldü. Ağ girişinde otomatik (x − μ) / σ + LayerNorm/BatchNorm uygulandı.", C_LIGHT_GREEN, C_GREEN),
        ("3. Dengeli Kayıp (pos_weight) & Yumuşak Etiket", "OpenMIC'in %68 pozitif yanlılığını kırmak için BCE kaybına sınıf bazlı pos_weight = N_neg / N_pos [G:0.453, P:0.449, K:0.785, V:0.566] ve yumuşak uzlaşma skoru Y_true eklendi.", C_LIGHT_AMBER, C_AMBER),
        ("4. Attention + Mean + Max Havuzlama", "Düz zaman ortalaması yerine kısa soloları yakalayan Max-Pool, genel enerjiyi yakalayan Mean-Pool ve öğrenilen Temporal Attention Pool vektörleri birleştirildi.", C_LIGHT_BLUE, C_BLUE),
    ]
    for idx, (ftitle, fdesc, fbg, fborder) in enumerate(fixes):
        col = idx % 2
        row = idx // 2
        cx = 0.45 + col * 6.3
        cy = 1.3 + row * 1.65
        add_card(s6, cx, cy, 6.1, 1.5, ftitle, bg_color=fbg, border_color=fborder)
        tb = s6.shapes.add_textbox(Inches(cx + 0.18), Inches(cy + 0.48), Inches(5.75), Inches(0.95))
        tf = tb.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]; p.text = fdesc; p.font.size = Pt(10.5); p.font.color.rgb = C_TEXT; p.font.name = "Segoe UI"

    add_card(s6, 0.45, 4.65, 12.4, 2.45, "Yeniden Tasarlanan 3 Derin Öğrenme Mimarisi (src/trainLstm.py)")
    add_styled_table(
        s6, 0.6, 5.15, 12.1, 1.8,
        ["Mimari", "Parametre", "Katman Yapısı ve Düzenlileştirme (Regularization)", "Zaman Havuzlaması (Pooling)", "Optimizasyon"],
        [
            ["InstrumentRnn (BiRNN)", "75.589", "LayerNorm + 2 Katman Çift Yönlü tanh RNN (hidden=64, dropout=0.2)", "Attention + Mean + Max (384-d)", "AdamW (lr=1e-3, wd=1e-2) + CosineLR"],
            ["InstrumentLstm (BiLSTM)", "200.005", "LayerNorm + 2 Katman Çift Yönlü LSTM (hidden=64, dropout=0.2)", "Attention + Mean + Max (384-d)", "AdamW (lr=1e-3, wd=1e-2) + CosineLR"],
            ["★ InstrumentCnn (2D CNN)", "207.076", "6× [Conv2d(3×3) + BatchNorm2d + ReLU] + MaxPool2d + Dropout2d + SpecAugment", "Zaman Mean + Max × 8 Frekans Bölgesi (1024-d)", "AdamW (lr=1e-3, wd=1e-2) + CosineLR"],
        ],
        col_widths=[2.2, 1.0, 4.3, 2.5, 2.1],
        font_size=9.2,
    )

    # =========================================================================
    # SLIDE 7: 1. AŞAMA VS 2. AŞAMA SIÇRAMASI VE TEMSİL KARŞILAŞTIRMASI
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s7)
    add_header(s7, "6. Birinci Aşama vs. İkinci Aşama Performans Sıçraması", "Doğrulama kaybının yarı yarıya düşüşü ve sıfırdan eğitilen 2D CNN'in VGGish referansını yakalaması", 7, total_slides)

    chart1_stream = make_chart_stage1_vs_stage2()
    add_card(s7, 0.45, 1.25, 12.4, 3.85)
    s7.shapes.add_picture(chart1_stream, Inches(0.6), Inches(1.32), width=Inches(12.1))

    add_card(s7, 0.45, 5.2, 12.4, 1.95, "Ses Temsili Karşılaştırması: Doğrusal Log-Mel Özeti vs. Pretrained VGGish vs. 2D CNN (Doğrulama Kümesi)")
    add_styled_table(
        s7, 0.6, 5.65, 12.1, 1.35,
        ["Temsil / Model", "Gitar F1", "Piyano F1", "Keman F1", "Vokal F1", "Doğrulama Macro F1", "Bilinen Gitar Negatifinde Yanlış Alarm (FP)"],
        [
            ["Ham Log-Mel Doğrusal Özet (L2 Lojistik Reg.)", "0.9082", "0.9091", "0.7097", "0.8647", "0.8479", "15 / 69 (%21.7 FP) · Piyanolu alt küme: 2/6"],
            ["Pretrained AudioSet VGGish Özeti (256-d)", "0.9608", "0.9517", "0.8532", "0.9481", "0.9284", "7 / 69 (%10.1 FP) · Piyanolu alt küme: 0/6"],
            ["★ Sıfırdan Eğitilen 2D CNN (openMicCnn4c)", "0.9614", "0.9552", "0.8678", "0.9359", "0.9301", "10 / 69 (%14.5 FP) · VGGish seviyesinde!"],
        ],
        col_widths=[3.1, 1.0, 1.0, 1.0, 1.0, 1.5, 3.5],
        font_size=9.2,
    )

    # =========================================================================
    # SLIDE 8: EĞİTİM DİNAMİKLERİ VE OVERFITTING (AŞIRI ÖĞRENME) ANALİZİ
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s8)
    add_header(s8, "7. Eğitim Dinamikleri ve Overfitting (Aşırı Öğrenme) Analizi", "35 Epoch boyunca eğitim/doğrulama kayıp eğrileri ve SpecAugment + CosineAnnealingLR etkisi", 8, total_slides)

    chart2_stream = make_chart_learning_curves(histories)
    add_card(s8, 0.45, 1.25, 12.4, 3.95)
    s8.shapes.add_picture(chart2_stream, Inches(0.6), Inches(1.32), width=Inches(12.1))

    add_card(s8, 0.45, 5.3, 12.4, 1.85, "Eğitim Eğrilerinden Çıkarılan Teknik Bulgular (Overfitting Kontrolü)", bg_color=C_LIGHT_BLUE, border_color=C_BLUE)
    add_bullets(
        s8, 0.65, 5.75, 12.0, 1.35,
        [
            ("2D CNN'de Sıfır Aşırı Öğrenme (Mavi Eğri)", "SpecAugment (zaman/frekans maskeleme), BatchNorm2d, Dropout2d(0.15) ve AdamW ağırlık çürümesi (1e-2) sayesinde CNN doğrulama kaybı 0.3554'ten 0.2245'e kadar monoton düşmüş ve 32. epoch'ta 0.9278 (@0.5) F1'e ulaşmıştır."),
            ("BiLSTM vs. BiRNN Yakınsama Farkı", "BiLSTM (Yeşil) eğitim kaybını 0.1665'e kadar indirirken doğrulama kaybı 6. epoch'tan sonra ~0.30-0.32 bandında yataylaşmıştır (hafif kapasite kaynaklı makas). BiRNN (Turuncu) ise daha düşük kapasiteyle 0.3096 kayıpta dengelenmiştir."),
        ],
        font_size=10.2,
    )

    # =========================================================================
    # SLIDE 9: OLASILIK HATA METRİKLERİ: MSE (BRIER), MAE VE BCE ANALİZİ
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s9)
    add_header(s9, "8. Olasılık Kalibrasyonu ve Hata Metrikleri (MSE, MAE, BCE)", "Resmî test kümesinde (1.595 kesit) sınıf ve model bazında sürekli hata ölçümleri", 9, total_slides)

    chart3_stream = make_chart_error_metrics(metrics)
    add_card(s9, 0.45, 1.25, 12.4, 3.7)
    s9.shapes.add_picture(chart3_stream, Inches(0.55), Inches(1.32), width=Inches(12.2))

    add_card(s9, 0.45, 5.05, 12.4, 2.1, "Sınıf ve Model Bazında Hata Tablosu (MSE / Brier Skoru, MAE ve BCE — Düşük Değer Daha İyi)")
    err_rows = []
    for name in ("RNN", "LSTM", "CNN"):
        m = metrics[name]
        pc = m["per_class"]
        err_rows.append([
            f"{'★ ' if name=='CNN' else ''}{name}",
            f"{m['macro_mse']:.4f}",
            f"{m['macro_mae']:.4f}",
            f"{m['macro_bce']:.4f}",
            f"{pc['guitar']['mse']:.4f} / {pc['guitar']['mae']:.4f}",
            f"{pc['piano']['mse']:.4f} / {pc['piano']['mae']:.4f}",
            f"{pc['violin']['mse']:.4f} / {pc['violin']['mae']:.4f}",
            f"{pc['voice']['mse']:.4f} / {pc['voice']['mae']:.4f}",
        ])
    add_styled_table(
        s9, 0.6, 5.5, 12.1, 1.5,
        ["Model", "Ortalama MSE ↓", "Ortalama MAE ↓", "Ortalama BCE ↓", "Gitar (MSE / MAE)", "Piyano (MSE / MAE)", "Keman (MSE / MAE)", "Vokal (MSE / MAE)"],
        err_rows,
        col_widths=[1.3, 1.3, 1.3, 1.3, 1.72, 1.72, 1.72, 1.74],
        font_size=9.2,
    )

    # =========================================================================
    # SLIDE 10: RESMÎ TEST KÜMESİ SINIFLANDIRMA SONUÇLARI
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s10)
    add_header(s10, "9. Resmî OpenMIC Test Kümesi Sınıflandırma Sonuçları", "Doğrulama kümesinde seçilen sabit eşiklerle 1.595 test kesiti (1.856 bilinen etiket) performansı", 10, total_slides)

    add_card(s10, 0.45, 1.25, 12.4, 2.0, "Model Bazında Genel Resmî Test Karşılaştırması")
    add_styled_table(
        s10, 0.6, 1.7, 12.1, 1.4,
        ["Model", "En İyi Epoch", "Test Macro F1 ↑", "Test Micro F1 ↑", "mAP ↑", "Ortalama ROC-AUC ↑", "Accuracy ↑", "Ortalama Özgüllük (TNR) ↑"],
        [
            ["BiRNN (openMicRnn4c)", "26", "0.8706", "0.8729", "0.9306", "0.8987", "%83.62", "%77.66"],
            ["BiLSTM (openMicLstm4c)", "27", "0.8772", "0.8807", "0.9278", "0.9004", "%84.27", "%75.20"],
            ["★ 2D CNN (openMicCnn4c)", "32", "0.9133", "0.9108", "0.9671", "0.9489", "%88.47", "%83.72"],
        ],
        col_widths=[2.3, 1.1, 1.45, 1.45, 1.35, 1.6, 1.35, 1.5],
        font_size=9.5,
    )

    add_card(s10, 0.45, 3.4, 12.4, 3.75, "Sınıf Bazında Resmî Test Metrikleri (Precision, Recall, F1, AP, AUC, Özgüllük ve Karışıklık Hücreleri)")
    detail_rows = []
    for name in ("CNN", "LSTM", "RNN"):
        pc = metrics[name]["per_class"]
        for cls in TARGET_CLASSES:
            d = pc[cls]
            detail_rows.append([
                f"{'★ ' if name=='CNN' else ''}{name} · {LABELS_TR[cls]}",
                f"{d['threshold']:.2f}",
                str(d["known"]),
                f"{d['precision']:.4f}",
                f"{d['recall']:.4f}",
                f"{d['f1']:.4f}",
                f"{d['ap']:.4f}",
                f"{d['auc']:.4f}",
                f"%{d['tnr']*100:.1f}",
                f"{d['tn']} / {d['fp']} / {d['fn']} / {d['tp']}",
            ])
    add_styled_table(
        s10, 0.6, 3.85, 12.1, 3.15,
        ["Model · Sınıf", "Eşik", "Bilinen", "Precision", "Recall", "F1 Skoru", "AP", "ROC-AUC", "Özgüllük", "TN / FP / FN / TP"],
        detail_rows,
        col_widths=[1.85, 0.75, 0.8, 1.0, 1.0, 1.0, 0.95, 1.0, 1.0, 2.75],
        font_size=8.4,
    )

    # =========================================================================
    # SLIDE 11: GÖRSEL TEST KANITLARI 1 — ROC VE PRECISION-RECALL EĞRİLERİ
    # =========================================================================
    s11 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s11)
    add_header(s11, "10. Görsel Test Kanıtları I: ROC ve Precision-Recall Eğrileri", "Her enstrüman için eşikten bağımsız ayırt edicilik (AUC ve Average Precision) karşılaştırması", 11, total_slides)

    chart4_stream = make_chart_roc_pr(metrics)
    add_card(s11, 0.45, 1.25, 12.4, 5.95)
    s11.shapes.add_picture(chart4_stream, Inches(0.55), Inches(1.32), width=Inches(12.2))

    # =========================================================================
    # SLIDE 12: GÖRSEL TEST KANITLARI 2 — KARIŞIKLIK MATRİSLERİ VE OLASILIK AYRIŞIMI
    # =========================================================================
    s12 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s12)
    add_header(s12, "11. Görsel Test Kanıtları II: 2×2 Karışıklık Matrisleri ve Kalibrasyon", "2D CNN modelinin resmî test kümesindeki doğru/yanlış karar dağılımı ve olasılık kutuplaşması", 12, total_slides)

    chart5_stream = make_chart_confusion_and_calibration(metrics)
    add_card(s12, 0.45, 1.25, 12.4, 5.95)
    s12.shapes.add_picture(chart5_stream, Inches(0.55), Inches(1.32), width=Inches(12.2))

    # =========================================================================
    # SLIDE 13: WEB UYGULAMASI VE GERÇEK ŞARKI TEST ANALİZİ
    # =========================================================================
    s13 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s13)
    add_header(s13, "12. Web Uygulaması ve Gerçek Şarkılarda Nitel Davranış Analizi", "Tek tıkla çalışan HTML/JS arayüzü (web/index.html) ve gerçek MP3 kayıtlarında CNN vs. BiLSTM farkı", 13, total_slides)

    chart6_stream = make_chart_real_songs()
    add_card(s13, 0.45, 1.25, 12.4, 3.85)
    s13.shapes.add_picture(chart6_stream, Inches(0.55), Inches(1.32), width=Inches(12.2))

    add_card(s13, 0.45, 5.2, 12.4, 1.95, "Gerçek Şarkı Deneylerinden Çıkarılan Kritikler (Neden Farklı Şarkılarda Farklı Davranıyorlar?)", bg_color=C_LIGHT_GREEN, border_color=C_GREEN)
    add_bullets(
        s13, 0.65, 5.65, 12.0, 1.45,
        [
            ("Tolgahan Baş - Sigara (Akustik Gitar + Vokal Cover)", "2D CNN Gitar (%87.9 VAR) ve Vokal (%98.7 VAR) kaynaklarını kusursuz yakalarken Keman (%26.0 YOK) ve Piyano (%5.4 YOK) sınıflarını doğru dışlamıştır."),
            ("İbrahim Tatlıses - Mutlu Ol Yeter (Yaylılar + Vokal + Ud/Bağlama)", "Sadece kemanların çaldığı 20–40 sn ve 135–155 sn yaylı sololarında CNN Gitar olasılığını %0.5'e indirmektedir. Ancak ud/bağlama (mızraplı telli sazlar) girdiğinde CNN'in 3×3 yerel filtreleri gerçek bir 'mızrap-tel darbesi' yakalayıp gitar skorunu %48.6'ya (yine de %53.9 eşiğinin altında -> YOK) taşımaktadır. BiLSTM ise uzun süreli yaylı/vokal akışını takip ettiği için mızraplı arka planı %19.8'de bastırmaktadır."),
        ],
        font_size=9.8,
    )

    # =========================================================================
    # SLIDE 14: MİMARİ ÇIKARIMLAR (NEDEN CNN > LSTM > RNN?) VE GELECEK ÇALIŞMALAR
    # =========================================================================
    s14 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s14)
    add_header(s14, "13. Mimari Çıkarımlar ve Gelecek Çalışmalar", "Günün sonunda ne öğrendik? Neden 2D CNN en başarılı çıktı ve BiLSTM neden BiRNN'i geçti?", 14, total_slides)

    add_card(s14, 0.45, 1.3, 4.0, 3.4, "Neden 2D CNN En Başarılı Çıktı?\n(Test F1: %91.33 · mAP: 0.9671)", bg_color=C_LIGHT_BLUE, border_color=C_BLUE)
    add_bullets(
        s14, 0.6, 2.05, 3.7, 2.5,
        [
            ("2B Yerel Zaman-Frekans Filtreleri", "Enstrüman kimliği (tını/timbre) aynı andaki harmonik katların dikey diziliminde ve mızrap/çekiç/yay atağının 2 boyutlu kenarlarında gizlidir."),
            ("Frekans Öteleme Değişmezliği", "RNN/LSTM her adımda 64 Mel bandını tek bir tam bağlı vektör olarak görürken, 2D CNN farklı perdelerdeki (pitch) aynı enstrüman dokusunu ortak 3×3 filtrelerle yakalar."),
        ],
        font_size=10.2,
    )

    add_card(s14, 4.65, 1.3, 4.0, 3.4, "BiLSTM Neden BiRNN'i Geçti?\n(LSTM F1: %87.72 vs. RNN: %87.06)", bg_color=C_LIGHT_GREEN, border_color=C_GREEN)
    add_bullets(
        s14, 4.8, 2.05, 3.7, 2.5,
        [
            ("498 Zaman Adımında Unutma Kapısı", "10 saniyelik kesit 498 adımdan oluşur. Standart tanh RNN uzun dizilerde gradyan sönümlenmesi yaşarken, LSTM hücre durumu (cell state) ve kapılarıyla kesit başındaki enstrüman girişini korur."),
            ("Keman Duyarlılığında Fark", "Sürekli yay çekişi gerektiren Keman sınıfında BiLSTM Recall (%95.4) ve F1 (0.8654), BiRNN'in (0.8527) belirgin şekilde önüne geçmiştir."),
        ],
        font_size=10.2,
    )

    add_card(s14, 8.85, 1.3, 4.0, 3.4, "Veri ve Ön İşlemenin Önemi\n(En Kritik Mühendislik Dersi)", bg_color=C_LIGHT_AMBER, border_color=C_AMBER)
    add_bullets(
        s14, 9.0, 2.05, 3.7, 2.5,
        [
            ("Normalizasyon > Model Boyutu", "Giriş standardizasyonu (x−μ)/σ ve pos_weight olmadan en iyi model %70.6 F1'de kalırken, doğru ön işleme ve kalibrasyonla başarı %91.3'e çıkmıştır."),
            ("Özgüllük Dengeli Eşik", "Kısmi etiketli veride saf F1 maksimizasyonu eşikleri çökertmektedir; TNR (Özgüllük) kısıtlı eşik seçimi yanlış pozitifleri %50+ azaltmıştır."),
        ],
        font_size=10.2,
    )

    add_card(s14, 0.45, 4.9, 12.4, 2.25, "Gelecek Çalışmalar (Uzun Vadeli Otomatik Müzik Transkripsiyonu Vizyonu)")
    add_bullets(
        s14, 0.65, 5.4, 12.0, 1.65,
        [
            ("1. Kare Bazlı Aktivite Tespiti (SED) ve Kaynak Ayırma", "10 saniyelik pencere tahminlerini 0.1 saniyelik kare düzeyine indirmek ve Demucs / HTDemucs mimarileriyle gitar, piyano, keman ve vokali bağımsız ses kanallarına (stem) ayırmak."),
            ("2. Otomatik Nota, Akor ve Tablatür Çıkarımı (AMT)", "Ayrıştırılan gitar ve piyano kanallarından temel frekans (F0 / çoklu perde) tahmini yaparak MIDI, MusicXML nota kağıdı ve gitar tel/perde tablatürü üretmek."),
            ("3. Türk Müziği Enstrümanlarıyla Genişletme", "Ud, bağlama, kanun ve ney gibi makam müziği sazlarını içeren ek veri kümeleriyle mızraplı telli saz ayrımını genişletmek."),
        ],
        font_size=10.3,
    )

    # =========================================================================
    # SLIDE 15: KAYNAKÇA (REFERENCES)
    # =========================================================================
    s15 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s15)
    add_header(s15, "14. Kaynakça", "Veri setleri, derin öğrenme mimarileri ve çok etiketli müzik analizi literatür referansları", 15, total_slides)

    add_card(s15, 0.45, 1.3, 12.4, 5.85, "Akademik Yayınlar ve Veri Seti Kaynakları")
    refs = [
        ("OpenMIC-2018 Veri Seti ve Makalesi", "Humphrey, E. J., Durand, S., & McFee, B. (2018). OpenMIC-2018: An Open Data-set for Multiple Instrument Recognition. 19th International Society for Music Information Retrieval Conference (ISMIR), 438–444. https://ismir2018.ismir.net/doc/pdfs/193_Paper.pdf  ·  Zenodo DOI: https://doi.org/10.5281/zenodo.1432913"),
        ("IRMAS Veri Seti (Çoklu Enstrüman Karşılaştırması)", "Bosch, J. J., Janer, J., Fuhrmann, F., & Herrera, P. (2012). A Comparison of Sound Segregation Techniques for Predominant Instrument Recognition in Musical Audio Signals. ISMIR, 559–564. https://www.upf.edu/web/mtg/irmas"),
        ("MedleyDB & Slakh2100 Çok Kanallı Veri Setleri", "Bittner, R. M. et al. (2014). MedleyDB: A Multitrack Dataset for Annotation-Intensive MIR Research. ISMIR. https://medleydb.weebly.com/  ·  Manilow, E. et al. (2019). Cutting Music Source Separation Some Slakh: A Dataset to Study the Impact of Training Data Quality. IEEE WASPAA. http://www.slakh.com/"),
        ("AudioSet & VGGish Ses Gömmeleri", "Gemmeke, J. F. et al. (2017). Audio Set: An Ontology and Human-Labeled Dataset for Audio Events. IEEE ICASSP, 776–780. https://research.google.com/audioset/  ·  Hershey, S. et al. (2017). CNN Architectures for Large-Scale Audio Classification. IEEE ICASSP. https://arxiv.org/abs/1609.09430"),
        ("PANNs & Müzik Etiketlemede 2D CNN / CRNN Mimarileri", "Kong, Q., Cao, Y., Iqbal, T., Wang, Y., Wang, W., & Plumbley, M. D. (2020). PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition. IEEE/ACM Transactions on Audio, Speech, and Language Processing, 28, 2880–2894. https://arxiv.org/abs/1912.10211  ·  Choi, K. et al. (2017). Convolutional Recurrent Neural Networks for Music Classification. IEEE ICASSP. https://arxiv.org/abs/1609.04243"),
        ("LSTM, Zamansal Dikkat (Attention Pooling) ve SpecAugment", "Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation, 9(8), 1735–1780.  ·  McFee, B., Salamon, J., & Bello, J. P. (2018). Adaptive Pooling Operators for Weakly Labeled Sound Event Detection. IEEE/ACM TASLP. https://arxiv.org/abs/1804.10070  ·  Park, D. S. et al. (2019). SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition. Interspeech. https://arxiv.org/abs/1904.08779"),
        ("OpenMIC Eksik Etiket (Missing Label) ve Kalibrasyon", "Castellon, R., Donahue, C., & Liang, P. (2021). Codified Audio Language Modeling Learns Useful Representations for Music Information Retrieval. ISMIR. https://arxiv.org/abs/2107.05677"),
    ]
    add_bullets(s15, 0.65, 1.85, 12.0, 5.15, refs, font_size=9.7, spacing=7)

    out_pptx = ROOT / "docs/projectPresentation.pptx"
    prs.save(str(out_pptx))
    print(f"Saved 15-slide presentation to {out_pptx} ({out_pptx.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_presentation()
