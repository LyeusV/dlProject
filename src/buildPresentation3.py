"""Generate presentation3.pptx: Clean white/purple theme, 16 slides with 20-instrument overview, probability response/threshold charts, simplified tables, and RNN/LSTM/2D CNN naming."""
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for sub in ("", "src/data", "src/model", "src/model/train"):
    sys.path.insert(0, str(ROOT / sub) if sub else str(ROOT))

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
from trainLstm import DATA

# --- Modern White & Purple Palette (lyeusv style) ---
C_BG = RGBColor(255, 255, 255)            # Pure crisp white background (#FFFFFF)
C_SURFACE = RGBColor(248, 247, 252)       # Subtle cool violet-tinted white (#F8F7FC)
C_PURPLE_SOFT = RGBColor(243, 238, 255)   # Soft purple highlight card (#F3EEFF)
C_PURPLE = RGBColor(109, 40, 217)         # Primary vibrant purple accent (#6D28D9)
C_PURPLE_DARK = RGBColor(46, 16, 101)     # Deep violet-navy for table headers (#2E1065)
C_INK = RGBColor(15, 23, 42)              # Crisp slate-black text (#0F172A)
C_MUTED = RGBColor(100, 116, 139)         # Balanced slate for captions (#64748B)
C_BORDER = RGBColor(226, 232, 240)        # Clean border (#E2E8F0)
C_BORDER_PURPLE = RGBColor(196, 181, 253) # Soft violet border (#C4B5FD)

# Distinct Model Colors for Charts (High visibility on projector)
HEX_CNN = "#E11D48"   # Vibrant Crimson Red for 2D CNN
HEX_LSTM = "#16A34A"  # Emerald Green for LSTM
HEX_RNN = "#2563EB"   # Royal Blue for RNN
HEX_PURPLE = "#6D28D9"

FONT_HEADING = "Georgia"
FONT_BODY = "Aptos"

LABELS_TR = {
    "guitar": "Gitar",
    "piano": "Piyano",
    "violin": "Keman",
    "voice": "Vokal",
}


def compute_focus4_metrics():
    """Load the 4-class models, training history, and official test predictions."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = list(TARGET_CLASSES)
    mapping = json.loads((DATA / "class-map.json").read_text(encoding="utf8"))
    columns = [mapping[name] for name in classes]
    lock = json.loads((ROOT / "docs/model/validationThresholds.json").read_text(encoding="utf8"))

    histories = {}
    models = {}
    for name, (run, constructor) in MODELS.items():
        best_state = torch.load(ROOT / "models" / f"{run}Best.pt", map_location="cpu", weights_only=True)
        histories[name] = best_state["history"]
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

    scores = {name: [] for name in models}
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(keys), 32):
            batch_mel = list(pool.map(lambda k: log_mel(audio_path(k)), keys[start : start + 32]))
            batch = torch.from_numpy(np.stack(batch_mel)).to(device)
            for name, model in models.items():
                scores[name].append(model(batch).sigmoid().cpu().numpy())

    probs = {name: np.concatenate(batches) for name, batches in scores.items()}

    metrics = {}
    for name in ("RNN", "LSTM", "CNN"):
        p = np.clip(probs[name], 1e-6, 1 - 1e-6)
        th = np.array(lock[name]["thresholds"])
        dec = p >= th
        per_class = {}
        f1s, aucs, accs, mses, maes, bces = [], [], [], [], [], []
        total_correct, total_known = 0, 0
        for i, cls in enumerate(classes):
            m = known[:, i]
            y_bin = truth[m, i].astype(np.float32)
            pi = p[m, i]
            di = dec[m, i]
            tb = truth[m, i]

            tp = int((di & tb).sum())
            fp = int((di & ~tb).sum())
            fn = int((~di & tb).sum())
            tn = int((~di & ~tb).sum())
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            acc = (tp + tn) / max(tp + tn + fp + fn, 1)
            total_correct += tp + tn
            total_known += tp + tn + fp + fn

            mse = float(np.mean((pi - y_bin) ** 2))
            mae = float(np.mean(np.abs(pi - y_bin)))
            bce = float(-np.mean(y_bin * np.log(pi) + (1 - y_bin) * np.log(1 - pi)))

            _, hits, false_hits = rank_counts(tb, pi)
            tpr = np.r_[0, hits / tb.sum()]
            fpr = np.r_[0, false_hits / (~tb).sum()]
            auc = float(np.trapezoid(tpr, fpr))

            per_class[cls] = dict(
                threshold=float(th[i]),
                known=int(m.sum()),
                tp=tp, fp=fp, fn=fn, tn=tn,
                precision=prec, recall=rec, f1=f1, accuracy=acc,
                mse=mse, mae=mae, bce=bce,
                auc=auc,
                fpr=fpr, tpr=tpr,
                pos_probs=pi[tb],
                neg_probs=pi[~tb],
            )
            f1s.append(f1); aucs.append(auc); accs.append(acc)
            mses.append(mse); maes.append(mae); bces.append(bce)

        metrics[name] = dict(
            macro_f1=float(np.mean(f1s)),
            macro_auc=float(np.mean(aucs)),
            overall_acc=float(total_correct / max(total_known, 1)),
            macro_mse=float(np.mean(mses)),
            macro_mae=float(np.mean(maes)),
            macro_bce=float(np.mean(bces)),
            per_class=per_class,
        )
    return histories, metrics


def fig_to_stream(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def chart_threshold_response(metrics):
    """4-panel chart showing how each class responds across probability thresholds [0.0 - 1.0]."""
    plt.rcParams["font.sans-serif"] = "Segoe UI"
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 4.7), facecolor="white")
    classes = list(TARGET_CLASSES)
    cnn = metrics["CNN"]["per_class"]

    for idx, cls in enumerate(classes):
        ax = axes[idx // 2, idx % 2]
        d = cnn[cls]
        bins = np.linspace(0, 1, 21)

        ax.hist(
            d["neg_probs"],
            bins=bins,
            alpha=0.75,
            color="#3B82F6",
            edgecolor="white",
            label=f"Gerçekte Yok (0) · n={d['tn'] + d['fp']}",
            density=True,
        )
        ax.hist(
            d["pos_probs"],
            bins=bins,
            alpha=0.78,
            color="#E11D48",
            edgecolor="white",
            label=f"Gerçekte Var (1) · n={d['tp'] + d['fn']}",
            density=True,
        )
        ax.axvline(
            d["threshold"],
            color="#6D28D9",
            linestyle="--",
            linewidth=2.4,
            label=f"Seçilen Threshold: {d['threshold']:.2f}",
        )

        # Shade low zone vs high confidence zone
        ax.axvspan(0, d["threshold"], color="#EFF6FF", alpha=0.35, zorder=0)
        ax.axvspan(d["threshold"], 1.0, color="#FFF1F2", alpha=0.35, zorder=0)

        ax.set_title(
            f"{LABELS_TR[cls]} · Olasılık Tepki Dağılımı (F1: {d['f1']:.3f} · Precision: %{d['precision']*100:.1f})",
            fontsize=11.5,
            fontweight="bold",
            color="#0F172A",
            pad=8,
        )
        ax.set_xlabel("Modelin Ürettiği Tahmin Olasılığı (0.00 – 1.00)", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Yoğunluk", fontsize=9.5)
        ax.set_xlim(0, 1.0)
        ax.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
        ax.legend(fontsize=8.8, loc="upper center", frameon=True, facecolor="white", edgecolor="#E2E8F0")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig_to_stream(fig)


def chart_learning_and_loss(histories):
    """Vibrant Red (2D CNN), Green (LSTM), Blue (RNN) learning curves."""
    plt.rcParams["font.sans-serif"] = "Segoe UI"
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.1), facecolor="white")
    styles = {
        "CNN": (HEX_CNN, "-", 2.6, "2D CNN (Best Ep.32 · F1: 0.928)"),
        "LSTM": (HEX_LSTM, "-", 2.2, "LSTM (Best Ep.27 · F1: 0.880)"),
        "RNN": (HEX_RNN, "-", 2.2, "RNN (Best Ep.26 · F1: 0.875)"),
    }
    ax1, ax2 = axes
    for name in ("CNN", "LSTM", "RNN"):
        color, ls, lw, lbl = styles[name]
        h = histories[name]
        eps = [r["epoch"] for r in h]
        va_l = [r["validationLoss"] for r in h]
        va_f1 = [r["macroF1"] for r in h]
        best_r = max(h, key=lambda r: r["macroF1"])

        ax1.plot(eps, va_l, color=color, linestyle=ls, linewidth=lw, label=f"{name} Validation Loss")
        ax2.plot(eps, va_f1, color=color, linestyle=ls, linewidth=lw, label=lbl)
        ax2.scatter([best_r["epoch"]], [best_r["macroF1"]], color=color, s=55, zorder=5)

    cnn_h = histories["CNN"]
    ax1.plot([r["epoch"] for r in cnn_h], [r["trainLoss"] for r in cnn_h],
             color=HEX_CNN, linestyle="--", alpha=0.45, lw=1.6, label="2D CNN Train Loss")

    ax1.set_title("Validation & Train Loss (BCE ↓)", fontsize=12.5, fontweight="bold", color="#0F172A", pad=10)
    ax1.set_xlabel("Epoch", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Loss", fontsize=10.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4, color="#CBD5E1")
    ax1.legend(fontsize=9.5, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    ax2.set_title("Validation Macro F1 Gelişimi (↑)", fontsize=12.5, fontweight="bold", color="#0F172A", pad=10)
    ax2.set_xlabel("Epoch", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Macro F1", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0.76, 0.95)
    ax2.grid(True, linestyle="--", alpha=0.4, color="#CBD5E1")
    ax2.legend(fontsize=9.5, loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig_to_stream(fig)


def chart_roc_and_cm(metrics):
    """Colorful ROC curves (Red CNN, Green LSTM, Blue RNN) and vibrant Purple Confusion Matrices."""
    fig, axes = plt.subplots(2, 4, figsize=(12.6, 5.5), facecolor="white")
    classes = list(TARGET_CLASSES)
    styles = {
        "CNN": (HEX_CNN, "-", 2.5),
        "LSTM": (HEX_LSTM, "--", 2.0),
        "RNN": (HEX_RNN, "-.", 1.9),
    }

    for i, cls in enumerate(classes):
        ax_roc = axes[0, i]
        for name in ("CNN", "LSTM", "RNN"):
            d = metrics[name]["per_class"][cls]
            c, ls, lw = styles[name]
            ax_roc.plot(d["fpr"], d["tpr"], color=c, linestyle=ls, lw=lw, label=f"{name} ({d['auc']:.3f})")
        ax_roc.plot([0, 1], [0, 1], color="#94A3B8", linestyle=":", lw=1.0)
        ax_roc.set_title(f"{LABELS_TR[cls]} · ROC Curve", fontsize=11.5, fontweight="bold", color="#0F172A")
        ax_roc.set_xlabel("False Positive Rate", fontsize=9)
        ax_roc.set_ylabel("True Positive Rate", fontsize=9)
        ax_roc.grid(True, linestyle="--", alpha=0.4, color="#CBD5E1")
        ax_roc.legend(fontsize=8.2, loc="lower right", frameon=True, facecolor="white")
        ax_roc.spines["top"].set_visible(False)
        ax_roc.spines["right"].set_visible(False)

        ax_cm = axes[1, i]
        d_cnn = metrics["CNN"]["per_class"][cls]
        mat = np.array([[d_cnn["tn"], d_cnn["fp"]], [d_cnn["fn"], d_cnn["tp"]]])
        pct = mat / mat.sum(axis=1, keepdims=True) * 100
        ax_cm.imshow(mat, cmap="Purples", vmin=0, vmax=mat.max() * 1.15)
        for (r, c_idx), val in np.ndenumerate(mat):
            txt_c = "white" if val > mat.max() * 0.52 else "#1E1B4B"
            ax_cm.text(c_idx, r, f"{val}\n(%{pct[r, c_idx]:.1f})", ha="center", va="center",
                       color=txt_c, fontsize=10, fontweight="bold")
        ax_cm.set_xticks([0, 1], ["Tahmin: Yok", "Tahmin: Var"], fontsize=9, fontweight="bold")
        ax_cm.set_yticks([0, 1], ["Gerçek: Yok", "Gerçek: Var"], fontsize=9, fontweight="bold")
        ax_cm.set_title(f"2D CNN · {LABELS_TR[cls]} (F1: {d_cnn['f1']:.3f})", fontsize=11, fontweight="bold", color="#4C1D95")

    fig.tight_layout()
    return fig_to_stream(fig)


def chart_errors_mse_mae(metrics):
    """Colorful grouped bar chart for Test MSE and MAE across instruments."""
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.8), facecolor="white")
    classes = list(TARGET_CLASSES)
    cls_labels = [LABELS_TR[c] for c in classes]
    x = np.arange(len(classes))
    w = 0.25
    colors = {"CNN": HEX_CNN, "LSTM": HEX_LSTM, "RNN": HEX_RNN}

    for ax, (m_key, title, ymax) in zip(
        axes,
        [
            ("mse", "Test MSE / Ortalama Kare Hata (↓ Düşük İyi)", 0.19),
            ("mae", "Test MAE / Mutlak Olasılık Hatası (↓ Düşük İyi)", 0.33),
        ],
    ):
        for idx, name in enumerate(("CNN", "LSTM", "RNN")):
            vals = [metrics[name]["per_class"][c][m_key] for c in classes]
            bars = ax.bar(x + (idx - 1) * w, vals, w, label=name, color=colors[name], alpha=0.92, edgecolor="white")
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width()/2, h + ymax * 0.02, f"{h:.3f}",
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A")
        ax.set_title(title, fontsize=12, fontweight="bold", color="#0F172A", pad=10)
        ax.set_xticks(x, cls_labels, fontsize=10.5, fontweight="bold")
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", linestyle="--", alpha=0.4, color="#CBD5E1")
        ax.legend(fontsize=9.5, frameon=True, facecolor="white", edgecolor="#E2E8F0")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig_to_stream(fig)


# --- Slide Layout Helpers ---
def set_bg(slide, color=C_BG):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, kicker, title_text, page_no, total_pages=16):
    top_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    top_bar.fill.solid(); top_bar.fill.fore_color.rgb = C_PURPLE; top_bar.line.fill.background()

    kb = slide.shapes.add_textbox(Inches(0.65), Inches(0.22), Inches(9.0), Inches(0.32))
    kp = kb.text_frame.paragraphs[0]
    kp.text = kicker.upper()
    kp.font.name = FONT_BODY
    kp.font.size = Pt(11.5)
    kp.font.bold = True
    kp.font.color.rgb = C_PURPLE

    tb = slide.shapes.add_textbox(Inches(0.65), Inches(0.48), Inches(10.8), Inches(0.65))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title_text
    p.font.name = FONT_HEADING
    p.font.size = Pt(25)
    p.font.bold = True
    p.font.color.rgb = C_INK

    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(11.85), Inches(0.32), Inches(0.85), Inches(0.42))
    pill.adjustments[0] = 0.5
    pill.fill.solid(); pill.fill.fore_color.rgb = C_PURPLE_SOFT
    pill.line.color.rgb = C_BORDER_PURPLE
    np_p = pill.text_frame.paragraphs[0]
    np_p.alignment = PP_ALIGN.CENTER
    np_p.text = f"{page_no:02d}"
    np_p.font.name = FONT_BODY
    np_p.font.size = Pt(13)
    np_p.font.bold = True
    np_p.font.color.rgb = C_PURPLE

    div = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.18), Inches(12.033), Inches(0.015))
    div.fill.solid(); div.fill.fore_color.rgb = C_BORDER; div.line.fill.background()


def add_card(slide, left, top, width, height, title=None, bg=C_SURFACE, border=C_BORDER, accent_left=False):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.adjustments[0] = 0.025
    card.fill.solid(); card.fill.fore_color.rgb = bg
    card.line.color.rgb = border
    card.line.width = Pt(1.2)

    if accent_left:
        stripe = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(0.1), Inches(height))
        stripe.fill.solid(); stripe.fill.fore_color.rgb = C_PURPLE; stripe.line.fill.background()

    if title:
        offset_x = 0.28 if accent_left else 0.24
        tb = slide.shapes.add_textbox(Inches(left + offset_x), Inches(top + 0.18), Inches(width - offset_x - 0.2), Inches(0.45))
        tf = tb.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.font.name = FONT_BODY
        p.font.size = Pt(16.5)
        p.font.bold = True
        p.font.color.rgb = C_PURPLE_DARK
    return card


def add_metric_card(slide, left, top, width, height, big_value, label, sublabel="", highlight=False):
    bg = C_PURPLE_SOFT if highlight else C_SURFACE
    border = C_BORDER_PURPLE if highlight else C_BORDER
    add_card(slide, left, top, width, height, bg=bg, border=border)

    tb = slide.shapes.add_textbox(Inches(left + 0.2), Inches(top + 0.18), Inches(width - 0.4), Inches(height - 0.3))
    tf = tb.text_frame; tf.word_wrap = True

    p1 = tf.paragraphs[0]
    p1.text = big_value
    p1.font.name = FONT_HEADING
    p1.font.size = Pt(31)
    p1.font.bold = True
    p1.font.color.rgb = C_PURPLE if highlight else C_INK

    p2 = tf.add_paragraph()
    p2.text = label
    p2.font.name = FONT_BODY
    p2.font.size = Pt(14.5)
    p2.font.bold = True
    p2.font.color.rgb = C_INK
    p2.space_before = Pt(4)

    if sublabel:
        p3 = tf.add_paragraph()
        p3.text = sublabel
        p3.font.name = FONT_BODY
        p3.font.size = Pt(12)
        p3.font.color.rgb = C_MUTED
        p3.space_before = Pt(2)


def add_bullets(slide, left, top, width, height, items, font_size=15.0, spacing=11):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame; tf.word_wrap = True
    for i, text in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(spacing)
        p.font.name = FONT_BODY
        p.font.size = Pt(font_size)
        r_dot = p.add_run()
        r_dot.text = "•  "
        r_dot.font.bold = True
        r_dot.font.color.rgb = C_PURPLE
        r_txt = p.add_run()
        r_txt.text = text
        r_txt.font.color.rgb = C_INK


def add_table(slide, left, top, width, height, headers, rows, col_widths=None, font_size=12.0):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table
    if col_widths:
        for i, w in enumerate(col_widths):
            table.columns[i].width = Inches(w)

    for c_idx, h in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid(); cell.fill.fore_color.rgb = C_PURPLE_DARK
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.name = FONT_BODY
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = C_BG
        p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER

    for r_idx, row in enumerate(rows):
        hi = str(row[0]).startswith("★")
        bg = C_PURPLE_SOFT if hi else (C_BG if r_idx % 2 == 0 else C_SURFACE)
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx + 1, c_idx)
            cell.fill.solid(); cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.name = FONT_BODY
            p.font.size = Pt(font_size)
            p.font.bold = hi or c_idx == 0
            p.font.color.rgb = C_PURPLE if hi else C_INK
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
    return table


def main():
    print("Computing metrics and generating vibrant charts for presentation3.pptx...")
    histories, metrics = compute_focus4_metrics()

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    total = 16

    # =========================================================================
    # SLIDE 1: KAPAK
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1)

    left_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.25), Inches(7.5))
    left_bar.fill.solid(); left_bar.fill.fore_color.rgb = C_PURPLE; left_bar.line.fill.background()

    add_card(s1, 9.7, 0.55, 3.0, 1.25, bg=C_SURFACE, border=C_BORDER_PURPLE)
    tb_l = s1.shapes.add_textbox(Inches(9.8), Inches(0.95), Inches(2.8), Inches(0.5))
    p_l = tb_l.text_frame.paragraphs[0]; p_l.alignment = PP_ALIGN.CENTER
    p_l.text = "[Üniversite Logosu]"; p_l.font.name = FONT_BODY; p_l.font.size = Pt(12); p_l.font.color.rgb = C_MUTED

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.4), Inches(11.3), Inches(2.9))
    tf = tb.text_frame; tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = "DERİN ÖĞRENMEYE GİRİŞ"
    p0.font.name = FONT_BODY; p0.font.size = Pt(14); p0.font.bold = True; p0.font.color.rgb = C_PURPLE

    p1 = tf.add_paragraph()
    p1.text = "Derin Öğrenme Tabanlı Çoklu Müzik Enstrümanı\nve Vokal Tespiti"
    p1.font.name = FONT_HEADING; p1.font.size = Pt(36); p1.font.bold = True; p1.font.color.rgb = C_INK
    p1.space_before = Pt(10); p1.space_after = Pt(14)

    p2 = tf.add_paragraph()
    p2.text = "OpenMIC-2018 Üzerinde 2D CNN, LSTM ve RNN Mimarilerinin Karşılaştırılması"
    p2.font.name = FONT_BODY; p2.font.size = Pt(18); p2.font.color.rgb = C_MUTED

    add_card(s1, 0.9, 4.75, 11.5, 2.05, bg=C_PURPLE_SOFT, border=C_BORDER_PURPLE, accent_left=True)
    add_bullets(
        s1, 1.25, 5.0, 10.9, 1.65,
        [
            "Öğrenci: [Ad Soyad]  ·  [Öğrenci Numarası]",
            "Öğretim Elemanı: [Yeşim Hoca Tam Adı / Unvanı]",
            "Odak Sınıflar: Gitar, Piyano, Keman ve Vokal  ·  Multi-Label Classification",
        ],
        font_size=15,
        spacing=10,
    )

    # =========================================================================
    # SLIDE 2: PROJENİN AMACI VE PROBLEM TANIMI
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    set_bg(s2)
    add_header(s2, "Projenin Amacı", "Polifonik müzikte çok etiketli enstrüman ve vokal tespiti", 2, total)

    add_card(s2, 0.65, 1.45, 5.85, 5.4, "Problem Tanımı", accent_left=True)
    add_bullets(
        s2, 1.0, 2.15, 5.25, 4.4,
        [
            "Gerçek şarkılarda birden fazla enstrüman ve vokal aynı anda çalar.",
            "Sınıflar birbirini dışlamadığı için tek etiketli Softmax yerine her sınıf için bağımsız Sigmoid aktivasyonu kullanılır.",
            "Akustik tınısı birbirinden net ayrışan 4 ana kaynak hedeflenmiştir: Gitar, Piyano, Keman ve Vokal.",
            "Aynı spektrogram girdisi üzerinde 2D CNN, LSTM ve RNN mimarileri sıfırdan eğitilerek kıyaslanmıştır.",
        ],
        font_size=15.5,
        spacing=14,
    )

    add_card(s2, 6.8, 1.45, 5.85, 5.4, "Uçtan Uca Sistem Akışı", bg=C_PURPLE_SOFT, border=C_BORDER_PURPLE)
    steps = [
        ("01 · Ses Pencereleme", "MP3 / WAV / OGG kayıtları 22.050 Hz mono sinyale dönüştürülür ve 10 saniyelik kesitlere ayrılır."),
        ("02 · Log-Mel Spectrogram", "Her 10 saniyelik kesitten 498 × 64 boyutunda zaman-frekans matrisi çıkarılır."),
        ("03 · Feature Standardization", "Mel bantları eğitim kümesi istatistikleriyle normalize edilerek modele verilir."),
        ("04 · Multi-Label Çıkarım", "Doğrulama kümesinde kalibre edilen eşiklerle var/yok kararı ve olasılık skoru üretilir."),
    ]
    for idx, (st_t, st_d) in enumerate(steps):
        cy = 2.15 + idx * 1.18
        add_card(s2, 7.05, cy, 5.35, 1.05, bg=C_BG, border=C_BORDER_PURPLE)
        tb = s2.shapes.add_textbox(Inches(7.22), Inches(cy + 0.1), Inches(5.0), Inches(0.88))
        tf = tb.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]; p.text = st_t; p.font.name = FONT_BODY; p.font.size = Pt(13.5); p.font.bold = True; p.font.color.rgb = C_PURPLE
        p2 = tf.add_paragraph(); p2.text = st_d; p2.font.name = FONT_BODY; p2.font.size = Pt(12); p2.font.color.rgb = C_INK

    # =========================================================================
    # SLIDE 3: VERİ SETİ (OPENMIC-2018 YAPISI)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    set_bg(s3)
    add_header(s3, "Veri Seti", "OpenMIC-2018 yapısı ve kısmi etiket dağılımı", 3, total)

    add_metric_card(s3, 0.65, 1.45, 3.8, 1.55, "20.000", "Müzik Kesiti (10 sn)", "Sanatçı ayrık train / val / test", highlight=True)
    add_metric_card(s3, 4.75, 1.45, 3.8, 1.55, "%89.7", "Etiketsiz Hücre Oranı", "Kayıp hesabında maskelenir (Y_mask)")
    add_metric_card(s3, 8.85, 1.45, 3.8, 1.55, "%64.2", "Pozitif Etiket Oranı", "Bilinen etiketlerde pozitif yanlılık")

    add_card(s3, 0.65, 3.25, 5.9, 3.7, "Veri Bölümleri (Sanatçı Sızıntısı Önlenmiş)")
    add_table(
        s3, 0.85, 3.85, 5.5, 2.85,
        ["Split", "Toplam Kesit", "Sanatçı", "4 Odak Sınıfı Bilinen"],
        [
            ["Train", "12.006 (%60.0)", "4.094", "3.604 Kesit"],
            ["Validation", "2.906 (%14.5)", "1.024", "863 Kesit"],
            ["Official Test", "5.085 (%25.4)", "1.709", "1.595 Kesit"],
            ["Hariç Tutulan", "3 (%0.01)", "1", "Ayrıldı"],
            ["★ Toplam", "20.000", "6.828", "6.062 Kesit"],
        ],
        col_widths=[1.4, 1.4, 1.1, 1.6],
        font_size=11.5,
    )

    add_card(s3, 6.8, 3.25, 5.85, 3.7, "Odak Sınıfların Bilinen Etiket Sayıları")
    add_table(
        s3, 7.0, 3.85, 5.45, 2.85,
        ["Sınıf", "Train (1 / 0)", "Val (1 / 0)", "Test (1 / 0)", "Pozitif Oranı"],
        [
            ["Gitar", "647 / 293", "205 / 69", "286 / 150", "%68.8"],
            ["Piyano", "750 / 337", "135 / 83", "285 / 130", "%69.0"],
            ["Keman", "634 / 498", "145 / 124", "394 / 237", "%56.0"],
            ["Vokal", "611 / 346", "153 / 80", "224 / 150", "%63.8"],
            ["★ Toplam", "2.642 / 1.474", "638 / 356", "1.189 / 667", "%64.2"],
        ],
        col_widths=[1.15, 1.15, 1.05, 1.1, 1.0],
        font_size=11.5,
    )

    # =========================================================================
    # SLIDE 4 (NEW): OPENMIC-2018'DEKİ 20 ENSTRÜMAN VE VERİ SETİ ÖZELLİKLERİ
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    set_bg(s4)
    add_header(s4, "Veri Seti İçeriği", "OpenMIC-2018 içindeki 20 ses sınıfı ve etiketleme özellikleri", 4, total)

    add_card(s4, 0.65, 1.45, 7.35, 5.5, "Veri Setinde Yer Alan 20 Ses Sınıfı")

    # Highlighted 4 Focus Instruments at top of the left card
    add_card(s4, 0.9, 2.05, 6.85, 1.25, "★ Projenin 4 Odak Sınıfı (En Yüksek Etiket Desteğine Sahip Kaynaklar)", bg=C_PURPLE_SOFT, border=C_BORDER_PURPLE)
    focus_chips = [
        ("Gitar (Guitar)", "1.650 Bilinen Kesit"),
        ("Piyano (Piano)", "1.720 Bilinen Kesit"),
        ("Keman (Violin)", "2.033 Bilinen Kesit"),
        ("Vokal (Voice)", "1.564 Bilinen Kesit"),
    ]
    for idx, (f_name, f_sub) in enumerate(focus_chips):
        cx = 1.05 + idx * 1.66
        chip = add_card(s4, cx, 2.55, 1.56, 0.62, bg=C_BG, border=C_PURPLE)
        tb = s4.shapes.add_textbox(Inches(cx + 0.05), Inches(2.58), Inches(1.46), Inches(0.55))
        tf = tb.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER; p.text = f_name; p.font.name = FONT_BODY; p.font.size = Pt(11); p.font.bold = True; p.font.color.rgb = C_PURPLE
        p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER; p2.text = f_sub; p2.font.name = FONT_BODY; p2.font.size = Pt(9.5); p2.font.color.rgb = C_MUTED

    # Other 16 Instruments in a clean 4x4 grid
    tb_o = s4.shapes.add_textbox(Inches(0.9), Inches(3.42), Inches(6.8), Inches(0.35))
    po = tb_o.text_frame.paragraphs[0]; po.text = "Diğer 16 Enstrüman Sınıfı"; po.font.name = FONT_BODY; po.font.size = Pt(14); po.font.bold = True; po.font.color.rgb = C_INK

    other_16 = [
        "Akordeon (Accordion)", "Banjo (Banjo)", "Bas (Bass)", "Viyolonsel (Cello)",
        "Klarnet (Clarinet)", "Zil (Cymbals)", "Davul (Drums)", "Flüt (Flute)",
        "Tokmaklı (Mallet)", "Mandolin (Mandolin)", "Org (Organ)", "Saksafon (Saxophone)",
        "Sentezleyici (Synth)", "Trombon (Trombone)", "Trompet (Trumpet)", "Ukulele (Ukulele)",
    ]
    for idx, o_name in enumerate(other_16):
        r_i = idx // 4
        c_i = idx % 4
        ox = 0.9 + c_i * 1.72
        oy = 3.85 + r_i * 0.72
        add_card(s4, ox, oy, 1.62, 0.58, bg=C_BG, border=C_BORDER)
        tb = s4.shapes.add_textbox(Inches(ox + 0.05), Inches(oy + 0.14), Inches(1.52), Inches(0.35))
        p = tb.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        p.text = o_name; p.font.name = FONT_BODY; p.font.size = Pt(10.5); p.font.bold = True; p.font.color.rgb = C_INK

    # Right Card: Important Dataset Characteristics
    add_card(s4, 8.25, 1.45, 4.4, 5.5, "Veri Seti Hakkında Önemli Bilgiler", accent_left=True)
    add_bullets(
        s4, 8.6, 2.15, 3.85, 4.6,
        [
            "Kayıtlar, Free Music Archive (FMA) üzerindeki Creative Commons lisanslı gerçek şarkılardan alınmış 10 saniyelik kesitlerdir.",
            "Tek nota veya stüdyo demosu değil; rock, klasik, caz, elektronik ve halk müziği türlerinde tam polifonik mikslerdir.",
            "Her etiket birden fazla dinleyicinin oylamasıyla üretilmiş [0, 1] arası bir uzlaşma skoruna (Y_true) sahiptir; ≥ 0.5 olanlar pozitif kabul edilir.",
            "Mandolin, Ukulele ve Banjo gibi yakın tınılı sınıflarda insan uzlaşması düşükken; Gitar, Piyano, Keman ve Vokal en net ayrışan 4 ana sınıftır.",
        ],
        font_size=13.5,
        spacing=11,
    )

    # =========================================================================
    # SLIDE 5: ÖN İŞLEME VE LOG-MEL SPEKTROGRAMI
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    set_bg(s5)
    add_header(s5, "Ön İşleme ve Özellik Çıkarımı", "Ses dalgasından 498 × 64 Log-Mel matrisine dönüşüm", 5, total)

    add_metric_card(s5, 0.65, 1.45, 2.85, 1.65, "22.050 Hz", "Mono Ses", "Polifaz yeniden örnekleme")
    add_metric_card(s5, 3.7, 1.45, 2.85, 1.65, "498 × 64", "Log-Mel Matrisi", "1024 FFT · 441 Hop (20 ms)", highlight=True)
    add_metric_card(s5, 0.65, 3.3, 2.85, 1.65, "34× Hız", "Feature Cache", "Epoch: 500 sn → 14.7 sn")
    add_metric_card(s5, 3.7, 3.3, 2.85, 1.65, "Z-Score", "Standardization", "Mel bandı bazında ölçekleme", highlight=True)

    add_card(s5, 0.65, 5.15, 5.9, 1.8, bg=C_PURPLE_SOFT, border=C_BORDER_PURPLE, accent_left=True)
    add_bullets(
        s5, 1.0, 5.35, 5.35, 1.4,
        [
            "Ham Log-Mel değerleri [-100, +49] dB aralığında geniş bir dağılıma sahiptir.",
            "Eğitim kümesinden hesaplanan kanal bazlı standardizasyon, aktivasyon kapılarının doyuma ulaşmasını önler.",
        ],
        font_size=13.5,
        spacing=8,
    )

    add_card(s5, 6.8, 1.45, 5.85, 5.5, "Örnek Log-Mel Spectrogram (001383_134400 · Gitar)")
    img_path = ROOT / "docs/data/logMelExample.png"
    if img_path.exists():
        s5.shapes.add_picture(str(img_path), Inches(7.0), Inches(2.15), width=Inches(5.45))
    tb_cap = s5.shapes.add_textbox(Inches(7.0), Inches(5.75), Inches(5.45), Inches(0.95))
    tf_cap = tb_cap.text_frame; tf_cap.word_wrap = True
    p_cap = tf_cap.paragraphs[0]
    p_cap.text = "Yatay eksen 10 saniyelik zamanı (498 adım), dikey eksen 64 Mel frekans bandını, renk parlaklığı ise desibel (dB) enerjisini temsil eder."
    p_cap.font.name = FONT_BODY; p_cap.font.size = Pt(13); p_cap.font.color.rgb = C_MUTED

    # =========================================================================
    # SLIDE 6: 1. EĞİTİM (20 SINIF TEMEL DENEY) VE DARBOĞAZLAR
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    set_bg(s6)
    add_header(s6, "İlk Eğitim", "20 sınıflı temel modeller ve karşılaşılan darboğazlar", 6, total)

    add_card(s6, 0.65, 1.45, 12.0, 2.65, "1. Eğitim Performansı (12.006 Train · 2.906 Validation · 20 Sınıf)")
    add_table(
        s6, 0.85, 2.05, 11.6, 1.85,
        ["Model (1. Nesil)", "Ağırlık (Parametre)", "Best Epoch", "Validation Loss", "20 Sınıf Val F1", "20 Sınıf Test F1", "4 Odak Sınıf Val F1", "Kesit Başına Ort. Tahmin"],
        [
            ["RNN", "9.620", "14", "0.5170", "0.6078", "0.6735", "0.8691", "10.0 Enstrüman / Kesit"],
            ["LSTM", "34.580", "47", "0.5298", "0.6409", "0.6796", "0.8725", "8.48 Enstrüman / Kesit"],
            ["★ 2D CNN", "28.436", "9", "0.4708", "0.6822", "0.7060", "0.8981", "6.70 Enstrüman / Kesit"],
        ],
        col_widths=[1.8, 1.35, 1.05, 1.4, 1.4, 1.4, 1.5, 1.7],
        font_size=11,
    )

    add_card(s6, 0.65, 4.3, 12.0, 2.65, "İlk Eğitimde Tespit Edilen 3 Temel Sorun", bg=C_PURPLE_SOFT, border=C_BORDER_PURPLE, accent_left=True)
    add_bullets(
        s6, 1.0, 4.9, 11.4, 1.9,
        [
            "Normalizasyon eksikliği nedeniyle Validation Loss ~0.50 seviyesinde takıldı ve gradyan doyumu yaşandı.",
            "Veri setindeki pozitif etiket yanlılığı karar eşiklerini 0.14 – 0.21 seviyesine düşürerek yüksek False Positive üretti.",
            "10 saniyelik kesitin tamamında yalnızca basit zaman ortalaması (Mean Pooling) alınması kısa enstrüman girişlerini bastırdı.",
        ],
        font_size=14.5,
        spacing=10,
    )

    # =========================================================================
    # SLIDE 7: MİMARİ DEĞİŞİKLİK, OPTİMİZASYON VE HİPERPARAMETRELER
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    set_bg(s7)
    add_header(s7, "Mimari Optimizasyon", "İkinci eğitimde uygulanan mimari ve hiperparametre iyileştirmeleri", 7, total)

    add_card(s7, 0.65, 1.45, 5.85, 2.65, "1. Input Standardization & Normalization", accent_left=True)
    add_bullets(
        s7, 1.0, 2.1, 5.25, 1.85,
        [
            "64 Mel bandı eğitim kümesi istatistikleriyle standartlaştırıldı.",
            "RNN ve LSTM girişine LayerNorm, 2D CNN katmanlarına BatchNorm2d ve Dropout eklendi.",
        ],
        font_size=14,
        spacing=10,
    )

    add_card(s7, 6.8, 1.45, 5.85, 2.65, "2. Class-Weighted Loss & Regularization", accent_left=True)
    add_bullets(
        s7, 7.15, 2.1, 5.25, 1.85,
        [
            "Pozitif etiket yanlılığını dengelemek için BCE kaybında sınıf bazlı ağırlıklandırma kullanıldı.",
            "Ezberlemeyi (Overfitting) önlemek için spektrogram maskeleme ve kademeli öğrenme hızı düşürme uygulandı.",
        ],
        font_size=14,
        spacing=10,
    )

    add_card(s7, 0.65, 4.3, 5.85, 2.65, "3. Çift Yönlü Zaman Okuma & Attention Pooling", accent_left=True)
    add_bullets(
        s7, 1.0, 4.95, 5.25, 1.85,
        [
            "RNN ve LSTM modelleri 2 katmanlı çift yönlü yapıya yükseltildi.",
            "Kısa soloları kaçırmamak için Attention, Mean ve Max Pooling birleştirildi.",
        ],
        font_size=14,
        spacing=10,
    )

    add_card(s7, 6.8, 4.3, 5.85, 2.65, "4. Dengeli Karar Eşiği (Threshold) Seçimi", accent_left=True)
    add_bullets(
        s7, 7.15, 4.95, 5.25, 1.85,
        [
            "Karar eşikleri belirlenirken yalnızca F1 değil, yanlış alarm vermeme oranı da dengelendi.",
            "Piyano kesitlerindeki yanlış gitar alarmları yarı yarıya düşürüldü.",
        ],
        font_size=14,
        spacing=10,
    )

    # =========================================================================
    # SLIDE 8 (NEW): 4 ANA SINIFIN OLASILIK TEPKİ DAĞILIMI VE THRESHOLD GRAFİKLERİ
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    set_bg(s8)
    add_header(s8, "Olasılık Tepki Analizi", "4 odak sınıfın olasılık dağılımı ve karar eşiği (Threshold) tepkisi", 8, total)

    c_thresh = chart_threshold_response(metrics)
    add_card(s8, 0.65, 1.35, 12.0, 4.55, bg=C_BG)
    s8.shapes.add_picture(c_thresh, Inches(0.8), Inches(1.4), width=Inches(11.7))

    add_card(s8, 0.65, 6.0, 12.0, 1.1, bg=C_PURPLE_SOFT, border=C_BORDER_PURPLE, accent_left=True)
    add_bullets(
        s8, 1.0, 6.12, 11.4, 0.9,
        [
            "Mavi çubuklar enstrümanın gerçekte olmadığı (0), kırmızı çubuklar ise gerçekte var olduğu (1) test kesitlerinde modelin verdiği olasılıkları gösterir.",
            "Örneğin Gitar ve Piyano sınıflarında 0.40 altında pozitif tepki neredeyse hiç yokken, belirlenen mor Threshold çizgisinin (0.51 – 0.54) sağında yüksek doğrulukla gerçek varlık tespit edilmektedir.",
        ],
        font_size=12.5,
        spacing=4,
    )

    # =========================================================================
    # SLIDE 9: 4 EĞİTİM SÜRECİNİN KARŞILAŞTIRMASI VE MODEL SEÇİMİ
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    set_bg(s9)
    add_header(s9, "Deneysel Karşılaştırma ve Model Seçimi", "Dört farklı eğitim stratejisinin test kümesi sonuçları", 9, total)

    add_card(s9, 0.65, 1.45, 12.0, 3.25, "4 Odak Sınıf (Gitar, Piyano, Keman, Vokal) Üzerinde Tüm Eğitim Stratejileri")
    add_table(
        s9, 0.85, 2.05, 11.6, 2.45,
        ["Eğitim Stratejisi", "Train Kesiti", "Etiket Kuralı", "2D CNN F1", "LSTM F1", "RNN F1", "Temel Gözlem ve Sonuç"],
        [
            ["1. İlk Eğitim (20 Sınıf · old/)", "12.006", "Masked Loss", "0.8981 (Val)", "0.8725 (Val)", "0.8691 (Val)", "Normalizasyonsuz ham girdi; yüksek yanlış alarm"],
            ["★ 2. Eğitim (4 Sınıf · Seçilen)", "3.604", "Masked Loss", "0.9133", "0.8772", "0.8706", "Üç mimaride de en yüksek ve en dengeli başarı"],
            ["3. Yeni Mimari (20 Sınıf · try/)", "12.006", "Masked Loss", "0.9141", "0.8610", "0.8521", "20 sınıfta 0.7437 F1; ancak LSTM ve RNN düşüyor"],
            ["4. Etiketsiz = 0 Deneyi", "12.006", "Unlabeled = 0", "0.8548", "0.7151", "0.7918", "Gerçek gitarların %29'unu kaçırıyor (Düşük Recall)"],
        ],
        col_widths=[2.45, 1.1, 1.35, 1.2, 1.15, 1.15, 3.2],
        font_size=11.2,
    )

    add_card(s9, 0.65, 4.9, 12.0, 2.05, "Neden 4 Sınıflı Maskeli Model Ailesi Seçildi?", bg=C_PURPLE_SOFT, border=C_BORDER_PURPLE, accent_left=True)
    add_bullets(
        s9, 1.0, 5.45, 11.4, 1.4,
        [
            "Yeni mimariyle 20 sınıf eğitildiğinde (3. Strateji) 20 sınıf Test F1 skoru 0.7060'tan 0.7437'ye yükselmiş ve 2D CNN güçlü kalmıştır; ancak ağ kapasitesi 20 sınıfa bölündüğünde LSTM ve RNN başarısı ile keman eşik dengesi düşmektedir.",
            "Etiketsiz sınıfları sıfır kabul eden 4. Strateji ise modeli aşırı tutucu yaparak Recall değerini düşürmüştür. Bu nedenle en yüksek genel dengeyi sunan 2. Eğitim (4 Sınıf Maskeli) ana model olarak seçilmiştir.",
        ],
        font_size=13,
        spacing=8,
    )

    # =========================================================================
    # SLIDE 10: SEÇİLEN MODEL AİLESİNİN MİMARİSİ (KATMANLAR VE NÖRONLAR)
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    set_bg(s10)
    add_header(s10, "Seçilen Mimari", "2D CNN, LSTM ve RNN modellerinin katman, nöron ve ağırlık yapısı", 10, total)

    add_card(s10, 0.65, 1.45, 12.0, 3.25, "Model Mimarileri: Gizli Katmanlar, Tam Bağlı Nöron Sayıları ve Toplam Ağırlıklar")
    add_table(
        s10, 0.85, 2.05, 11.6, 2.45,
        ["Model", "Toplam Ağırlık", "Giriş Matrisi", "Gizli Evrişim / Zaman Katmanları", "Zaman Özeti (Pooling)", "Tam Bağlı Nöronlar (Çıkış)"],
        [
            ["RNN", "75.589", "498 × 64", "LayerNorm + 2 Katmanlı RNN (Her katmanda 64 gizli birim)", "Attention + Mean + Max", "384 → 64 → 4 Nöron"],
            ["LSTM", "200.005", "498 × 64", "LayerNorm + 2 Katmanlı LSTM (Her katmanda 64 hafıza hücresi)", "Attention + Mean + Max", "384 → 64 → 4 Nöron"],
            ["★ 2D CNN", "207.076", "1 × 498 × 64", "6 Evrişim Katmanı (32 → 64 → 64 Filtre, 3×3) + BatchNorm2d", "Mean + Max (8 Frekans Bandı)", "1024 → 64 → 4 Nöron"],
        ],
        col_widths=[1.35, 1.25, 1.25, 3.85, 2.0, 1.9],
        font_size=10.8,
    )

    add_card(s10, 0.65, 4.9, 12.0, 2.05, "Katman Yapısı ve Hazır Google VGGish Referansıyla Kıyaslama", bg=C_PURPLE_SOFT, border=C_BORDER_PURPLE, accent_left=True)
    add_bullets(
        s10, 1.0, 5.45, 11.4, 1.4,
        [
            "Son aşamadaki Tam Bağlı (Fully Connected) katman, klasik yapay sinir ağlarıyla birebir aynıdır: CNN'de 1024 özet nöronu önce 64 nöronluk gizli katmana (ReLU), oradan da 4 çıkış nöronuna (Gitar, Piyano, Keman, Vokal için Sigmoid) bağlanır.",
            "OpenMIC veri setinde referans olarak sunulan Google'ın milyonlarca YouTube sesiyle önceden eğittiği hazır VGGish modeli doğrulama kümesinde 0.9284 F1 alırken; hiçbir hazır ağırlık kullanmadan sıfırdan eğittiğimiz 2D CNN modelimiz 0.9301 F1 ile bu referansı geçmiştir.",
        ],
        font_size=12.8,
        spacing=8,
    )

    # =========================================================================
    # SLIDE 11: EĞİTİM EĞRİLERİ VE OVERFITTING ANALİZİ
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    set_bg(s11)
    add_header(s11, "Eğitim Dinamikleri", "Validation Loss ve Macro F1 gelişimi (Overfitting kontrolü)", 11, total)

    c1 = chart_learning_and_loss(histories)
    add_card(s11, 0.65, 1.4, 12.0, 4.25, bg=C_BG)
    s11.shapes.add_picture(c1, Inches(0.8), Inches(1.48), width=Inches(11.7))

    add_card(s11, 0.65, 5.8, 12.0, 1.25, bg=C_PURPLE_SOFT, border=C_BORDER_PURPLE, accent_left=True)
    add_bullets(
        s11, 1.0, 5.95, 11.4, 1.0,
        [
            "2D CNN (Kırmızı) Validation Loss değeri 0.3554'ten 0.2248'e kadar düzenli düşmüş ve Dropout + veri maskeleme sayesinde Overfitting görülmemiştir.",
            "LSTM (Yeşil) ve RNN (Mavi) modelleri ~0.31 Validation Loss seviyesinde dengelenmiş, en yüksek doğrulama F1 ağırlıkları (Best Checkpoint) seçilmiştir.",
        ],
        font_size=13,
        spacing=5,
    )

    # =========================================================================
    # SLIDE 12: RESMÎ TEST KÜMESİ SONUÇLARI (SADELEŞTİRİLMİŞ NET TABLO)
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    set_bg(s12)
    add_header(s12, "Resmî Test Sonuçları", "1.595 test kesiti üzerinde final sınıflandırma performansı", 12, total)

    add_card(s12, 0.65, 1.38, 12.0, 1.85, "Genel Model Karşılaştırması (Official Test Split)")
    add_table(
        s12, 0.85, 1.88, 11.6, 1.2,
        ["Model", "Best Epoch", "Macro F1 ↑", "ROC-AUC ↑", "Genel Accuracy ↑"],
        [
            ["RNN (openMicRnn4c)", "26", "0.8706", "0.8987", "%83.62"],
            ["LSTM (openMicLstm4c)", "27", "0.8772", "0.9004", "%84.27"],
            ["★ 2D CNN (openMicCnn4c)", "32", "0.9133", "0.9489", "%88.47"],
        ],
        col_widths=[3.2, 1.8, 2.2, 2.2, 2.2],
        font_size=12,
    )

    add_card(s12, 0.65, 3.38, 12.0, 3.68, "Sınıf Bazında Test Metrikleri (Threshold, Precision, Recall, F1 Score, ROC-AUC ve Accuracy)")
    rows_s12 = []
    for name in ("CNN", "LSTM", "RNN"):
        pc = metrics[name]["per_class"]
        for cls in TARGET_CLASSES:
            d = pc[cls]
            rows_s12.append([
                f"{'★ ' if name=='CNN' else ''}{name} · {LABELS_TR[cls]}",
                f"{d['threshold']:.2f}",
                f"{d['precision']:.4f}",
                f"{d['recall']:.4f}",
                f"{d['f1']:.4f}",
                f"{d['auc']:.4f}",
                f"%{d['accuracy']*100:.1f}",
            ])
    add_table(
        s12, 0.85, 3.88, 11.6, 3.05,
        ["Model · Sınıf", "Threshold", "Precision", "Recall", "F1 Score", "ROC-AUC", "Accuracy"],
        rows_s12,
        col_widths=[2.6, 1.3, 1.5, 1.5, 1.5, 1.6, 1.6],
        font_size=10.5,
    )

    # =========================================================================
    # SLIDE 13: ROC EĞRİLERİ VE KARIŞIKLIK MATRİSLERİ
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    set_bg(s13)
    add_header(s13, "Görsel Test Kanıtları", "Sınıf bazında ROC eğrileri ve 2D CNN Confusion Matrix sonuçları", 13, total)

    c2 = chart_roc_and_cm(metrics)
    add_card(s13, 0.65, 1.38, 12.0, 5.7, bg=C_BG)
    s13.shapes.add_picture(c2, Inches(0.75), Inches(1.45), width=Inches(11.8))

    # =========================================================================
    # SLIDE 14: HATA ANALİZİ (MSE, MAE, BCE)
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    set_bg(s14)
    add_header(s14, "Hata Analizi", "Test kümesinde MSE, MAE ve Piyano-Gitar ayrım testi", 14, total)

    c3 = chart_errors_mse_mae(metrics)
    add_card(s14, 0.65, 1.38, 12.0, 3.75, bg=C_BG)
    s14.shapes.add_picture(c3, Inches(0.8), Inches(1.45), width=Inches(11.7))

    add_card(s14, 0.65, 5.28, 12.0, 1.8, "Ortalama Hata Metrikleri ve Piyano-Gitar Çapraz Kontrolü")
    add_table(
        s14, 0.85, 5.78, 11.6, 1.15,
        ["Model", "Test MSE ↓", "Test MAE ↓", "Test BCE ↓", "Piyano Var / Gitar Yok (18 Kesit) Yanlış Alarm", "Gitar Var / Piyano Yok (24 Kesit) Yakalanan Gitar"],
        [
            ["RNN", f"{metrics['RNN']['macro_mse']:.4f}", f"{metrics['RNN']['macro_mae']:.4f}", f"{metrics['RNN']['macro_bce']:.4f}", "0 / 18 (%0 False Positive)", "21 / 24 (%87.5 Recall)"],
            ["LSTM", f"{metrics['LSTM']['macro_mse']:.4f}", f"{metrics['LSTM']['macro_mae']:.4f}", f"{metrics['LSTM']['macro_bce']:.4f}", "0 / 18 (%0 False Positive)", "21 / 24 (%87.5 Recall)"],
            ["★ 2D CNN", f"{metrics['CNN']['macro_mse']:.4f}", f"{metrics['CNN']['macro_mae']:.4f}", f"{metrics['CNN']['macro_bce']:.4f}", "0 / 18 (%0 False Positive)", "23 / 24 (%95.8 Recall)"],
        ],
        col_widths=[1.4, 1.4, 1.4, 1.4, 3.0, 3.0],
        font_size=10.5,
    )

    # =========================================================================
    # SLIDE 15: SONUÇ ODAKLI MİMARİ YORUM VE GELECEK ÇALIŞMALAR
    # =========================================================================
    s15 = prs.slides.add_slide(blank)
    set_bg(s15)
    add_header(s15, "Sonuç ve Mimari Değerlendirme", "Deneylerden elde edilen temel çıkarımlar ve gelecek çalışmalar", 15, total)

    add_card(s15, 0.65, 1.45, 5.85, 3.4, "LSTM vs. RNN: Fark Neden Sınırlı Kaldı?", accent_left=True)
    add_bullets(
        s15, 1.0, 2.1, 5.25, 2.6,
        [
            "Keman gibi yay çekişinin kesintisiz sürdüğü seslerde LSTM, sıralı hafızası sayesinde %95.4 Recall ve 0.8654 F1 ile RNN'in (0.8527 F1) önüne geçmiştir.",
            "Ancak her iki modele de eklenen Attention + Mean + Max Pooling katmanı, 10 saniyelik kesitteki en baskın anları doğrudan yakaladığı için RNN'in uzun dizi unutma dezavantajını büyük ölçüde telafi etmiş ve toplam fark 0.66 puan (0.8772 vs. 0.8706) ile sınırlı kalmıştır.",
        ],
        font_size=13.5,
        spacing=10,
    )

    add_card(s15, 6.8, 1.45, 5.85, 3.4, "Başlangıçta Planlanan 2D CNN Neden En Optimize Çıktı?", bg=C_PURPLE_SOFT, border=C_BORDER_PURPLE, accent_left=True)
    add_bullets(
        s15, 7.15, 2.1, 5.25, 2.6,
        [
            "Polifonik müzikte enstrüman kimliği uzun süreli zamansal sıradan çok, aynı andaki harmonik katların dikey diziliminde ve mızrap/çekiç vuruşu (transient) dokusunda gizlidir.",
            "RNN ve LSTM her zaman adımında 64 frekans bandını tek bir düz vektör olarak işlerken, 2D CNN 3×3 yerel filtreleriyle hem zaman hem frekans komşuluklarını birlikte tarayarak tüm sınıflarda en yüksek F1 (0.9133) ve Accuracy (%88.47) değerine ulaşmıştır.",
        ],
        font_size=13.5,
        spacing=10,
    )

    add_card(s15, 0.65, 5.05, 12.0, 1.95, "Canlı Web Uygulaması ve Gelecek Çalışmalar")
    add_bullets(
        s15, 1.0, 5.6, 11.4, 1.3,
        [
            "Geliştirilen web arayüzü (web/index.html) üzerinde MP3/WAV yükleme, zaman aralığı seçerek dinleme ve modelleri canlı kıyaslama sunulmaktadır.",
            "Gelecek çalışmalarda kaynak ayırma (Source Separation) ile enstrüman kanallarının ayrıştırılması ve otomatik nota/tablatür (Automatic Music Transcription) üretimi hedeflenmektedir.",
        ],
        font_size=13.5,
        spacing=8,
    )

    # =========================================================================
    # SLIDE 16: KAYNAKÇA
    # =========================================================================
    s16 = prs.slides.add_slide(blank)
    set_bg(s16)
    add_header(s16, "Kaynakça", "Veri setleri ve derin öğrenme mimarileri için literatür referansları", 16, total)

    add_card(s16, 0.65, 1.45, 12.0, 5.5, "Akademik Yayınlar ve Veri Kaynakları", accent_left=True)
    refs = [
        "Humphrey, E. J., Durand, S., & McFee, B. (2018). OpenMIC-2018: An Open Data-set for Multiple Instrument Recognition. ISMIR, 438–444. https://ismir2018.ismir.net/doc/pdfs/193_Paper.pdf  ·  DOI: https://doi.org/10.5281/zenodo.1432913",
        "Bosch, J. J. et al. (2012). A Comparison of Sound Segregation Techniques for Predominant Instrument Recognition in Musical Audio Signals (IRMAS). ISMIR. https://www.upf.edu/web/mtg/irmas",
        "Bittner, R. M. et al. (2014). MedleyDB: A Multitrack Dataset for Annotation-Intensive MIR Research. ISMIR. https://medleydb.weebly.com/",
        "Gemmeke, J. F. et al. (2017). Audio Set: An Ontology and Human-Labeled Dataset for Audio Events. IEEE ICASSP. https://research.google.com/audioset/",
        "Hershey, S. et al. (2017). CNN Architectures for Large-Scale Audio Classification (VGGish). IEEE ICASSP. https://arxiv.org/abs/1609.09430",
        "Kong, Q. et al. (2020). PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition. IEEE/ACM TASLP, 28, 2880–2894. https://arxiv.org/abs/1912.10211",
        "Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation, 9(8), 1735–1780.",
        "McFee, B., Salamon, J., & Bello, J. P. (2018). Adaptive Pooling Operators for Weakly Labeled Sound Event Detection. IEEE/ACM TASLP. https://arxiv.org/abs/1804.10070",
        "Park, D. S. et al. (2019). SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition. Interspeech. https://arxiv.org/abs/1904.08779",
    ]
    add_bullets(s16, 1.0, 2.1, 11.4, 4.65, refs, font_size=11.5, spacing=9)

    out_root = ROOT / "presentation3.pptx"
    prs.save(str(out_root))
    print(f"Saved presentation3.pptx to {out_root} ({out_root.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
