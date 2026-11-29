"""Generate a minimal, high-contrast, projector-friendly PowerPoint presentation in the project root (presentation.pptx)."""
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
from trainLstm import DATA, InstrumentCnn, InstrumentLstm, InstrumentRnn

# Projector-Friendly Minimalist Color Palette (Warm Cream / Pure White / Deep Navy / Charcoal)
C_BG = RGBColor(252, 251, 247)        # Soft warm cream background (#FCFBF7)
C_WHITE = RGBColor(255, 255, 255)     # Pure white cards
C_CREAM_CARD = RGBColor(245, 243, 236)# Subtle warm box fill
C_NAVY = RGBColor(15, 30, 54)         # Deep dark navy for headings & table headers (#0F1E36)
C_INK = RGBColor(24, 24, 27)          # Near-black charcoal for crisp body text (#18181B)
C_MUTED = RGBColor(82, 92, 108)       # High-contrast slate for subtitles (#525C6C)
C_BORDER = RGBColor(203, 210, 220)    # Crisp border line (#CBD2DC)
C_ACCENT = RGBColor(24, 78, 158)      # Classic academic dark blue (#184E9E)
C_SUCCESS = RGBColor(20, 110, 62)     # Deep readable forest green (#146E3E)

LABELS_TR = {
    "guitar": "Gitar",
    "piano": "Piyano",
    "violin": "Keman",
    "voice": "Vokal",
}


def compute_focus4_metrics():
    """Load the winning 4-class models, training history, and official test predictions."""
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
        f1s, aps, aucs, tnrs, mses, maes, bces = [], [], [], [], [], [], []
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
            tnr = tn / max(tn + fp, 1)

            mse = float(np.mean((pi - y_bin) ** 2))
            mae = float(np.mean(np.abs(pi - y_bin)))
            bce = float(-np.mean(y_bin * np.log(pi) + (1 - y_bin) * np.log(1 - pi)))

            _, hits, false_hits = rank_counts(tb, pi)
            ap = float(np.sum(np.diff(np.r_[0, hits]) * hits / (hits + false_hits)) / max(tb.sum(), 1))
            tpr = np.r_[0, hits / tb.sum()]
            fpr = np.r_[0, false_hits / (~tb).sum()]
            auc = float(np.trapezoid(tpr, fpr))

            per_class[cls] = dict(
                threshold=float(th[i]),
                known=int(m.sum()),
                tp=tp, fp=fp, fn=fn, tn=tn,
                precision=prec, recall=rec, f1=f1, tnr=tnr,
                mse=mse, mae=mae, bce=bce,
                ap=ap, auc=auc,
                fpr=fpr, tpr=tpr,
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
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def chart_learning_and_loss(histories):
    """Clean, high-contrast learning curves for projector display."""
    plt.rcParams["font.sans-serif"] = "Segoe UI"
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), facecolor="white")
    styles = {
        "CNN": ("#0f1e36", "-", 2.5, "2D CNN (En İyi: Ep.32 · F1 0.928)"),
        "LSTM": ("#184e9e", "--", 2.0, "BiLSTM (En İyi: Ep.27 · F1 0.880)"),
        "RNN": ("#64748b", ":", 2.0, "BiRNN (En İyi: Ep.26 · F1 0.875)"),
    }
    ax1, ax2 = axes
    for name in ("CNN", "LSTM", "RNN"):
        color, ls, lw, lbl = styles[name]
        h = histories[name]
        eps = [r["epoch"] for r in h]
        va_l = [r["validationLoss"] for r in h]
        va_f1 = [r["macroF1"] for r in h]
        ax1.plot(eps, va_l, color=color, linestyle=ls, linewidth=lw, label=lbl.split(" (")[0] + " Doğrulama Kaybı")
        ax2.plot(eps, va_f1, color=color, linestyle=ls, linewidth=lw, label=lbl)

    # Also plot CNN train loss thinly to show no overfitting
    cnn_h = histories["CNN"]
    ax1.plot([r["epoch"] for r in cnn_h], [r["trainLoss"] for r in cnn_h], color="#0f1e36", alpha=0.4, lw=1.4, label="2D CNN Eğitim Kaybı")

    ax1.set_title("Doğrulama Kaybı (BCE Loss ↓ Düşük İyi)", fontsize=12, fontweight="bold", color="#0f1e36", pad=10)
    ax1.set_xlabel("Epoch", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Ağırlıklı BCE Kaybı", fontsize=10.5, fontweight="bold")
    ax1.grid(True, linestyle=":", color="#cbd5e1")
    ax1.legend(fontsize=9.2, frameon=True, facecolor="white", edgecolor="#cbd5e1")

    ax2.set_title("Doğrulama Macro F1 Gelişimi (↑ Yüksek İyi)", fontsize=12, fontweight="bold", color="#0f1e36", pad=10)
    ax2.set_xlabel("Epoch", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Macro F1 (@0.5 Eşiği)", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0.76, 0.95)
    ax2.grid(True, linestyle=":", color="#cbd5e1")
    ax2.legend(fontsize=9.2, loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig_to_stream(fig)


def chart_roc_and_cm(metrics):
    """High-contrast 4-class ROC curves and 2D CNN 2x2 Confusion Matrices."""
    fig, axes = plt.subplots(2, 4, figsize=(12.4, 5.4), facecolor="white")
    classes = list(TARGET_CLASSES)
    styles = {
        "CNN": ("#0f1e36", "-", 2.3),
        "LSTM": ("#184e9e", "--", 1.7),
        "RNN": ("#64748b", ":", 1.7),
    }

    for i, cls in enumerate(classes):
        ax_roc = axes[0, i]
        for name in ("CNN", "LSTM", "RNN"):
            d = metrics[name]["per_class"][cls]
            c, ls, lw = styles[name]
            ax_roc.plot(d["fpr"], d["tpr"], color=c, linestyle=ls, lw=lw, label=f"{name} ({d['auc']:.3f})")
        ax_roc.plot([0, 1], [0, 1], "k:", lw=0.8, alpha=0.5)
        ax_roc.set_title(f"{LABELS_TR[cls]} · ROC (AUC)", fontsize=11, fontweight="bold", color="#0f1e36")
        ax_roc.set_xlabel("Yanlış Pozitif (FPR)", fontsize=8.8)
        ax_roc.set_ylabel("Doğru Pozitif (TPR)", fontsize=8.8)
        ax_roc.grid(True, linestyle=":", color="#cbd5e1")
        ax_roc.legend(fontsize=8, loc="lower right", frameon=True, facecolor="white")
        ax_roc.spines["top"].set_visible(False)
        ax_roc.spines["right"].set_visible(False)

        # Bottom row: 2D CNN Confusion Matrix with crisp borders
        ax_cm = axes[1, i]
        d_cnn = metrics["CNN"]["per_class"][cls]
        mat = np.array([[d_cnn["tn"], d_cnn["fp"]], [d_cnn["fn"], d_cnn["tp"]]])
        pct = mat / mat.sum(axis=1, keepdims=True) * 100
        ax_cm.imshow(mat, cmap="Greys", vmin=0, vmax=mat.max() * 1.25)
        for (r, c_idx), val in np.ndenumerate(mat):
            txt_c = "white" if val > mat.max() * 0.6 else "#0f1e36"
            ax_cm.text(c_idx, r, f"{val}\n(%{pct[r, c_idx]:.1f})", ha="center", va="center",
                       color=txt_c, fontsize=9.8, fontweight="bold")
        ax_cm.set_xticks([0, 1], ["Tahmin: Yok", "Tahmin: Var"], fontsize=8.8, fontweight="bold")
        ax_cm.set_yticks([0, 1], ["Gerçek: Yok", "Gerçek: Var"], fontsize=8.8, fontweight="bold")
        ax_cm.set_title(f"2D CNN · {LABELS_TR[cls]} (F1: {d_cnn['f1']:.3f})", fontsize=10.8, fontweight="bold", color="#0f1e36")

    fig.tight_layout()
    return fig_to_stream(fig)


def chart_errors_mse_mae(metrics):
    """Clean bar chart of MSE (Brier Score) and MAE per instrument for CNN, LSTM, RNN."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.8), facecolor="white")
    classes = list(TARGET_CLASSES)
    cls_labels = [LABELS_TR[c] for c in classes]
    x = np.arange(len(classes))
    w = 0.25
    colors = {"CNN": "#0f1e36", "LSTM": "#2563eb", "RNN": "#94a3b8"}

    for ax, (m_key, title, ymax) in zip(
        axes,
        [
            ("mse", "Test MSE / Brier Skoru (↓ Düşük Daha İyi)", 0.19),
            ("mae", "Test MAE / Mutlak Olasılık Hatası (↓ Düşük Daha İyi)", 0.33),
        ],
    ):
        for idx, name in enumerate(("CNN", "LSTM", "RNN")):
            vals = [metrics[name]["per_class"][c][m_key] for c in classes]
            bars = ax.bar(x + (idx - 1) * w, vals, w, label=name, color=colors[name], edgecolor="#0f1e36", linewidth=0.6)
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width()/2, h + ymax * 0.02, f"{h:.3f}",
                        ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0f1e36")
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#0f1e36", pad=10)
        ax.set_xticks(x, cls_labels, fontsize=10.5, fontweight="bold")
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", linestyle=":", color="#cbd5e1")
        ax.legend(fontsize=9.2, frameon=True, facecolor="white", edgecolor="#cbd5e1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig_to_stream(fig)


# --- Minimalist Slide Builders ---
def set_bg(slide, color=C_BG):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title_text, subtitle_text, page_no, total_pages=14):
    # Minimal top navy accent rule
    top_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    top_bar.fill.solid(); top_bar.fill.fore_color.rgb = C_NAVY; top_bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.25), Inches(11.0), Inches(0.85))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title_text
    p.font.name = "Segoe UI"
    p.font.size = Pt(23)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    p2 = tf.add_paragraph()
    p2.text = subtitle_text
    p2.font.name = "Segoe UI"
    p2.font.size = Pt(12)
    p2.font.color.rgb = C_MUTED

    # Page number
    nb = slide.shapes.add_textbox(Inches(11.7), Inches(0.32), Inches(1.05), Inches(0.4))
    np_p = nb.text_frame.paragraphs[0]
    np_p.alignment = PP_ALIGN.RIGHT
    np_p.text = f"{page_no} / {total_pages}"
    np_p.font.name = "Segoe UI"
    np_p.font.size = Pt(12)
    np_p.font.bold = True
    np_p.font.color.rgb = C_MUTED

    # Subtle divider line
    div = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.12), Inches(12.133), Inches(0.02))
    div.fill.solid(); div.fill.fore_color.rgb = C_BORDER; div.line.fill.background()


def add_box(slide, left, top, width, height, title=None, bg=C_WHITE, border=C_BORDER):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.015
    box.fill.solid(); box.fill.fore_color.rgb = bg
    box.line.color.rgb = border
    box.line.width = Pt(1.2)

    if title:
        tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.16), Inches(width - 0.44), Inches(0.42))
        tf = tb.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.font.name = "Segoe UI"
        p.font.size = Pt(14.5)
        p.font.bold = True
        p.font.color.rgb = C_NAVY
    return box


def add_list(slide, left, top, width, height, items, font_size=12.5, spacing=8):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame; tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(spacing)
        p.font.name = "Segoe UI"
        p.font.size = Pt(font_size)
        if isinstance(item, tuple):
            lead, text = item
            r1 = p.add_run()
            r1.text = f"• {lead}: "
            r1.font.bold = True
            r1.font.color.rgb = C_NAVY
            r2 = p.add_run()
            r2.text = text
            r2.font.color.rgb = C_INK
        else:
            p.text = f"• {item}"
            p.font.color.rgb = C_INK


def add_table(slide, left, top, width, height, headers, rows, col_widths=None, font_size=10.5):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table
    if col_widths:
        for i, w in enumerate(col_widths):
            table.columns[i].width = Inches(w)

    for c_idx, h in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid(); cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.name = "Segoe UI"
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = C_WHITE
        p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER

    for r_idx, row in enumerate(rows):
        hi = str(row[0]).startswith("★") or "Seçilen" in str(row[0])
        bg = C_CREAM_CARD if hi else (C_WHITE if r_idx % 2 == 0 else RGBColor(248, 249, 251))
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx + 1, c_idx)
            cell.fill.solid(); cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.name = "Segoe UI"
            p.font.size = Pt(font_size)
            p.font.bold = hi or c_idx == 0
            p.font.color.rgb = C_ACCENT if hi else C_INK
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
    return table


def main():
    print("Computing metrics and generating clean, projector-friendly charts...")
    histories, metrics = compute_focus4_metrics()

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    total = 14

    # =========================================================================
    # SLIDE 1: KAPAK (Minimalist Light/Cream Projector-Friendly Cover)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, C_BG)

    left_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    left_bar.fill.solid(); left_bar.fill.fore_color.rgb = C_NAVY; left_bar.line.fill.background()

    add_box(s1, 9.8, 0.55, 2.9, 1.25, bg=C_WHITE, border=C_BORDER)
    tb_l = s1.shapes.add_textbox(Inches(9.9), Inches(0.95), Inches(2.7), Inches(0.6))
    p_l = tb_l.text_frame.paragraphs[0]; p_l.alignment = PP_ALIGN.CENTER
    p_l.text = "[Üniversite Logosu]"; p_l.font.size = Pt(11); p_l.font.color.rgb = C_MUTED

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.45), Inches(11.3), Inches(2.8))
    tf = tb.text_frame; tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = "DERİN ÖĞRENMEYE GİRİŞ DERS PROJESİ"
    p0.font.name = "Segoe UI"; p0.font.size = Pt(13.5); p0.font.bold = True; p0.font.color.rgb = C_ACCENT

    p1 = tf.add_paragraph()
    p1.text = "Derin Öğrenme Tabanlı Çoklu Müzik Enstrümanı\nve Vokal Tespiti"
    p1.font.name = "Segoe UI"; p1.font.size = Pt(34); p1.font.bold = True; p1.font.color.rgb = C_NAVY
    p1.space_before = Pt(10); p1.space_after = Pt(14)

    p2 = tf.add_paragraph()
    p2.text = "OpenMIC-2018 Üzerinde 2D CNN, BiLSTM ve BiRNN Mimarilerinin Karşılaştırılması ve Model Seçimi"
    p2.font.name = "Segoe UI"; p2.font.size = Pt(16.5); p2.font.color.rgb = C_MUTED

    add_box(s1, 0.9, 4.75, 11.5, 2.0, bg=C_WHITE, border=C_BORDER)
    add_list(
        s1, 1.15, 4.95, 11.0, 1.65,
        [
            ("Öğrenci", "[Ad Soyad]  ·  [Öğrenci Numarası]"),
            ("Öğretim Elemanı", "[Yeşim Hoca Tam Adı / Unvanı]"),
            ("Veri Seti & Hedef Sınıflar", "OpenMIC-2018 (20.000 Kesit)  ·  Gitar, Piyano, Keman, Vokal"),
        ],
        font_size=13.5,
        spacing=10,
    )

    # =========================================================================
    # SLIDE 2: PROJENİN AMACI VE KAPSAMI
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    set_bg(s2)
    add_header(s2, "1. Projenin Amacı ve Problem Tanımı", "Polifonik ses kayıtlarında çok etiketli (multi-label) enstrüman ve vokal varlığı tahmini", 2, total)

    add_box(s2, 0.6, 1.4, 5.9, 5.5, "Problem ve Hedef")
    add_list(
        s2, 0.85, 2.0, 5.4, 4.6,
        [
            ("Çok Etiketli Sınıflandırma", "Gerçek müzik kayıtlarında birden fazla enstrüman ve vokal aynı anda duyulur. Sınıflar birbirini dışlamadığı için Softmax yerine her sınıf için bağımsız Sigmoid çıkışı üretilir."),
            ("Odak Ses Kaynakları", "Farklı ses üretim mekanizmalarını temsil eden 4 ana kaynak hedeflenmiştir: Gitar (mızraplı tel), Piyano (çekiç vuruşlu tel), Keman (yaylı tel) ve Vokal (insan sesi formantları)."),
            ("Mimari Karşılaştırma", "Aynı zaman-frekans temsili üzerinde 2D CNN, LSTM ve Standart RNN modelleri sıfırdan eğitilerek eşit koşullarda kıyaslanmıştır."),
        ],
        font_size=13,
        spacing=12,
    )

    add_box(s2, 6.8, 1.4, 5.9, 5.5, "Genel İşlem Hattı", bg=C_CREAM_CARD)
    add_list(
        s2, 7.05, 2.0, 5.4, 4.6,
        [
            ("1. Ses Okuma ve Pencereleme", "MP3 / WAV / OGG kayıtları mono kanala ve 22.050 Hz örnekleme hızına dönüştürülür, 10 saniyelik pencerelere ayrılır."),
            ("2. Ortak Log-Mel Dönüşümü", "Her 10 saniyelik kesitten 498 zaman adımı × 64 Mel frekans bandı boyutunda desibel spektrogramı çıkarılır."),
            ("3. Kanal Bazlı Standardizasyon", "Eğitim kümesinden öğrenilen (μ, σ) ile her Mel bandı sıfır ortalama ve birim varyansa ölçeklenir."),
            ("4. Sınıflandırma ve Kalibrasyon", "Doğrulama kümesinde seçilen sabit sınıf eşikleriyle kesit ve şarkı düzeyinde karar üretilir."),
        ],
        font_size=13,
        spacing=12,
    )

    # =========================================================================
    # SLIDE 3: VERİ SETİ (OPENMIC-2018) VE ETİKET YAPISI
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    set_bg(s3)
    add_header(s3, "2. Veri Seti: OpenMIC-2018 ve Kısmi Etiket Yapısı", "20.000 gerçek müzik kesiti, sanatçı ayrık bölümleme ve pozitif seçim yanlılığı", 3, total)

    add_box(s3, 0.6, 1.4, 6.0, 3.2, "Sanatçı Ayrık Veri Bölümü (prepareSplits.py)")
    add_table(
        s3, 0.8, 2.0, 5.6, 2.3,
        ["Bölüm", "Toplam Kesit", "Sanatçı", "4 Odak Sınıfı Bilinen Kesit"],
        [
            ["Eğitim (Train)", "12.006 (%60.0)", "4.094", "3.604 (4.116 Etiket)"],
            ["Doğrulama (Val)", "2.906 (%14.5)", "1.024", "863 (994 Etiket)"],
            ["Resmî Test", "5.085 (%25.4)", "1.709", "1.595 (1.856 Etiket)"],
            ["Deney Dışı", "3 (%0.01)", "1", "Ayrıldı (Sanatçı sızıntısı önlendi)"],
            ["★ Toplam", "20.000", "6.828", "6.062 (6.966 Etiket)"],
        ],
        col_widths=[1.4, 1.3, 1.0, 1.9],
        font_size=10,
    )

    add_box(s3, 6.8, 1.4, 5.9, 3.2, "4 Odak Sınıfın Bilinen Etiket Dağılımı")
    add_table(
        s3, 7.0, 2.0, 5.5, 2.3,
        ["Sınıf", "Eğitim (Var / Yok)", "Doğrulama (Var / Yok)", "Test (Var / Yok)", "Eğitim Pozitif Oranı"],
        [
            ["Gitar (guitar)", "647 / 293", "205 / 69", "286 / 150", "%68.8 Pozitif"],
            ["Piyano (piano)", "750 / 337", "135 / 83", "285 / 130", "%69.0 Pozitif"],
            ["Keman (violin)", "634 / 498", "145 / 124", "394 / 237", "%56.0 Pozitif"],
            ["Vokal (voice)", "611 / 346", "153 / 80", "224 / 150", "%63.8 Pozitif"],
            ["★ Toplam", "2.642 / 1.474", "638 / 356", "1.189 / 667", "%64.2 Pozitif"],
        ],
        col_widths=[1.25, 1.1, 1.15, 1.0, 1.0],
        font_size=9.8,
    )

    add_box(s3, 0.6, 4.8, 12.1, 2.1, "Veri Setinin İki Kritik Özelliği", bg=C_CREAM_CARD)
    add_list(
        s3, 0.85, 5.35, 11.6, 1.4,
        [
            ("1. Kısmi Etiketleme (%89.7 Bilinmeyen)", "Her kesitte 20 enstrümanın yalnızca ortalama 2 tanesi insan dinleyicilere sorulmuştur. Bilinmeyen hücreler Y_mask ile işaretlenir."),
            ("2. Pozitif Seçim Yanlılığı (%64+ Pozitif)", "Aday kesitler bir ön-modelle seçildiği için bilinen etiketlerin çoğunluğu pozitiftir. Ağırlıksız eğitim yapıldığında modeller sürekli pozitif tahmin üretmeye eğilimlidir."),
        ],
        font_size=12,
        spacing=8,
    )

    # =========================================================================
    # SLIDE 4: SES ÖN İŞLEME VE NORMALİZASYON
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    set_bg(s4)
    add_header(s4, "3. Ses Ön İşleme, Log-Mel Spektrogramı ve Normalizasyon", "Ham ses dalgasından 498 × 64 zaman-frekans matrisine dönüşüm ve önbellekleme", 4, total)

    add_box(s4, 0.6, 1.4, 5.6, 5.5, "Sinyal İşleme ve Normalizasyon Adımları")
    add_list(
        s4, 0.85, 2.0, 5.1, 4.7,
        [
            ("STFT Parametreleri", "22.050 Hz mono sinyal, 1024 örnek (~46.4 ms) periyodik Hann penceresi ve 441 örnek (20 ms) kaydırma adımı ile 498 zaman karesine bölünür."),
            ("64 HTK Mel Bandı", "0 – 11.025 Hz frekans aralığı 64 üçgen Mel filtresinde toplanır ve 10·log10(max(P, 1e-10)) ile desibel (dB) ölçeğine çevrilir."),
            ("Önbellek Hızlanması (34 Kat)", "14.912 eğitim/doğrulama kesiti 1.90 GB NumPy önbelleğine yazılmış, epoch süresi 500.4 saniyeden 14.7 saniyeye indirilmiştir."),
            ("Kanal Bazlı Standardizasyon", "Ham log-Mel değerleri [-100, +49] dB (σ ≈ 16.8) aralığındadır. Eğitim kümesi üzerinden hesaplanan 64 bantlık (μ, σ) model içine gömülerek (x − μ) / σ uygulanmıştır."),
        ],
        font_size=12,
        spacing=10,
    )

    add_box(s4, 6.45, 1.4, 6.25, 5.5, "Örnek Eğitim Kesiti: 001383_134400 (Gitar Pozitif)")
    img_path = ROOT / "docs/data/logMelExample.png"
    if img_path.exists():
        s4.shapes.add_picture(str(img_path), Inches(6.65), Inches(2.05), width=Inches(5.85))
    add_list(
        s4, 6.65, 5.3, 5.85, 1.4,
        [
            ("Görsel Yorum", "Yatay eksen 10 saniyelik zamanı (498 adım), dikey eksen 64 Mel frekans bandını gösterir. Normalizasyon olmadan ağa verilen yüksek genlikli dB değerleri RNN/LSTM kapılarını doyuma uğratmaktadır."),
        ],
        font_size=11.5,
    )

    # =========================================================================
    # SLIDE 5: 1. EĞİTİM (20 SINIF TEMEL DENEY) VE DARBOĞAZLAR
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    set_bg(s5)
    add_header(s5, "4. İlk Eğitim: 20 Sınıflı Temel Modeller ve Saptanan Sorunlar", "12.006 eğitim ve 2.906 doğrulama kesitinde ham mimarilerle yapılan ilk deney (old/)", 5, total)

    add_box(s5, 0.6, 1.4, 12.1, 2.6, "1. Eğitim Sonuçları (20 Sınıf · Normalizasyonsuz Temel Modeller)")
    add_table(
        s5, 0.8, 2.0, 11.7, 1.8,
        ["Model (1. Nesil)", "Parametre", "En İyi Epoch", "Doğrulama Kaybı", "20 Sınıf Val F1", "20 Sınıf Test F1", "4 Odak Sınıf Val F1", "Kesit Başına Ort. Tahmin"],
        [
            ["Standart RNN (1 Katman)", "9.620", "14", "0.5170", "0.6078", "0.6735", "0.8691", "10.0 Enstrüman / Kesit"],
            ["LSTM (1 Katman)", "34.580", "47", "0.5298", "0.6409", "0.6796", "0.8725", "8.48 Enstrüman / Kesit"],
            ["2D CNN (3 Katman)", "28.436", "9", "0.4708", "0.6822", "0.7060", "0.8981", "6.70 Enstrüman / Kesit"],
        ],
        col_widths=[2.1, 1.1, 1.1, 1.4, 1.4, 1.4, 1.5, 1.7],
        font_size=10.2,
    )

    add_box(s5, 0.6, 4.2, 12.1, 2.7, "İlk Eğitimde Neden Yüksek Kayıp (~0.50) ve Yanlış Alarmlar Oluştu?", bg=C_CREAM_CARD)
    add_list(
        s5, 0.85, 4.75, 11.6, 2.0,
        [
            ("1. Giriş Ölçekleme Eksikliği", "Ham [-100, +49] dB değerleri BatchNorm veya LayerNorm olmadan ağa verildiği için doğrulama kaybı sabit öncül tahmin kaybının (0.6295) yalnızca ~0.10 altına inebildi."),
            ("2. Pozitif Yanlılık ve Eşik Çökmesi", "Ağırlıksız kayıp ve saf F1 eşik seçimi karar eşiklerini 0.14 – 0.21 seviyesine düşürdü; piyano kesitlerinin %55.6'sında yanlış gitar tahmini üretildi."),
            ("3. Basit Zaman Ortalaması (mean(dim=1))", "10 saniyenin tamamının düz ortalamasını almak, kısa süreli enstrüman girişlerini arka plan enerjisinde eritti."),
        ],
        font_size=12,
        spacing=9,
    )

    # =========================================================================
    # SLIDE 6: MİMARİ DEĞİŞİKLİK, OPTİMİZASYON VE HİPERPARAMETRELER
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    set_bg(s6)
    add_header(s6, "5. Mimari İyileştirmeler ve Hiperparametre Optimizasyonu", "İlk eğitimdeki darboğazları aşmak için uygulanan 4 temel teknik değişiklik", 6, total)

    add_box(s6, 0.6, 1.4, 5.9, 2.6, "1. Gömülü Standardizasyon & BatchNorm / LayerNorm")
    add_list(
        s6, 0.85, 1.95, 5.4, 1.9,
        [
            ("Otomatik Ölçekleme", "Eğitim kümesi (μ, σ) değerleri model ağırlıklarına gömüldü."),
            ("Katman Normalizasyonu", "RNN/LSTM girişine LayerNorm, 2D CNN katmanlarına BatchNorm2d ve Dropout2d (0.10–0.25) eklendi."),
        ],
        font_size=11.8,
    )

    add_box(s6, 6.8, 1.4, 5.9, 2.6, "2. Sınıf Dengeli Kayıp (pos_weight) & SpecAugment")
    add_list(
        s6, 7.05, 1.95, 5.4, 1.9,
        [
            ("Pozitif Yanlılık Düzeltmesi", "Her sınıf için bilinen N_neg / N_pos oranıyla pos_weight [G:0.45, P:0.45, K:0.79, V:0.57] uygulandı."),
            ("SpecAugment & AdamW", "Eğitimde rastgele zaman (48 kare) ve frekans (8 bant) maskeleme ile CosineAnnealingLR kullanıldı."),
        ],
        font_size=11.8,
    )

    add_box(s6, 0.6, 4.2, 5.9, 2.7, "3. Çoklu Zaman Havuzlaması (Attention + Mean + Max)")
    add_list(
        s6, 0.85, 4.75, 5.4, 2.0,
        [
            ("BiRNN & BiLSTM", "Tek yönlü 1 katman yerine 2 katmanlı Çift Yönlü (Bidirectional) yapı ve Temporal Attention + Mean + Max birleşik havuzlaması kuruldu."),
            ("2D CNN", "6 evrişim katmanı sonunda zaman ekseninde Mean + Max havuzlama birleştirilerek kısa sololar korundu."),
        ],
        font_size=11.8,
    )

    add_box(s6, 6.8, 4.2, 5.9, 2.7, "4. Özgüllük (Specificity) Dengeli Eşik Seçimi")
    add_list(
        s6, 7.05, 4.75, 5.4, 2.0,
        [
            ("Eşik Çökmesini Önleme", "Doğrulama kümesinde saf F1 yerine [0.35, 0.75] aralığında 0.65 × F1 + 0.35 × Dengeli Doğruluk (TPR + TNR)/2 maksimize edildi."),
            ("Sonuç", "Yanlış pozitif alarmlar %50'den fazla azaltıldı."),
        ],
        font_size=11.8,
    )

    # =========================================================================
    # SLIDE 7: 4 EĞİTİM SÜRECİNİN KARŞILAŞTIRMASI VE MODEL SEÇİMİ
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    set_bg(s7)
    add_header(s7, "6. Dört Eğitim Sürecinin Karşılaştırılması ve Model Seçimi", "Etiket kuralı (Maskeli vs. Bilinmeyen=0) ve sınıf kapsamına (20 vs. 4 sınıf) göre tüm deneyler", 7, total)

    add_box(s7, 0.6, 1.4, 12.1, 3.3, "4Odak Sınıf (Gitar, Piyano, Keman, Vokal) Üzerinde Tüm Eğitim Süreçlerinin Kıyaslaması")
    add_table(
        s7, 0.8, 1.95, 11.7, 2.55,
        ["Eğitim Süreci / Kategori", "Eğitim Kesiti", "Etiket Kuralı", "CNN Test F1", "LSTM Test F1", "RNN Test F1", "CNN Test mAP", "CNN Özgüllük", "Temel Gözlem"],
        [
            ["1. İlk Eğitim (20 Sınıf · old/)", "12.006", "Maskeli (Y_mask)", "0.8981 (Val)", "0.8725 (Val)", "0.8691 (Val)", "0.9301", "%80.9", "Ham dB; yüksek yanlış pozitif"],
            ["★ 2. Eğitim (4 Sınıf · Seçilen)", "3.604", "Maskeli (Y_mask)", "0.9133", "0.8772", "0.8706", "0.9671", "%83.7", "En yüksek ve en dengeli başarı"],
            ["3. Yeni Mimari 20 Sınıf (try/)", "12.006", "Maskeli (Y_mask)", "0.9141", "0.8610", "0.8521", "0.9644", "%82.0", "20c F1: 0.7437; LSTM/RNN düşüyor"],
            ["4. Bilinmeyen = Yok (0) Deneyi", "12.006", "Etiketsiz = 0", "0.8548", "0.7151", "0.7918", "0.9644", "%93.0", "Gitarların %29'unu kaçırıyor (FN)"],
        ],
        col_widths=[2.3, 0.95, 1.3, 1.05, 1.05, 1.05, 1.0, 1.0, 2.0],
        font_size=9.5,
    )

    add_box(s7, 0.6, 4.9, 12.1, 2.05, "Neden '2. Eğitim (Maskeli 4 Odak Sınıf)' En Optimize Model Olarak Seçildi?", bg=C_CREAM_CARD)
    add_list(
        s7, 0.85, 5.4, 11.6, 1.45,
        [
            ("1. Bilinmeyen=0 Varsayımının Sakıncası", "OpenMIC'te etiketsiz sınıflara 'Yok (0)' denildiğinde gerçek gitarlı kesitlere yanlış negatif ceza verilmekte, gitar duyarlılığı (Recall) %93.4'ten %71.3'e düşmektedir."),
            ("2. 20 Sınıf (try/) vs. 4 Odak Sınıf (models/)", "Yeni mimariyle 20 sınıf eğitildiğinde 20 sınıf Test F1 skoru 0.7060'tan 0.7437'ye çıkmıştır. Ancak ağ kapasitesi 20 sınıfa bölündüğünde LSTM (0.8610) ve RNN (0.8521) modelleri ile keman eşik kalibrasyonu 4 sınıflı odak modele göre geride kalmaktadır. Bu nedenle 4 sınıflı maskeli model ana sistem olarak seçilmiştir."),
        ],
        font_size=11.3,
        spacing=7,
    )

    # =========================================================================
    # SLIDE 8: SEÇİLEN MODEL AİLESİNİN MİMARİ DETAYLARI
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    set_bg(s8)
    add_header(s8, "7. Seçilen 4 Sınıflı Model Ailesinin Mimari Yapısı", "Aynı 498 × 64 normalize log-Mel girdisini işleyen BiRNN, BiLSTM ve 2D CNN modelleri", 8, total)

    add_box(s8, 0.6, 1.4, 12.1, 3.0, "Üç Mimarinin Katman ve Parametre Karşılaştırması (src/trainLstm.py)")
    add_table(
        s8, 0.8, 2.0, 11.7, 2.2,
        ["Model", "Parametre", "Giriş Katmanı", "Özellik Çıkarıcı Gövde", "Havuzlama (Pooling)", "Sınıflandırıcı Başlık"],
        [
            ["BiRNN (openMicRnn4c)", "75.589", "(x − μ)/σ + LayerNorm(64)", "2 Katman Çift Yönlü tanh RNN (hidden=64, dropout=0.2)", "Attention + Mean + Max (384-d)", "LayerNorm → Linear(384, 64) → Linear(64, 4)"],
            ["BiLSTM (openMicLstm4c)", "200.005", "(x − μ)/σ + LayerNorm(64)", "2 Katman Çift Yönlü LSTM (hidden=64, dropout=0.2)", "Attention + Mean + Max (384-d)", "LayerNorm → Linear(384, 64) → Linear(64, 4)"],
            ["★ 2D CNN (openMicCnn4c)", "207.076", "(x − μ)/σ · (1 × 498 × 64)", "3 Blok [2× Conv2d(3×3) + BatchNorm2d + ReLU + MaxPool2d]", "Zaman Mean+Max × 8 Bant (1024-d)", "LayerNorm → Linear(1024, 64) → Linear(64, 4)"],
        ],
        col_widths=[1.8, 1.0, 1.7, 3.0, 2.1, 2.1],
        font_size=9.5,
    )

    add_box(s8, 0.6, 4.6, 12.1, 2.3, "Ortak Eğitim Hiperparametreleri ve Ses Temsili (VGGish) Doğrulaması", bg=C_CREAM_CARD)
    add_list(
        s8, 0.85, 5.15, 11.6, 1.6,
        [
            ("Eğitim Ayarları", "3.604 eğitim ve 863 doğrulama kesiti · Batch boyutu: 32 · Optimizer: AdamW (lr = 0.001, weight_decay = 0.01) · CosineAnnealingLR · 35 Epoch · Gradyan kırpma: 2.0."),
            ("Önceden Eğitilmiş VGGish ile Kıyaslama", "Doğrulama kümesinde ham log-Mel doğrusal özeti 0.8479 Macro F1, Google AudioSet üzerinde önceden eğitilmiş VGGish özeti 0.9284 Macro F1 alırken; sıfırdan eğittiğimiz 2D CNN modelimiz 0.9301 doğrulama Macro F1 ile VGGish referansını yakalayıp geçmiştir."),
        ],
        font_size=11.8,
        spacing=8,
    )

    # =========================================================================
    # SLIDE 9: EĞİTİM DİNAMİKLERİ VE AŞIRI ÖĞRENME (OVERFITTING) ANALİZİ
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    set_bg(s9)
    add_header(s9, "8. Eğitim Dinamikleri ve Aşırı Öğrenme (Overfitting) Analizi", "35 Epoch boyunca doğrulama kaybı ve Macro F1 eğrileri", 9, total)

    c1 = chart_learning_and_loss(histories)
    add_box(s9, 0.6, 1.35, 12.1, 4.25)
    s9.shapes.add_picture(c1, Inches(0.8), Inches(1.45), width=Inches(11.7))

    add_box(s9, 0.6, 5.75, 12.1, 1.3, bg=C_CREAM_CARD)
    add_list(
        s9, 0.85, 5.9, 11.6, 1.0,
        [
            ("2D CNN Kararlılığı", "SpecAugment ve BatchNorm2d sayesinde 2D CNN doğrulama kaybı 0.3554'ten 0.2248'e monoton düşmüş ve aşırı öğrenme (overfitting) yaşanmamıştır."),
            ("LSTM ve RNN Davranışı", "BiLSTM 10. epoch sonrasında eğitim kaybını 0.16'ya indirirken doğrulama kaybı ~0.32'de yataylaşmış; en iyi doğrulama F1 ağırlıkları (Best.pt) kaydedilerek erken durdurma korunmuştur."),
        ],
        font_size=11.2,
        spacing=5,
    )

    # =========================================================================
    # SLIDE 10: RESMÎ TEST KÜMESİ SONUÇLARI (TABLO)
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    set_bg(s10)
    add_header(s10, "9. Seçilen 4 Sınıflı Modellerin Resmî Test Sonuçları", "1.595 resmî test kesiti (1.856 bilinen etiket) üzerinde sabit doğrulama eşikleriyle performans", 10, total)

    add_box(s10, 0.6, 1.35, 12.1, 1.85, "Genel Model Karşılaştırması (OpenMIC Resmî Test Kümesi)")
    add_table(
        s10, 0.8, 1.85, 11.7, 1.2,
        ["Model", "Seçilen Epoch", "Macro F1 ↑", "Micro F1 ↑", "mAP ↑", "Ortalama ROC-AUC ↑", "Accuracy ↑", "Ortalama Özgüllük (TNR) ↑"],
        [
            ["BiRNN (openMicRnn4c)", "26", "0.8706", "0.8729", "0.9306", "0.8987", "%83.62", "%77.66"],
            ["BiLSTM (openMicLstm4c)", "27", "0.8772", "0.8807", "0.9278", "0.9004", "%84.27", "%75.20"],
            ["★ 2D CNN (openMicCnn4c)", "32", "0.9133", "0.9108", "0.9671", "0.9489", "%88.47", "%83.72"],
        ],
        col_widths=[2.2, 1.1, 1.35, 1.35, 1.35, 1.6, 1.35, 1.4],
        font_size=10,
    )

    add_box(s10, 0.6, 3.35, 12.1, 3.7, "Sınıf Bazında Resmî Test Performansı")
    rows_s10 = []
    for name in ("CNN", "LSTM", "RNN"):
        pc = metrics[name]["per_class"]
        for cls in TARGET_CLASSES:
            d = pc[cls]
            rows_s10.append([
                f"{'★ ' if name=='CNN' else ''}{name} · {LABELS_TR[cls]}",
                f"{d['threshold']:.2f}",
                str(d["known"]),
                f"{d['precision']:.4f}",
                f"{d['recall']:.4f}",
                f"{d['f1']:.4f}",
                f"{d['ap']:.4f}",
                f"{d['auc']:.4f}",
                f"%{d['tnr']*100:.1f}",
                f"TN:{d['tn']}  FP:{d['fp']}  FN:{d['fn']}  TP:{d['tp']}",
            ])
    add_table(
        s10, 0.8, 3.85, 11.7, 3.05,
        ["Model · Sınıf", "Eşik", "Bilinen", "Precision", "Recall", "F1 Skoru", "AP", "ROC-AUC", "Özgüllük", "Karışıklık Matrisi Hücreleri"],
        rows_s10,
        col_widths=[1.8, 0.7, 0.75, 0.95, 0.95, 0.95, 0.9, 0.95, 0.95, 2.8],
        font_size=8.6,
    )

    # =========================================================================
    # SLIDE 11: ROC EĞRİLERİ VE KARIŞIKLIK MATRİSLERİ
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    set_bg(s11)
    add_header(s11, "10. Sınıf Bazında ROC Eğrileri ve 2×2 Karışıklık Matrisleri", "Üst satır: Üç modelin ROC-AUC karşılaştırması · Alt satır: 2D CNN resmî test karışıklık matrisleri", 11, total)

    c2 = chart_roc_and_cm(metrics)
    add_box(s11, 0.6, 1.35, 12.1, 5.75)
    s11.shapes.add_picture(c2, Inches(0.75), Inches(1.45), width=Inches(11.8))

    # =========================================================================
    # SLIDE 12: HATA METRİKLERİ (MSE / BRIER, MAE, BCE) VE PİYANO-GİTAR DENETİMİ
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    set_bg(s12)
    add_header(s12, "11. Olasılık Hata Analizi (MSE, MAE, BCE) ve Çapraz Denetim", "Sınıf bazında sürekli olasılık hataları ve Piyano-Gitar ortak etiketli kesitlerde hata denetimi", 12, total)

    c3 = chart_errors_mse_mae(metrics)
    add_box(s12, 0.6, 1.35, 12.1, 3.75)
    s12.shapes.add_picture(c3, Inches(0.8), Inches(1.42), width=Inches(11.7))

    add_box(s12, 0.6, 5.25, 12.1, 1.85, "Hata Özeti ve Piyano-Gitar Ortak Etiketli Kesit Denetimi (evaluatePianoGuitar.py)", bg=C_CREAM_CARD)
    add_table(
        s12, 0.8, 5.75, 11.7, 1.2,
        ["Model", "Ort. Test MSE (Brier) ↓", "Ort. Test MAE ↓", "Ort. Test BCE ↓", "Test: Piyano Var / Gitar Yok (18 Kesit) Yanlış Gitar Alarmı", "Test: Gitar Var / Piyano Yok (24 Kesit) Yakalanan Gitar"],
        [
            ["BiRNN", f"{metrics['RNN']['macro_mse']:.4f}", f"{metrics['RNN']['macro_mae']:.4f}", f"{metrics['RNN']['macro_bce']:.4f}", "0 / 18 (%0 Yanlış Alarm)", "21 / 24 (%87.5 Duyarlılık)"],
            ["BiLSTM", f"{metrics['LSTM']['macro_mse']:.4f}", f"{metrics['LSTM']['macro_mae']:.4f}", f"{metrics['LSTM']['macro_bce']:.4f}", "0 / 18 (%0 Yanlış Alarm)", "21 / 24 (%87.5 Duyarlılık)"],
            ["★ 2D CNN", f"{metrics['CNN']['macro_mse']:.4f}", f"{metrics['CNN']['macro_mae']:.4f}", f"{metrics['CNN']['macro_bce']:.4f}", "0 / 18 (%0 Yanlış Alarm)", "23 / 24 (%95.8 Duyarlılık)"],
        ],
        col_widths=[1.4, 1.6, 1.4, 1.4, 3.0, 2.9],
        font_size=9.5,
    )

    # =========================================================================
    # SLIDE 13: WEB UYGULAMASI, MİMARİ ÇIKARIMLAR VE GELECEK ÇALIŞMALAR
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    set_bg(s13)
    add_header(s13, "12. Uygulama Arayüzü, Mimari Çıkarımlar ve Gelecek Çalışmalar", "Neden 2D CNN > BiLSTM > BiRNN sıralaması oluştu? Projeden elde edilen temel bulgular", 13, total)

    add_box(s13, 0.6, 1.4, 5.9, 3.1, "Neden 2D CNN > BiLSTM > BiRNN?")
    add_list(
        s13, 0.85, 1.95, 5.4, 2.4,
        [
            ("2D CNN (%91.33 F1 · 0.9671 mAP)", "Enstrüman tınısı (timbre), aynı andaki harmonik katların dikey diziliminde ve mızrap/çekiç/yay atağının 2B yerel dokusunda gizlidir. 3×3 evrişim filtreleri bu yerel zaman-frekans örüntülerini doğrudan yakalar."),
            ("BiLSTM (%87.72 F1) vs. BiRNN (%87.06 F1)", "498 zaman adımlı (10 sn) dizilerde standart RNN gradyan sönümlenmesi yaşarken, LSTM bellek kapıları uzun süreli yaylı (keman) ve vokal sürekliliğini daha iyi korumuştur."),
        ],
        font_size=11.5,
        spacing=8,
    )

    add_box(s13, 6.8, 1.4, 5.9, 3.1, "Web Arayüzü ve Canlı Test Sistemi (web/index.html)")
    add_list(
        s13, 7.05, 1.95, 5.4, 2.4,
        [
            ("Sıfır Bağımlılıklı HTML/JS & Python Sunucu", "MP3/WAV/OGG yükleme, 10 sn kayan pencere analizi, dalga formu üzerinde zaman aralığı seçip dinleme ve 75. yüzdelik skor birleştirme."),
            ("Çoklu Nesil Kıyaslama", "Aynı ekranda Güncel 4 Sınıf (models/), Eski 1. Nesil 20 Sınıf (old/) ve Yeni Mimari 20 Sınıf (try/) modellerini canlı karşılaştırma imkanı."),
        ],
        font_size=11.5,
        spacing=8,
    )

    add_box(s13, 0.6, 4.7, 12.1, 2.25, "Gelecek Çalışmalar", bg=C_CREAM_CARD)
    add_list(
        s13, 0.85, 5.25, 11.6, 1.55,
        [
            ("1. Kaynak Ayırma (Source Separation) ve Kare Düzeyinde Aktivite Tespiti", "10 saniyelik pencere tahminlerini 0.1 sn çözünürlüğe indirmek ve tespit edilen enstrümanları bağımsız ses kanallarına (stem) ayırmak."),
            ("2. Otomatik Nota ve Tablatür Çıkarımı (AMT)", "Ayrıştırılan gitar ve piyano kanallarından çoklu perde (multi-pitch) tahminiyle MIDI, nota kağıdı ve gitar tablatürü üretmek."),
            ("3. Tam Kanallı Veri Setleriyle (MedleyDB) Birlikte Çalma Kalibrasyonu", "Piyano ve gitarın aynı anda çaldığı kesitler için ayrı kanallı kayıtlarla veri artırma yapmak."),
        ],
        font_size=11.5,
        spacing=6,
    )

    # =========================================================================
    # SLIDE 14: KAYNAKÇA
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    set_bg(s14)
    add_header(s14, "13. Kaynakça", "Veri setleri ve derin öğrenme mimarileri için temel literatür referansları", 14, total)

    add_box(s14, 0.6, 1.4, 12.1, 5.55, "Akademik Yayınlar ve Veri Kaynakları")
    refs = [
        ("OpenMIC-2018 Veri Seti", "Humphrey, E. J., Durand, S., & McFee, B. (2018). OpenMIC-2018: An Open Data-set for Multiple Instrument Recognition. 19th International Society for Music Information Retrieval Conference (ISMIR), 438–444. https://ismir2018.ismir.net/doc/pdfs/193_Paper.pdf  ·  DOI: https://doi.org/10.5281/zenodo.1432913"),
        ("IRMAS & MedleyDB Veri Setleri", "Bosch, J. J. et al. (2012). A Comparison of Sound Segregation Techniques for Predominant Instrument Recognition in Musical Audio Signals. ISMIR. https://www.upf.edu/web/mtg/irmas  ·  Bittner, R. M. et al. (2014). MedleyDB: A Multitrack Dataset for Annotation-Intensive MIR Research. ISMIR. https://medleydb.weebly.com/"),
        ("AudioSet & VGGish Ses Temsili", "Gemmeke, J. F. et al. (2017). Audio Set: An Ontology and Human-Labeled Dataset for Audio Events. IEEE ICASSP. https://research.google.com/audioset/  ·  Hershey, S. et al. (2017). CNN Architectures for Large-Scale Audio Classification. IEEE ICASSP. https://arxiv.org/abs/1609.09430"),
        ("Müzik Sınıflandırmada 2D CNN & PANNs", "Kong, Q. et al. (2020). PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition. IEEE/ACM TASLP, 28, 2880–2894. https://arxiv.org/abs/1912.10211  ·  Choi, K. et al. (2017). Convolutional Recurrent Neural Networks for Music Classification. IEEE ICASSP. https://arxiv.org/abs/1609.04243"),
        ("LSTM, Attention Havuzlama & SpecAugment", "Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation, 9(8), 1735–1780.  ·  McFee, B., Salamon, J., & Bello, J. P. (2018). Adaptive Pooling Operators for Weakly Labeled Sound Event Detection. IEEE/ACM TASLP. https://arxiv.org/abs/1804.10070  ·  Park, D. S. et al. (2019). SpecAugment: A Simple Data Augmentation Method for ASR. Interspeech. https://arxiv.org/abs/1904.08779"),
    ]
    add_list(s14, 0.85, 2.05, 11.6, 4.7, refs, font_size=11, spacing=12)

    out_root = ROOT / "presentation.pptx"
    prs.save(str(out_root))
    print(f"Saved minimal projector-friendly presentation to {out_root} ({out_root.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
