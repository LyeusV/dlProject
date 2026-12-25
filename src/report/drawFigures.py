"""Draw every diagram and chart of the course report into docs/reports/figures."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle, Polygon, Rectangle

from src.data.audioFeatures import TARGET_CLASSES, log_mel
from src.data.prepareFeatures import ROOT, audio_path
from src.model.evaluateModels import rank_counts
from src.report import diagramKit
from src.report.diagramKit import ALT, EDGE, FILL, HEAD, Canvas, save
from src.report.collectScores import SCORES, collect

OUT = diagramKit.OUT = ROOT / "docs/reports/figures"
INK, MUTED, GRID = "#191919", "#666666", "#e3e6ea"
MODEL = {"CNN": "#257de0", "LSTM": "#f47230", "RNN": "#00b894"}
NAMES = {"CNN": "2D CNN", "LSTM": "LSTM", "RNN": "RNN"}
LABELS = {"guitar": "Gitar", "piano": "Piyano", "violin": "Keman", "voice": "Vokal"}
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.edgecolor": MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})


def use_case():
    c = Canvas(680, 560)
    c.box(125, 12, 430, 536, fill="white")
    c.text(340, 30, "Enstrüman Tanıma Sistemi", 10.5)
    left = ["UC-01\nSes dosyası yükleme", "UC-02\nHazır test kesiti seçme", "UC-03\nModel seçme",
            "UC-04\nTahminleri görüntüleme", "UC-05\nZaman aralığı seçme", "UC-06\nZaman çizelgesini inceleme"]
    right = ["UC-07\nVeriyi hazırlama", "UC-08\nModel eğitme", "UC-09\nThreshold belirleme",
             "UC-10\nTest değerlendirmesi", "UC-11\nKomut satırından\nanaliz"]
    c.actor(55, 230, "Kullanıcı")
    c.actor(625, 230, "Geliştirici")
    for i, value in enumerate(left):
        y = 80 + i * 86
        c.ellipse(235, y, 170, 60, value, 9)
        c.line([(80, 255), (150, y)], head="")
    for i, value in enumerate(right):
        y = 100 + i * 92
        c.ellipse(450, y, 160, 62, value, 9)
        c.line([(600, 255), (530, y)], head="")
    c.save("useCase")


def activity():
    c = Canvas(640, 800)
    def decision(x, y, value):
        c.ax.add_patch(Polygon([(x, y - 34), (x + 95, y), (x, y + 34), (x - 95, y)], fc=ALT, ec=EDGE, lw=1.1))
        c.text(x, y, value, 9)
    x = 230
    c.ax.add_patch(Circle((x, 18), 9, fc=EDGE, ec=EDGE))
    def step(y, value, h=40):
        c.box(x - 120, y, 240, h, value, rounded=True, size=9.2)
    c.line([(x, 27), (x, 46)]); step(46, "Ses dosyasının seçilmesi")
    c.line([(x, 86), (x, 110)]); decision(x, 144, "Dosya boyutu\ngeçerli mi?")
    c.line([(x, 178), (x, 206)], "Evet", (x + 20, 191)); step(206, "Sesin çözülmesi")
    c.line([(x, 246), (x, 270)]); decision(x, 304, "Dosya\nçözülebildi mi?")
    c.line([(x, 338), (x, 366)], "Evet", (x + 20, 351)); step(366, "Mono, 22.050 Hz dönüşümü")
    c.line([(x, 406), (x, 426)]); step(426, "10 saniyelik pencerelere ayırma\nve sessiz pencerelerin elenmesi", 46)
    c.line([(x, 472), (x, 492)]); step(492, "Log-Mel spectrogram hesaplama")
    c.line([(x, 532), (x, 552)]); step(552, "Modellerin çalıştırılması ve\n75. yüzdelik skorun alınması", 46)
    c.line([(x, 598), (x, 618)]); step(618, "Skorların threshold ile karşılaştırılması")
    c.line([(x, 658), (x, 678)]); step(678, "Sonucun kaydedilmesi ve gösterilmesi")
    c.line([(x, 718), (x, 746)])
    c.box(430, 206, 180, 44, "Hata iletisinin\ngösterilmesi", rounded=True, size=9.2)
    c.line([(x + 95, 144), (520, 144), (520, 206)], "Hayır", (375, 144))
    c.line([(x + 95, 304), (520, 304), (520, 250)], "Hayır", (375, 304))
    c.line([(610, 228), (626, 228), (626, 760), (x + 14, 760)])
    c.ax.add_patch(Circle((x, 760), 13, fc="white", ec=EDGE, lw=1.3))
    c.ax.add_patch(Circle((x, 760), 8, fc=EDGE, ec=EDGE))
    c.save("activity")


def context_flow():
    c = Canvas(680, 210)
    c.box(15, 70, 130, 60, "Kullanıcı", ALT)
    c.ellipse(340, 100, 190, 120, "0\nEnstrüman Tanıma\nSistemi")
    c.box(535, 20, 130, 55, "OpenMIC-2018\narşivi", ALT)
    c.box(535, 125, 130, 55, "Geliştirici", ALT)
    c.line([(145, 85), (247, 85)], "Ses dosyası", (196, 72))
    c.line([(250, 118), (145, 118)], "Skor ve kararlar", (197, 133))
    c.line([(535, 47), (425, 72)], "Ses ve etiket", (478, 44))
    c.line([(535, 142), (434, 112)], "Eğitim ayarı", (485, 109))
    c.line([(415, 137), (535, 165)], "Metrikler", (468, 168))
    c.save("contextFlow")


def data_flow():
    c = Canvas(700, 560)
    P = lambda x, y, v: c.ellipse(x, y, 140, 74, v, 9)
    c.box(15, 30, 125, 48, "OpenMIC-2018\narşivi", ALT)
    P(260, 54, "1\nVeriyi bölme")
    c.store(400, 34, 150, 38, "D1  Bölüm listeleri")
    P(260, 184, "2\nLog-Mel çıkarma")
    c.store(400, 165, 150, 38, "D2  Log-Mel cache")
    P(475, 296, "3\nModel eğitme")
    c.store(275, 277, 120, 38, "D3  Checkpoint")
    P(475, 420, "4\nThreshold belirleme\nve test")
    c.store(275, 401, 120, 38, "D4  Threshold")
    P(130, 360, "5\nSes analizi")
    c.box(15, 480, 125, 48, "Kullanıcı", ALT)
    c.store(275, 490, 150, 38, "D5  Analiz geçmişi")
    c.box(565, 396, 120, 48, "Geliştirici", ALT)
    c.line([(140, 54), (190, 54)]); c.line([(330, 54), (400, 54)])
    c.text(165, 40, "Metadata", 8.5)
    c.line([(77, 78), (77, 184), (190, 184)], "Ses", (77, 130))
    c.line([(475, 72), (475, 110), (300, 110), (283, 148)], "Kesit anahtarları", (390, 110))
    c.line([(330, 184), (400, 184)]); c.line([(475, 203), (475, 259)], "Feature", (475, 230))
    c.line([(405, 296), (395, 296)]); c.line([(335, 315), (335, 345), (440, 388)], "Model", (385, 366))
    c.line([(405, 420), (395, 420)])
    c.line([(275, 296), (185, 337)], "Model", (232, 316)); c.line([(275, 420), (187, 383)], "Threshold", (230, 402))
    c.line([(545, 420), (565, 420)]); c.text(600, 382, "Metrikler", 8.5)
    c.line([(60, 480), (100, 394)], "Ses dosyası", (62, 440)); c.line([(140, 397), (120, 480)], "Sonuç", (142, 440))
    c.line([(170, 391), (230, 509), (275, 509)], "Kayıt", (222, 480))
    c.save("dataFlow")


def architecture():
    c = Canvas(680, 470)
    layers = [("Sunum\nkatmanı", ["Web arayüzü\nindex.html", "Komut satırı\npredictAudio.py"]),
              ("Servis\nkatmanı", ["HTTP sunucusu\nserveApp.py", "Çıkarım modülü\npredictAudio.py"]),
              ("Model\nkatmanı", ["Eğitim\ntrainLstm.py", "Threshold ve test\nevaluateModels.py", "RNN, LSTM, 2D CNN\nPyTorch modelleri"]),
              ("Veri işleme\nkatmanı", ["Veri bölme\nprepareSplits.py", "Log-Mel dönüşümü\naudioFeatures.py", "Cache üretimi\nprepareFeatures.py"]),
              ("Dosya\nkatmanı", ["OpenMIC-2018\nses ve etiket", "Log-Mel cache\nNumPy", "Checkpoint ve\nthreshold", "Analiz geçmişi\nJSON"])]
    for i, (name, parts) in enumerate(layers):
        y = 10 + i * 92
        c.box(10, y, 660, 74, fill="white")
        c.text(62, y + 37, name, 9.5)
        gap, width = 12, (540 - 12 * (len(parts) - 1)) / len(parts)
        for j, part in enumerate(parts):
            c.box(118 + j * (width + gap), y + 12, width, 50, part, size=8.8)
        if i:
            c.line([(388, y - 18), (388, y)], back=True)
    c.save("architecture")


def component():
    c = Canvas(700, 430)
    def comp(x, y, name, w=150, h=52):
        c.box(x, y, w, h, name, size=9)
        for k in (12, 30):
            c.ax.add_patch(Rectangle((x - 6, y + k), 12, 8, fc="white", ec=EDGE, lw=1))
    comp(20, 20, "web/index.html"); comp(270, 20, "web/serveApp"); comp(520, 20, "uploadHistory.json")
    comp(270, 130, "model/predictAudio"); comp(520, 130, "validationThresholds\n.json")
    comp(20, 240, "model/evaluateModels"); comp(270, 240, "model/train/trainLstm"); comp(520, 240, "models/*Best.pt")
    comp(20, 350, "data/prepareSplits"); comp(270, 350, "data/prepareFeatures"); comp(520, 350, "data/audioFeatures")
    d = lambda pts, label="", at=None: c.line(pts, label, at, head="->", dashed=True)
    d([(170, 46), (264, 46)], "HTTP", (215, 34)); d([(420, 46), (514, 46)], "yazar", (466, 34))
    d([(345, 72), (345, 130)]); d([(420, 156), (514, 156)], "okur", (466, 144))
    d([(345, 182), (345, 240)], "model sınıfları", (345, 211))
    d([(420, 170), (470, 170), (470, 254), (514, 254)], "okur", (470, 212))
    d([(420, 274), (514, 274)], "yazar", (466, 286))
    d([(170, 266), (264, 266)]); d([(345, 292), (345, 350)], "cache", (345, 321))
    d([(420, 376), (514, 376)]); d([(264, 376), (170, 376)], "liste okur", (217, 364))
    d([(95, 240), (95, 104), (595, 104), (595, 130)], "threshold yazar", (190, 104))
    c.save("component")


def class_diagram():
    c = Canvas(720, 560)
    c.entity(285, 10, 150, "nn.Module", ["parameters()"])
    common = ["mean : buffer", "std : buffer", "input_norm : LayerNorm"]
    c.entity(15, 130, 200, "InstrumentRnn", [*common, "rnn : RNN", "pool : TemporalAttentionPool", "classifier : Sequential"], ["forward(features)"])
    c.entity(260, 130, 200, "InstrumentLstm", [*common, "lstm : LSTM", "pool : TemporalAttentionPool", "classifier : Sequential"], ["forward(features)"])
    c.entity(505, 130, 200, "InstrumentCnn", ["mean : buffer", "std : buffer", "features : Sequential", "classifier : Sequential"], ["forward(features)"])
    for x in (115, 360, 605):
        c.line([(x, 130), (x, 98), (360, 98), (360, 59)], head="")
    c.triangle(360, 59)
    c.entity(135, 340, 210, "TemporalAttentionPool", ["attn : Sequential"], ["forward(sequence)"])
    for x in (115, 360):
        c.line([(x, 289), (x, 316), (240, 316), (240, 340)], head="")
        c.ax.add_patch(Polygon([(x, 289), (x + 6, 297), (x, 305), (x - 6, 297)], fc=EDGE, ec=EDGE))
    c.entity(15, 455, 200, "Clips", ["features, targets, masks", "augment : bool"], ["__getitem__(index)"], row=16)
    c.entity(260, 455, 200, "Dataset", ["__len__()", "__getitem__(index)"], row=16)
    c.line([(215, 490), (260, 490)], head="")
    c.triangle(260, 490, "right")
    c.entity(505, 325, 200, "AppHandler", ["WEB_DIR, HISTORY_PATH"], ["do_GET()", "do_POST()", "_send_json(status, payload)"])
    c.entity(505, 485, 200, "BaseHTTPRequestHandler", ["path, headers, rfile"])
    c.line([(605, 432), (605, 485)], head="")
    c.triangle(605, 485, "down")
    c.save("classDiagram")


def sequence():
    c = Canvas(720, 500)
    names = ["Kullanıcı", "index.html", "AppHandler", "predictAudio", "Modeller", "uploadHistory\n.json"]
    xs = [55, 175, 300, 425, 545, 660]
    for x, name in zip(xs, names):
        c.box(x - 50, 8, 100, 36, name, HEAD, 9)
        c.ax.plot((x, x), (44, 490), color=MUTED, lw=.9, ls=(0, (4, 3)))
    calls = [(0, 1, "Dosya seçimi"), (1, 2, "POST /api/predict"), (2, 3, "analyze_audio"), (3, 3, "Pencere ve log-Mel"),
             (3, 4, "Log-Mel batch"), (4, 3, "Sigmoid skorları"), (3, 3, "Yüzdelik ve threshold"), (3, 2, "Sonuç"),
             (2, 5, "append_upload_history"), (2, 1, "JSON yanıtı"), (1, 0, "Skorlar ve kararlar")]
    y = 78
    for start, end, label in calls:
        a, b = xs[start], xs[end]
        if a == b:
            c.line([(a, y), (a + 34, y), (a + 34, y + 20), (a, y + 20)])
            c.text(a + 40, y + 10, label, 8.5, ha="left", bbox=dict(fc="white", ec="none", pad=1))
            y += 44
        else:
            c.line([(a, y), (b, y)], dashed=start > end)
            c.text((a + b) / 2, y - 9, label, 8.5, bbox=dict(fc="white", ec="none", pad=.6))
            y += 37
    c.save("sequence")


def entity_relation():
    c = Canvas(720, 520)
    c.entity(15, 20, 185, "Clip", ["PK  sample_key", "track_id", "artist_id", "start_time", "split"])
    c.entity(270, 20, 185, "Label", ["PK, FK  sample_key", "PK, FK  instrument", "Y_true", "Y_mask"])
    c.entity(525, 20, 185, "Instrument", ["PK  instrument", "class_index"])
    c.entity(15, 200, 185, "IndividualResponse", ["PK, FK  sample_key", "PK, FK  instrument", "PK  worker_id", "worker_trust", "channel", "response"])
    c.entity(525, 200, 185, "Threshold", ["PK, FK  architecture", "PK, FK  instrument", "threshold"])
    c.entity(525, 375, 185, "ModelRun", ["PK  architecture", "checkpoint", "sha256", "epoch"])
    c.entity(15, 385, 185, "Analysis", ["PK  timestamp", "file", "durationSeconds", "windowsAnalyzed"])
    c.entity(270, 360, 185, "Prediction", ["PK, FK  timestamp", "PK, FK  architecture", "PK, FK  instrument", "percent", "threshold", "present"])
    r = lambda pts, a, b: (c.line(pts, head=""), c.text(*a[0], a[1], 9), c.text(*b[0], b[1], 9))
    r([(200, 70), (270, 70)], ((209, 61), "1"), ((261, 61), "N"))
    r([(525, 60), (455, 60)], ((516, 51), "1"), ((464, 51), "N"))
    r([(107, 137), (107, 200)], ((116, 148), "1"), ((117, 190), "N"))
    r([(560, 86), (560, 160), (235, 160), (235, 270), (200, 270)], ((569, 97), "1"), ((210, 261), "N"))
    r([(617, 86), (617, 200)], ((626, 97), "1"), ((627, 190), "N"))
    r([(617, 375), (617, 283)], ((626, 364), "1"), ((627, 294), "N"))
    r([(525, 440), (455, 440)], ((516, 431), "1"), ((464, 431), "N"))
    r([(200, 440), (270, 440)], ((209, 431), "1"), ((261, 431), "N"))
    r([(590, 86), (590, 180), (362, 180), (362, 360)], ((581, 97), "1"), ((373, 350), "N"))
    c.save("entityRelation")


def networks():
    c = Canvas(700, 330)
    cnn = ["Log-Mel\n498 × 64", "Standardi-\nzation", "2 × Conv 3×3\n32 filtre\nMaxPool", "2 × Conv 3×3\n64 filtre\nMaxPool",
           "Conv, MaxPool\nConv\n64 filtre", "Mean + Max\npooling\n1024", "Linear 64\nReLU", "Linear 4\nSigmoid"]
    rnn = ["Log-Mel\n498 × 64", "Standardi-\nzation\nLayerNorm", "Bidirectional\nRNN / LSTM\n64 birim", "Bidirectional\nRNN / LSTM\n64 birim",
           "Attention +\nMean + Max\npooling", "LayerNorm\nDropout\n384", "Linear 64\nReLU", "Linear 4\nSigmoid"]
    for y, title, steps in ((40, "2D CNN", cnn), (200, "RNN ve LSTM", rnn)):
        c.text(10, y - 18, title, 10.5, ha="left")
        for i, value in enumerate(steps):
            c.box(8 + i * 86.5, y, 76, 92, value, size=8, fill=ALT if i in (0, 7) else FILL)
            if i:
                c.line([(8 + i * 86.5 - 10.5, y + 46), (8 + i * 86.5, y + 46)])
    c.save("networks")


def style(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=.8)
    ax.tick_params(length=0, colors=MUTED)


def label_chart(data):
    known, truth = data["mask"], data["truth"] >= .5
    order = np.argsort(-(known & truth).sum(0))
    y = np.arange(20)
    fig, ax = plt.subplots(figsize=(6.6, 5.3), layout="constrained")
    ax.barh(y - .2, (known & truth).sum(0)[order], .36, color="#257de0", label="Pozitif")
    ax.barh(y + .2, (known & ~truth).sum(0)[order], .36, color="#f47230", label="Negatif")
    ax.set_yticks(y, data["classes"][order]); ax.invert_yaxis()
    ax.set_xlabel("Bilinen etiket sayısı"); style(ax, "x"); ax.legend(frameon=False, ncols=2, loc="lower center", bbox_to_anchor=(.5, 1))
    save(fig, "labelCounts")


def spectrograms():
    clips = [("003904_138240", "Gitar"), ("065662_19200", "Piyano"), ("028863_15360", "Keman"), ("153477_80640", "Vokal")]
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.8), layout="constrained", sharex=True, sharey=True)
    for ax, (key, name) in zip(axes.flat, clips):
        image = ax.imshow(log_mel(audio_path(key)).T, origin="lower", aspect="auto", extent=(0, 10, 0, 64), cmap="magma", vmin=-50, vmax=40)
        ax.set_title(f"{name}, {key}", fontsize=9.5)
    for ax in axes[1]: ax.set_xlabel("Zaman (s)")
    for ax in axes[:, 0]: ax.set_ylabel("Mel bandı")
    fig.colorbar(image, ax=axes, label="dB", shrink=.8)
    save(fig, "spectrograms")


def learning():
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.7), layout="constrained", sharey=True)
    for ax, (arch, color) in zip(axes, MODEL.items()):
        path = ROOT / f"models/openMic{arch.title()}4cBest.pt"
        history = torch.load(path, map_location="cpu", weights_only=True)["history"]
        x = [r["epoch"] for r in history]
        ax.plot(x, [r["trainLoss"] for r in history], color=color, lw=1.8, ls="--", label="Eğitim loss")
        ax.plot(x, [r["validationLoss"] for r in history], color=color, lw=2, label="Validation loss")
        ax.set_title(NAMES[arch], fontsize=10); ax.set_xlabel("Epoch"); style(ax); ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Loss"); axes[0].set_ylim(0.1, .45)
    save(fig, "learning")
    fig, ax = plt.subplots(figsize=(6.4, 3), layout="constrained")
    for arch, color in MODEL.items():
        history = torch.load(ROOT / f"models/openMic{arch.title()}4cBest.pt", map_location="cpu", weights_only=True)["history"]
        ax.plot([r["epoch"] for r in history], [r["macroF1"] for r in history], color=color, lw=2, label=NAMES[arch])
        ax.plot(history[-1]["epoch"], history[-1]["macroF1"], "o", color=color, ms=8, mec="white", mew=1.5)
    ax.set(xlabel="Epoch", ylabel="Validation macro F1"); style(ax); ax.legend(frameon=False, loc="lower right")
    save(fig, "validationF1")


def test_charts(data):
    thresholds = json.loads((ROOT / "docs/model/validationThresholds.json").read_text())
    columns = [list(data["classes"]).index(name) for name in TARGET_CLASSES]
    counts, roc = {}, plt.subplots(2, 2, figsize=(6.6, 6.2), layout="constrained")
    for i, (name, column) in enumerate(zip(TARGET_CLASSES, columns)):
        mask = data["mask"][:, column]; y = data["truth"][mask, column] >= .5
        ax = roc[1].flat[i]
        for arch, color in MODEL.items():
            p = data[arch][mask, i]
            _, tp, fp = rank_counts(y, p)
            tpr, fpr = np.r_[0, tp / y.sum()], np.r_[0, fp / (~y).sum()]
            ax.plot(fpr, tpr, color=color, lw=1.8, label=f"{NAMES[arch]}, AUC {np.trapezoid(tpr, fpr):.3f}".replace(".", ","))
            q = p >= thresholds[arch]["thresholds"][i]
            counts[arch, name] = np.array([[(~q & ~y).sum(), (q & ~y).sum()], [(~q & y).sum(), (q & y).sum()]])
        ax.plot([0, 1], [0, 1], color=MUTED, lw=.8, ls=":")
        ax.set(title=LABELS[name], xlabel="False positive rate", ylabel="True positive rate"); style(ax, "both")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(roc[0], "rocCurves")
    fig, axes = plt.subplots(3, 4, figsize=(7, 5.7), layout="constrained")
    for r, arch in enumerate(MODEL):
        for k, name in enumerate(TARGET_CLASSES):
            ax, cells = axes[r, k], counts[arch, name]
            share = cells / cells.sum(1, keepdims=True)
            ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
            for (a, b), n in np.ndenumerate(cells):
                ax.text(b, a, str(n), ha="center", va="center", fontsize=11, color="white" if share[a, b] > .55 else INK)
            ax.set_xticks([0, 1], ["Yok", "Var"]); ax.set_yticks([0, 1], ["Yok", "Var"]); ax.tick_params(length=0, labelsize=8)
            for spine in ax.spines.values(): spine.set_visible(False)
            if not r: ax.set_title(LABELS[name], fontsize=10)
            if r == 2: ax.set_xlabel("Tahmin", fontsize=9)
            ax.set_ylabel(f"{NAMES[arch]}\nGerçek" if not k else "", fontsize=9)
    save(fig, "confusionMatrices")
    fig, ax = plt.subplots(figsize=(6.6, 3), layout="constrained")
    for j, (arch, color) in enumerate(MODEL.items()):
        f1 = [2 * counts[arch, n][1, 1] / (2 * counts[arch, n][1, 1] + counts[arch, n][0, 1] + counts[arch, n][1, 0]) for n in TARGET_CLASSES]
        bars = ax.bar(np.arange(4) + (j - 1) * .26, f1, .23, color=color, label=NAMES[arch])
        ax.bar_label(bars, [f"{v:.3f}".replace(".", ",") for v in f1], fontsize=8, padding=2)
    ax.set_xticks(range(4), [LABELS[n] for n in TARGET_CLASSES]); ax.set_ylabel("Test F1"); ax.set_ylim(0, 1.05)
    style(ax); ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(.5, 1.17))
    save(fig, "classF1")
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.6), layout="constrained", sharex=True)
    for i, (ax, name, column) in enumerate(zip(axes.flat, TARGET_CLASSES, columns)):
        mask = data["mask"][:, column]; y = data["truth"][mask, column] >= .5; p = data["CNN"][mask, i]
        ax.hist([p[~y], p[y]], bins=np.linspace(0, 1, 11), color=["#f47230", "#257de0"], label=["Negatif", "Pozitif"], rwidth=.85)
        cut = thresholds["CNN"]["thresholds"][i]
        ax.axvline(cut, color=INK, lw=1.2, ls="--")
        ax.set_title(f"{LABELS[name]}, threshold {cut:.2f}".replace(".", ","), fontsize=10); style(ax)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, ncols=2, loc="outside upper center")
    for ax in axes[1]: ax.set_xlabel("Sigmoid skoru")
    for ax in axes[:, 0]: ax.set_ylabel("Kesit sayısı")
    save(fig, "scoreDistribution")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not SCORES.is_file():
        collect()
    for draw in (use_case, activity, context_flow, data_flow, architecture, component, class_diagram, sequence, entity_relation, networks):
        draw()
    if "--diagrams" in sys.argv:
        return
    with np.load(SCORES) as raw:
        test = dict(classes=raw["classes"], mask=raw["test_mask"], truth=raw["test_truth"], **{a: raw[f"test_focus_{a}"] for a in MODEL})
    with np.load(ROOT / "dataset/openmic-2018/openmic-2018.npz", allow_pickle=True, encoding="latin1") as archive:
        label_chart(dict(classes=test["classes"], mask=archive["Y_mask"].astype(bool), truth=archive["Y_true"]))
    spectrograms(); learning(); test_charts(test)


if __name__ == "__main__":
    main()
