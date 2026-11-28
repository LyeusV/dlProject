"""Generate the single-page HTML application (web/index.html) blending clean UI with range playback, historical comparison, and expandable insights."""
import csv
import json

import numpy as np
import soundfile as sf
import torch
from scipy.special import expit

from src.data.audioFeatures import TARGET_CLASSES, log_mel
from src.model.validation.compareRepresentations import summary
from src.model.predictAudio import DISPLAY_ORDER, LABELS_TR, analyze_audio
from src.data.prepareFeatures import audio_path
from src.model.train.trainLstm import DATA, ROOT

DEMO_CLIPS = [
    ("003904_138240", "Akustik Gitar", "Gitar VAR · Keman YOK · Vokal YOK"),
    ("065662_19200", "Solo Piyano (Bach Goldberg)", "Piyano VAR · Gitar YOK · Vokal YOK"),
    ("153477_80640", "Polifonik Vokal Koro", "Vokal VAR · Gitar YOK · Piyano YOK · Keman YOK"),
    ("028863_15360", "Keman", "Keman VAR · Gitar YOK · Vokal YOK"),
    ("088703_157440", "Gitar + Vokal", "Gitar VAR · Vokal VAR · Piyano YOK"),
    ("026913_211200", "Keman + Vokal", "Keman VAR · Vokal VAR · Gitar YOK"),
    ("053929_184320", "Piyano + Keman", "Piyano VAR · Keman VAR · Gitar YOK"),
    ("091495_57600", "Piyano + Keman (4 sınıf etiketli)", "Piyano VAR · Keman VAR · Gitar YOK · Vokal YOK"),
]


def main():
    mapping = json.loads((DATA / "class-map.json").read_text(encoding="utf8"))
    all_classes = sorted(mapping, key=mapping.get)
    cols = [mapping[c] for c in TARGET_CLASSES]
    test_set = set((DATA / "partitions/split01_test.csv").read_text(encoding="utf8").splitlines())

    with np.load(DATA / "openmic-2018.npz", allow_pickle=True, encoding="latin1") as archive:
        lookup = {k: i for i, k in enumerate(archive["sample_key"])}
        y_true = archive["Y_true"][:, cols]
        y_mask = archive["Y_mask"][:, cols]
        y_true_all = archive["Y_true"]
        y_mask_all = archive["Y_mask"]
        vgg_x = archive["X"]

    meta = {}
    with (DATA / "openmic-2018-metadata.csv").open(encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            if row["sample_key"] in {k for k, _, _ in DEMO_CLIPS}:
                meta[row["sample_key"]] = row

    vgg_state = np.load(ROOT / "models/vggishFourSources.npz", allow_pickle=True)
    vgg_center, vgg_scale, vgg_weights = vgg_state["center"], vgg_state["scale"], vgg_state["weights"]

    items = []
    for key, category, subtitle in DEMO_CLIPS:
        if key not in test_set:
            raise ValueError(f"Demo clip {key} is not in official test split!")
        row = lookup[key]
        ogg_path = audio_path(key)
        analysis = analyze_audio(ogg_path, filename=f"{key}.ogg")

        vgg_feat = (summary(vgg_x[row : row + 1]) - vgg_center) / vgg_scale
        vgg_probs = expit(vgg_feat @ vgg_weights[:, :-1].T + vgg_weights[:, -1])[0]
        analysis["predictions"]["VGGish"] = {
            TARGET_CLASSES[i]: dict(
                percent=round(float(vgg_probs[i] * 100), 1),
                threshold=50.0,
                present=bool(vgg_probs[i] >= 0.5),
            )
            for i in range(len(TARGET_CLASSES))
        }

        truth = {}
        for i, cls_name in enumerate(TARGET_CLASSES):
            if y_mask[row, i]:
                truth[cls_name] = "VAR" if y_true[row, i] >= 0.5 else "YOK"
            else:
                truth[cls_name] = "Bilinmiyor"

        truth_all = {}
        for i, cls_name in enumerate(all_classes):
            if y_mask_all[row, i]:
                truth_all[cls_name] = "VAR" if y_true_all[row, i] >= 0.5 else "YOK"

        info = meta.get(key, {})
        items.append(
            dict(
                key=key,
                category=category,
                subtitle=subtitle,
                artist=info.get("artist_name", "Bilinmeyen Sanatçı"),
                title=info.get("track_title", key),
                license=info.get("license", "CC"),
                file=f"{key}.ogg",
                durationSeconds=analysis["durationSeconds"],
                windowsAnalyzed=analysis["windowsAnalyzed"],
                audioServer=f"/audio/{key}.ogg",
                audioRelative=f"../dataset/openmic-2018/audio/{key[:3]}/{key}.ogg",
                bars=analysis["bars"],
                truth=truth,
                truthAll=truth_all,
                predictions=analysis["predictions"],
                timelines=analysis["timelines"],
                oldPredictions=analysis["oldPredictions"],
                oldTimelines=analysis["oldTimelines"],
                tryPredictions=analysis["tryPredictions"],
                tryTimelines=analysis["tryTimelines"],
            )
        )

    other_classes = [c for c in all_classes if c not in DISPLAY_ORDER]

    html = f"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Çoklu Müzik Enstrümanı ve Vokal Tespiti</title>
<style>
  :root {{
    --bg: #0d1117;
    --card: #161b22;
    --card-alt: #1c222b;
    --border: #2a323f;
    --text: #e6edf3;
    --muted: #8b949e;
    --green: #19b36b;
    --green-bg: rgba(25, 179, 107, 0.14);
    --gray-bar: #5b6472;
    --blue: #4f86df;
    --amber: #e09f3e;
    --purple: #a371f7;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 1.75rem 1rem 4rem;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, system-ui, sans-serif;
    line-height: 1.5;
  }}
  .container {{
    max-width: 1020px;
    margin: 0 auto;
  }}
  header {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 1rem;
    margin-bottom: 1.25rem;
  }}
  h1 {{
    font-size: 1.5rem;
    margin: 0 0 0.25rem;
    font-weight: 650;
  }}
  .lead {{
    color: var(--muted);
    margin: 0;
    font-size: 0.92rem;
    max-width: 700px;
  }}
  .server-badge {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.8rem;
    font-weight: 600;
    padding: 0.38rem 0.75rem;
    border-radius: 99px;
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--muted);
  }}
  .server-badge .dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--amber);
  }}
  .server-badge.online {{
    color: #3dd68c;
    border-color: rgba(25, 179, 107, 0.35);
  }}
  .server-badge.online .dot {{
    background: var(--green);
  }}
  .upload-card {{
    background: var(--card);
    border: 1.5px dashed #3b4659;
    border-radius: 16px;
    padding: 1.15rem 1.4rem;
    margin-bottom: 1.2rem;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    transition: all 0.15s ease;
  }}
  .upload-card.dragover {{
    border-color: var(--blue);
    background: #182334;
  }}
  .upload-info {{
    display: flex;
    align-items: center;
    gap: 0.9rem;
  }}
  .upload-icon {{
    width: 44px;
    height: 44px;
    border-radius: 12px;
    background: #1b283d;
    border: 1px solid #30476e;
    color: #8ab4f8;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.25rem;
    font-weight: 700;
  }}
  .upload-title {{
    font-weight: 650;
    font-size: 0.98rem;
    margin: 0;
  }}
  .upload-sub {{
    color: var(--muted);
    font-size: 0.82rem;
    margin: 0.15rem 0 0;
  }}
  .btn-primary {{
    background: var(--blue);
    color: #fff;
    border: none;
    border-radius: 9px;
    padding: 0.55rem 1.05rem;
    font-size: 0.88rem;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s ease;
  }}
  .btn-primary:hover {{
    background: #3d75d2;
  }}
  .btn-secondary {{
    background: var(--card-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.42rem 0.8rem;
    font-size: 0.82rem;
    font-weight: 600;
    cursor: pointer;
  }}
  .btn-secondary:hover {{
    border-color: #4b586e;
  }}
  .toolbar {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.75rem;
    align-items: center;
    justify-content: space-between;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 0.8rem 1.1rem;
    margin-bottom: 1.1rem;
  }}
  .model-group {{
    display: flex;
    gap: 0.45rem;
    flex-wrap: wrap;
  }}
  .model-btn {{
    background: var(--card-alt);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.42rem 0.82rem;
    font-size: 0.85rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }}
  .model-btn:hover {{
    color: var(--text);
    border-color: #445166;
  }}
  .model-btn.active {{
    background: #1f3352;
    color: #8ab4f8;
    border-color: var(--blue);
  }}
  .edition-group {{
    display: flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.82rem;
    color: var(--muted);
  }}
  .edition-select {{
    background: var(--card-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.38rem 0.65rem;
    font-size: 0.83rem;
    font-weight: 600;
  }}
  .clip-tabs {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(225px, 1fr));
    gap: 0.55rem;
    margin-bottom: 1.25rem;
  }}
  .clip-tab {{
    text-align: left;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 0.65rem 0.85rem;
    color: var(--text);
    cursor: pointer;
    transition: all 0.15s ease;
  }}
  .clip-tab:hover {{
    border-color: #465368;
    background: var(--card-alt);
  }}
  .clip-tab.active {{
    border-color: var(--blue);
    background: #1a2433;
    box-shadow: 0 0 0 1px var(--blue);
  }}
  .clip-tab .tag {{
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    color: #8ab4f8;
    margin-bottom: 0.15rem;
  }}
  .clip-tab .title {{
    display: block;
    font-size: 0.87rem;
    font-weight: 600;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .clip-tab .sub {{
    display: block;
    font-size: 0.74rem;
    color: var(--muted);
    margin-top: 0.12rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .stage {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 1.5rem 1.6rem;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
  }}
  .stage-top {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 1rem;
    margin-bottom: 0.9rem;
  }}
  .song-meta {{
    display: flex;
    align-items: center;
    gap: 0.85rem;
  }}
  .wave-icon {{
    width: 42px;
    height: 42px;
    border-radius: 10px;
    background: var(--card-alt);
    border: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    color: var(--blue);
    font-size: 1.1rem;
  }}
  .song-title {{
    font-size: 1.12rem;
    font-weight: 650;
    margin: 0;
  }}
  .song-sub {{
    font-size: 0.85rem;
    color: var(--muted);
    margin: 0.15rem 0 0;
  }}
  .metric-pill {{
    font-size: 0.81rem;
    color: var(--muted);
    background: var(--card-alt);
    border: 1px solid var(--border);
    padding: 0.38rem 0.75rem;
    border-radius: 8px;
  }}
  .metric-pill b {{
    color: var(--text);
  }}
  audio {{
    width: 100%;
    height: 38px;
    margin: 0.35rem 0 0.5rem;
    border-radius: 8px;
  }}
  .waveform {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 4px;
    height: 88px;
    padding: 0.7rem 0.5rem;
    margin: 0.25rem 0 0.75rem;
    background: rgba(13, 17, 23, 0.6);
    border-radius: 12px;
    border: 1px solid rgba(255, 255, 255, 0.04);
    cursor: pointer;
    user-select: none;
  }}
  .wave-bar {{
    flex: 1;
    background: var(--blue);
    border-radius: 99px;
    min-height: 8px;
    opacity: 0.55;
    transition: opacity 0.12s ease, background 0.12s ease;
  }}
  .wave-bar.in-range {{
    opacity: 0.85;
  }}
  .wave-bar.played {{
    opacity: 1;
    background: #72a7fb;
  }}
  .range-bar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.65rem;
    background: var(--card-alt);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.55rem 0.85rem;
    margin-bottom: 1.25rem;
    font-size: 0.82rem;
  }}
  .range-controls {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.55rem;
  }}
  .range-controls input[type="number"] {{
    width: 68px;
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.28rem 0.45rem;
    font-size: 0.82rem;
  }}
  .section-title {{
    font-size: 1.02rem;
    font-weight: 650;
    margin: 0 0 0.85rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
  }}
  .section-title span {{
    font-size: 0.8rem;
    font-weight: 400;
    color: var(--muted);
  }}
  .source-row {{
    display: grid;
    grid-template-columns: 88px 1fr 62px 28px auto;
    align-items: center;
    gap: 0.85rem;
    padding: 0.65rem 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.04);
  }}
  .source-row:last-child {{
    border-bottom: none;
  }}
  .source-name {{
    font-size: 0.95rem;
    font-weight: 550;
  }}
  .bar-track {{
    width: 100%;
    height: 11px;
    background: rgba(255, 255, 255, 0.06);
    border-radius: 99px;
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    border-radius: 99px;
    transition: width 0.35s cubic-bezier(0.22, 1, 0.36, 1), background-color 0.25s ease;
  }}
  .bar-fill.present {{
    background: var(--green);
  }}
  .bar-fill.absent {{
    background: var(--gray-bar);
  }}
  .source-pct {{
    text-align: right;
    font-weight: 650;
    font-size: 0.95rem;
    font-variant-numeric: tabular-nums;
  }}
  .status-icon {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 22px;
    height: 22px;
    border-radius: 50%;
    font-size: 0.78rem;
    font-weight: 700;
  }}
  .status-icon.present {{
    color: var(--green);
    border: 1.5px solid var(--green);
    background: var(--green-bg);
  }}
  .status-icon.absent {{
    color: var(--muted);
    border: 1.5px solid #49515e;
  }}
  .truth-badge {{
    font-size: 0.75rem;
    padding: 0.2rem 0.55rem;
    border-radius: 6px;
    text-align: center;
    font-weight: 600;
    min-width: 112px;
  }}
  .truth-VAR {{
    background: rgba(25, 179, 107, 0.14);
    color: #3dd68c;
    border: 1px solid rgba(25, 179, 107, 0.35);
  }}
  .truth-YOK {{
    background: rgba(139, 148, 158, 0.12);
    color: #b1bac4;
    border: 1px solid rgba(139, 148, 158, 0.28);
  }}
  .truth-Bilinmiyor {{
    background: rgba(224, 159, 62, 0.1);
    color: #e09f3e;
    border: 1px solid rgba(224, 159, 62, 0.25);
  }}
  .compare-table {{
    width: 100%;
    border-collapse: collapse;
    margin-top: 1.15rem;
    font-size: 0.83rem;
    background: var(--card-alt);
    border-radius: 12px;
    overflow: hidden;
  }}
  .compare-table th, .compare-table td {{
    padding: 0.55rem 0.7rem;
    text-align: right;
    border-bottom: 1px solid var(--border);
  }}
  .compare-table th:first-child, .compare-table td:first-child {{
    text-align: left;
    font-weight: 600;
  }}
  .compare-table th {{
    color: var(--muted);
    font-weight: 600;
    background: rgba(0, 0, 0, 0.22);
  }}
  .compare-table tr:last-child td {{
    border-bottom: none;
  }}
  details.drawer {{
    margin-top: 0.9rem;
    background: var(--card-alt);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
  }}
  details.drawer summary {{
    padding: 0.75rem 1rem;
    font-size: 0.88rem;
    font-weight: 600;
    cursor: pointer;
    color: #8ab4f8;
    display: flex;
    justify-content: space-between;
    align-items: center;
    list-style: none;
  }}
  details.drawer summary::-webkit-details-marker {{
    display: none;
  }}
  details.drawer summary::after {{
    content: "▾";
    color: var(--muted);
    font-size: 0.9rem;
    transition: transform 0.15s ease;
  }}
  details.drawer[open] summary::after {{
    transform: rotate(180deg);
  }}
  .drawer-body {{
    padding: 0 1rem 1rem;
    border-top: 1px solid var(--border);
  }}
  .other-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(210px, 1fr));
    gap: 0.5rem;
    margin-top: 0.75rem;
  }}
  .other-chip {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.45rem 0.7rem;
    border-radius: 8px;
    background: var(--bg);
    border: 1px solid var(--border);
    font-size: 0.81rem;
  }}
  .other-chip.pos {{
    border-color: rgba(25, 179, 107, 0.45);
    background: rgba(25, 179, 107, 0.08);
  }}
  .win-row {{
    padding: 0.42rem 0.5rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    font-size: 0.82rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    cursor: pointer;
    border-radius: 6px;
  }}
  .win-row:hover {{
    background: rgba(79, 134, 223, 0.12);
  }}
  .win-row.active {{
    background: rgba(79, 134, 223, 0.2);
    border-left: 3px solid var(--blue);
  }}
  @media (max-width: 680px) {{
    .source-row {{
      grid-template-columns: 74px 1fr 50px 24px auto;
      gap: 0.45rem;
    }}
  }}
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>Derin Öğrenme Tabanlı Çoklu Enstrüman ve Vokal Tespiti</h1>
      <p class="lead">İster bilgisayarından bir <b>MP3 / WAV / OGG</b> şarkı yükle, ister aşağıdaki <b>resmî OpenMIC test kesitlerinden</b> birine tıklayarak <b>Güncel (4 Sınıf), Eski (1. Nesil 20 Sınıf) ve Yeni Mimari 20 Sınıf</b> modellerini canlı karşılaştır.</p>
    </div>
    <div class="server-badge" id="serverBadge">
      <span class="dot"></span>
      <span id="serverText">Statik Test Modu</span>
    </div>
  </header>

  <div class="upload-card" id="dropZone">
    <div class="upload-info">
      <div class="upload-icon">♪</div>
      <div>
        <p class="upload-title" id="uploadTitle">Ses Dosyası Yükle veya Sürükle Bırak (MP3, WAV, OGG, FLAC)</p>
        <p class="upload-sub" id="uploadSub">Şarkı 10 saniyelik pencerelere bölünür; Güncel (4c), Eski (old/20c) ve Deneysel (try/20c) modellerle aynı anda analiz edilir.</p>
      </div>
    </div>
    <div class="upload-actions">
      <input type="file" id="fileInput" accept=".mp3,.wav,.ogg,.flac,audio/*" hidden>
      <button class="btn-primary" id="uploadBtn" onclick="document.getElementById('fileInput').click()">Dosya Seç</button>
    </div>
  </div>

  <div class="toolbar">
    <div class="model-group" id="modelButtons">
      <button class="model-btn active" data-model="CNN">2D CNN (Test F1: %91.3)</button>
      <button class="model-btn" data-model="LSTM">BiLSTM (Test F1: %87.7)</button>
      <button class="model-btn" data-model="RNN">BiRNN (Test F1: %87.1)</button>
      <button class="model-btn" data-model="VGGish" id="vggBtn">VGGish Referans (Val F1: %92.8)</button>
    </div>
    <div class="edition-group">
      <label for="editionSelect">Model Nesli:</label>
      <select id="editionSelect" class="edition-select">
        <option value="current">★ Güncel 4 Odak Sınıf (Normalize + pos_weight)</option>
        <option value="old">Eski 1. Nesil 20 Sınıf (old/ · Ham dB)</option>
        <option value="try">Deneysel 20 Sınıf (try/ · Yeni Mimari Maskeli)</option>
      </select>
    </div>
  </div>

  <div class="clip-tabs" id="clipTabs"></div>

  <div class="stage">
    <div class="stage-top">
      <div class="song-meta">
        <div class="wave-icon">ılı</div>
        <div>
          <h2 class="song-title" id="songTitle">-</h2>
          <p class="song-sub" id="songSub">-</p>
        </div>
      </div>
      <div class="metric-pill" id="modelSummary">Seçili model: <b>openMicCnn4cBest.pt</b></div>
    </div>

    <audio id="audioPlayer" controls preload="metadata"></audio>
    <div class="waveform" id="waveform" title="Tıkla veya fareyle sürükleyerek istediğin zaman aralığını seç"></div>

    <div class="range-bar">
      <div class="range-controls">
        <span><b>Dinleme & Analiz Aralığı:</b></span>
        <label>Başlangıç (sn) <input type="number" id="rangeStart" min="0" step="0.5" value="0"></label>
        <label>Bitiş (sn) <input type="number" id="rangeEnd" min="0.5" step="0.5" value="10"></label>
        <button class="btn-secondary" id="applyRangeBtn">Aralığı Seç & Dinle</button>
        <button class="btn-secondary" id="resetRangeBtn">Kaydın Tamamı</button>
      </div>
      <span id="rangeScopeText" style="color:var(--muted)">Kaydın tamamı · 75. yüzdelik skor</span>
    </div>

    <div class="section-title">
      <div>Tespit edilen ses kaynakları</div>
      <span id="thresholdNote">Karar eşikleri doğrulama kümesinde kalibre edilmiştir</span>
    </div>
    <div id="barsContainer"></div>

    <details class="drawer" open>
      <summary><span>Tüm Modellerin Karşılaştırma Tablosu (Güncel 4 Sınıf vs. Eski 1. Nesil 20 Sınıf)</span></summary>
      <div class="drawer-body">
        <div style="overflow-x:auto">
          <table class="compare-table">
            <thead>
              <tr id="compareHeader"></tr>
            </thead>
            <tbody id="compareBody"></tbody>
          </table>
        </div>
      </div>
    </details>

    <details class="drawer" id="timelineDrawer">
      <summary><span>10 Saniyelik Pencere Zaman Çizelgesi (Satıra tıklayarak o pencereyi dinle)</span></summary>
      <div class="drawer-body" id="timelineContent" style="padding-top:0.6rem"></div>
    </details>

    <details class="drawer" id="otherDrawer">
      <summary><span>20 Sınıflı Modellerin Diğer 16 Enstrüman Tahminleri (Eski vs. Yeni Mimari 20 Sınıf)</span></summary>
      <div class="drawer-body">
        <p style="font-size:0.8rem;color:var(--muted);margin:0.6rem 0">Eski 1. nesil model (ham dB) çoğu kesitte çok sayıda yanlış pozitif üretirken, yeni mimariyle eğitilen 20 sınıflı model (`try/`) diğer 16 enstrümanı da dengeli eşiklerle ayırt eder.</p>
        <div class="other-grid" id="otherGrid"></div>
      </div>
    </details>

    <details class="drawer">
      <summary><span>Mimari ve Eğitim Süreci Bilgi Kartı (4 Eğitim Kategorisi Özeti)</span></summary>
      <div class="drawer-body">
        <table class="compare-table" style="margin-top:0.75rem">
          <thead>
            <tr>
              <th>Eğitim Kategorisi</th>
              <th>Etiket ve Kayıp Kuralı</th>
              <th>CNN Test F1 (4 Sınıf)</th>
              <th>LSTM Test F1</th>
              <th>RNN Test F1</th>
              <th>Temel Bulgu</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>★ Güncel 4 Odak Sınıf (Ana Model)</td>
              <td>Y_mask Maskeli + (x−μ)/σ + pos_weight</td>
              <td style="color:#3dd68c;font-weight:700">0.9133 (mAP 0.967)</td>
              <td style="color:#3dd68c;font-weight:700">0.8772</td>
              <td style="color:#3dd68c;font-weight:700">0.8706</td>
              <td>En yüksek F1 ve gerçek şarkılarda en dengeli karar</td>
            </tr>
            <tr>
              <td>Deneysel 20 Sınıf (try/ · Yeni Mimari)</td>
              <td>Y_mask Maskeli + (x−μ)/σ + pos_weight (12.006 kesit)</td>
              <td style="color:#3dd68c;font-weight:700">0.9141 (20c: 0.744)</td>
              <td>0.8610 (20c: 0.691)</td>
              <td>0.8521 (20c: 0.684)</td>
              <td>12.006 kesitin tamamını kullanır; CNN'de 0.9141 F1 sağlar</td>
            </tr>
            <tr>
              <td>Eski 1. Nesil 20 Sınıf (old/ · Baseline)</td>
              <td>Y_mask Maskeli · Ham dB (Normalizasyonsuz)</td>
              <td>0.8981 (20c: 0.706)</td>
              <td>0.8725 (20c: 0.680)</td>
              <td>0.8691 (20c: 0.674)</td>
              <td>Normalizasyon ve pos_weight yok; yüksek yanlış alarm (FP)</td>
            </tr>
            <tr>
              <td>Bilinmeyen = Yok (0) Deneyi (Ablasyon)</td>
              <td>Etiketsiz = 0 · pos_weight=17.5 · Eşik=0.75</td>
              <td>0.8548 – 0.8714</td>
              <td>0.7151 – 0.7584</td>
              <td>0.7580 – 0.7918</td>
              <td>Yanlış alarmları sıfırlar ama gerçek gitarların %30'unu kaçırır</td>
            </tr>
          </tbody>
        </table>
      </div>
    </details>
  </div>
</div>

<script>
const PRESET_CLIPS = {json.dumps(items, ensure_ascii=False)};
const ORDER = {json.dumps(DISPLAY_ORDER)};
const OTHER_CLASSES = {json.dumps(other_classes)};
const LABELS = {json.dumps(LABELS_TR, ensure_ascii=False)};
const MODEL_INFO = {{
  current: {{
    CNN: "Güncel 4 Sınıf: <b>openMicCnn4cBest.pt</b> · Test F1: <b>0.9133</b> · mAP: <b>0.9671</b>",
    LSTM: "Güncel 4 Sınıf: <b>openMicLstm4cBest.pt</b> · Test F1: <b>0.8772</b> · mAP: <b>0.9278</b>",
    RNN: "Güncel 4 Sınıf: <b>openMicRnn4cBest.pt</b> · Test F1: <b>0.8706</b> · mAP: <b>0.9306</b>",
    VGGish: "Referans: <b>vggishFourSources.npz</b> · Doğrulama F1: <b>0.9284</b>"
  }},
  old: {{
    CNN: "Eski 1. Nesil (20 Sınıf): <b>old/openMicCnnFull01Best.pt</b> · 20c Test F1: <b>0.7060</b>",
    LSTM: "Eski 1. Nesil (20 Sınıf): <b>old/openMicLstmFull03Best.pt</b> · 20c Test F1: <b>0.6796</b>",
    RNN: "Eski 1. Nesil (20 Sınıf): <b>old/openMicRnnFull01Best.pt</b> · 20c Test F1: <b>0.6735</b>"
  }},
  try: {{
    CNN: "Yeni Mimari 20 Sınıf: <b>try/openMicCnn20cMaskedBest.pt</b> · 4c F1: <b>0.9141</b> · 20c F1: <b>0.7437</b>",
    LSTM: "Yeni Mimari 20 Sınıf: <b>try/openMicLstm20cMaskedBest.pt</b> · 4c F1: <b>0.8610</b> · 20c F1: <b>0.6905</b>",
    RNN: "Yeni Mimari 20 Sınıf: <b>try/openMicRnn20cMaskedBest.pt</b> · 4c F1: <b>0.8521</b> · 20c F1: <b>0.6835</b>"
  }}
}};

let allClips = [...PRESET_CLIPS];
let activeClipIndex = 0;
let activeModel = "CNN";
let activeEdition = "current";
let rangeStart = 0;
let rangeEnd = 10;
let isFullRange = true;
let stopAtTime = null;

const tabsEl = document.getElementById("clipTabs");
const playerEl = document.getElementById("audioPlayer");
const waveEl = document.getElementById("waveform");
const barsEl = document.getElementById("barsContainer");
const compareEl = document.getElementById("compareBody");
const compareHeaderEl = document.getElementById("compareHeader");
const vggBtnEl = document.getElementById("vggBtn");
const editionSelectEl = document.getElementById("editionSelect");
const timelineContentEl = document.getElementById("timelineContent");
const otherGridEl = document.getElementById("otherGrid");
const rangeStartEl = document.getElementById("rangeStart");
const rangeEndEl = document.getElementById("rangeEnd");
const rangeScopeTextEl = document.getElementById("rangeScopeText");

function formatDuration(sec) {{
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return `${{String(m).padStart(2, "0")}}:${{String(s).padStart(2, "0")}}`;
}}

async function checkServer() {{
  try {{
    const res = await fetch("http://127.0.0.1:8000/api/health");
    if (res.ok) {{
      const badge = document.getElementById("serverBadge");
      badge.classList.add("online");
      document.getElementById("serverText").textContent = "Canlı Tahmin Sunucusu Aktif";
    }}
  }} catch (e) {{}}
}}

function getEditionData(clip, edition) {{
  if (edition === "old" && clip.oldPredictions && Object.keys(clip.oldPredictions).length) {{
    return {{ predictions: clip.oldPredictions, timelines: clip.oldTimelines }};
  }}
  if (edition === "try" && clip.tryPredictions && Object.keys(clip.tryPredictions).length) {{
    return {{ predictions: clip.tryPredictions, timelines: clip.tryTimelines }};
  }}
  return {{ predictions: clip.predictions, timelines: clip.timelines }};
}}

function computeRangePrediction(clip, edition, arch, cls) {{
  const ed = getEditionData(clip, edition);
  const basePred = ed.predictions[arch]?.[cls];
  if (!basePred) return null;
  if (isFullRange || !ed.timelines || !ed.timelines[arch]) return basePred;
  const overlapping = ed.timelines[arch].filter(w => w.end > rangeStart && w.start < rangeEnd);
  if (!overlapping.length) return basePred;
  const scores = overlapping.map(w => w.scores[cls]).sort((a, b) => a - b);
  const rank = (scores.length - 1) * 0.75;
  const lo = Math.floor(rank), hi = Math.ceil(rank);
  const q75 = scores[lo] + (rank - lo) * (scores[hi] - scores[lo]);
  return {{
    percent: Math.round(q75 * 10) / 10,
    threshold: basePred.threshold,
    present: q75 >= basePred.threshold
  }};
}}

function renderTabs() {{
  tabsEl.innerHTML = allClips.map((clip, i) => `
    <button class="clip-tab ${{i === activeClipIndex ? 'active' : ''}}" onclick="selectClip(${{i}})">
      <span class="tag">${{clip.isUploaded ? '★ Yüklenen Dosya' : '#' + (i + 1) + ' · ' + clip.category}}</span>
      <span class="title">${{clip.isUploaded ? clip.file : clip.artist + ' — ' + clip.title}}</span>
      <span class="sub">${{clip.subtitle}}</span>
    </button>
  `).join("");
}}

function renderStage(reloadAudio = false) {{
  const clip = allClips[activeClipIndex];
  const dur = clip.durationSeconds || 10;
  const hasVgg = Boolean(clip.predictions.VGGish) && activeEdition === "current" && isFullRange;
  vggBtnEl.style.display = hasVgg ? "inline-block" : "none";
  if (!hasVgg && activeModel === "VGGish") {{
    activeModel = "CNN";
    document.querySelectorAll(".model-btn").forEach(b => b.classList.toggle("active", b.dataset.model === "CNN"));
  }}

  const titleText = clip.isUploaded
    ? clip.file
    : `${{clip.artist}} — ${{clip.title}} (${{clip.file}})`;
  const durText = formatDuration(dur);
  const subText = clip.isUploaded
    ? `${{durText}} · Analiz tamamlandı (${{clip.windowsAnalyzed}} pencere)`
    : `${{durText}} · Analiz tamamlandı · ${{clip.subtitle}}`;

  document.getElementById("songTitle").textContent = titleText;
  document.getElementById("songSub").textContent = subText;
  document.getElementById("modelSummary").innerHTML = (MODEL_INFO[activeEdition] && MODEL_INFO[activeEdition][activeModel]) || MODEL_INFO.current.CNN;

  if (reloadAudio) {{
    if (clip.blobUrl) {{
      playerEl.src = clip.blobUrl;
    }} else if (location.protocol.startsWith("http")) {{
      playerEl.src = clip.audioServer;
    }} else {{
      playerEl.src = clip.audioRelative;
    }}
  }}

  waveEl.innerHTML = clip.bars.map((h, idx) => {{
    const barSec = (idx / clip.bars.length) * dur;
    const inRange = isFullRange || (barSec >= rangeStart && barSec <= rangeEnd);
    return `<div class="wave-bar ${{inRange ? 'in-range' : ''}}" style="height:${{Math.round(h * 100)}}%"></div>`;
  }}).join("");

  const edTimelines = getEditionData(clip, activeEdition).timelines?.[activeModel] || [];
  const winCount = isFullRange
    ? (clip.windowsAnalyzed || 1)
    : edTimelines.filter(w => w.end > rangeStart && w.start < rangeEnd).length;
  rangeScopeTextEl.textContent = isFullRange
    ? `Kaydın tamamı (00:00 – ${{durText}}) · ${{clip.windowsAnalyzed || 1}} pencere · 75. yüzdelik`
    : `Seçili aralık (${{formatDuration(rangeStart)}} – ${{formatDuration(rangeEnd)}}) · ${{winCount}} pencere · 75. yüzdelik`;

  barsEl.innerHTML = ORDER.map(cls => {{
    const p = computeRangePrediction(clip, activeEdition, activeModel, cls);
    const clsState = p.present ? "present" : "absent";
    const icon = p.present ? "✓" : "−";
    const truthCell = clip.truth
      ? `<div class="truth-badge truth-${{clip.truth[cls]}}">Gerçek: ${{clip.truth[cls]}}</div>`
      : `<div class="truth-badge truth-${{p.present ? 'VAR' : 'YOK'}}">Eşik: %${{Math.round(p.threshold)}}</div>`;
    return `
      <div class="source-row">
        <div class="source-name">${{LABELS[cls]}}</div>
        <div class="bar-track">
          <div class="bar-fill ${{clsState}}" style="width: ${{Math.max(2, p.percent)}}%"></div>
        </div>
        <div class="source-pct">%${{Math.round(p.percent)}}</div>
        <div><span class="status-icon ${{clsState}}" title="Karar eşiği: %${{p.threshold}}">${{icon}}</span></div>
        ${{truthCell}}
      </div>
    `;
  }}).join("");

  // Full Comparison Table (Current 4c vs Old 20c vs Try 20c)
  const hasOld = Boolean(clip.oldPredictions && clip.oldPredictions.CNN);
  const hasTry = Boolean(clip.tryPredictions && clip.tryPredictions.CNN);
  compareHeaderEl.innerHTML = `
    <th>Kaynak</th>
    ${{clip.truth ? '<th>Gerçek</th>' : ''}}
    <th>CNN (Güncel 4c)</th>
    ${{hasOld ? '<th>CNN (Eski 20c)</th>' : ''}}
    ${{hasTry ? '<th>CNN (Yeni 20c)</th>' : ''}}
    <th>LSTM (Güncel 4c)</th>
    ${{hasOld ? '<th>LSTM (Eski 20c)</th>' : ''}}
    <th>RNN (Güncel 4c)</th>
    ${{hasOld ? '<th>RNN (Eski 20c)</th>' : ''}}
  `;

  compareEl.innerHTML = ORDER.map(cls => {{
    const truthTd = clip.truth
      ? `<td><span class="truth-badge truth-${{clip.truth[cls]}}">${{clip.truth[cls]}}</span></td>`
      : "";
    const cols = [
      ["current", "CNN"],
      ...(hasOld ? [["old", "CNN"]] : []),
      ...(hasTry ? [["try", "CNN"]] : []),
      ["current", "LSTM"],
      ...(hasOld ? [["old", "LSTM"]] : []),
      ["current", "RNN"],
      ...(hasOld ? [["old", "RNN"]] : []),
    ];
    const cells = cols.map(([ed, m]) => {{
      const p = computeRangePrediction(clip, ed, m, cls);
      if (!p) return "<td>—</td>";
      const color = p.present ? "#3dd68c" : "#8b949e";
      const isSelected = ed === activeEdition && m === activeModel;
      return `<td style="color:${{color}}; font-weight:${{isSelected ? '700' : '400'}}">%${{p.percent.toFixed(1)}} (${{p.present ? 'Var' : 'Yok'}})</td>`;
    }}).join("");
    return `<tr><td>${{LABELS[cls]}}</td>${{truthTd}}${{cells}}</tr>`;
  }}).join("");

  // Timeline Drawer
  const timelineArch = activeModel === "VGGish" ? "CNN" : activeModel;
  const activeTimelines = getEditionData(clip, activeEdition).timelines?.[timelineArch] || [];
  if (activeTimelines.length) {{
    timelineContentEl.innerHTML = activeTimelines.map(w => {{
      const inSel = !isFullRange && w.end > rangeStart && w.start < rangeEnd;
      const badges = ORDER.map(cls => {{
        const val = w.scores[cls];
        const th = getEditionData(clip, activeEdition).predictions[timelineArch][cls].threshold;
        const hi = val >= th;
        return `<span style="display:inline-block;margin-left:0.65rem;color:${{hi ? '#3dd68c' : '#8b949e'}}">${{LABELS[cls]}}: <b>%${{Math.round(val)}}</b></span>`;
      }}).join("");
      return `<div class="win-row ${{inSel ? 'active' : ''}}" onclick="setAndPlayRange(${{w.start}}, ${{w.end}})">
        <span><b>▶ ${{formatDuration(w.start)}} – ${{formatDuration(w.end)}}</b></span>
        <div>${{badges}}</div>
      </div>`;
    }}).join("");
  }} else {{
    timelineContentEl.innerHTML = `<p style="font-size:0.82rem;color:var(--muted)">Tek pencerelik (10 sn) kayıt.</p>`;
  }}

  // Other 16 instruments grid (from try/ or old/ depending on selection)
  const edFor20 = activeEdition === "old" ? "old" : "try";
  const archFor20 = activeModel === "VGGish" ? "CNN" : activeModel;
  otherGridEl.innerHTML = OTHER_CLASSES.map(cls => {{
    const pTry = computeRangePrediction(clip, "try", archFor20, cls);
    const pOld = computeRangePrediction(clip, "old", archFor20, cls);
    const pActive = edFor20 === "old" ? pOld : pTry;
    if (!pActive) return "";
    const oldTag = pOld ? `<small style="color:var(--muted);display:block;font-size:0.71rem">Eski: %${{Math.round(pOld.percent)}} (${{pOld.present ? 'Var' : 'Yok'}})</small>` : "";
    return `<div class="other-chip ${{pActive.present ? 'pos' : ''}}">
      <div>
        <b>${{LABELS[cls] || cls}}</b>
        ${{oldTag}}
      </div>
      <div style="text-align:right">
        <span style="color:${{pActive.present ? '#3dd68c' : '#8b949e'}};font-weight:700">%${{Math.round(pActive.percent)}}</span>
        <small style="display:block;font-size:0.7rem;color:var(--muted)">Yeni 20c: ${{pActive.present ? 'Var' : 'Yok'}}</small>
      </div>
    </div>`;
  }}).join("");
}}

function setAndPlayRange(start, end, play = true) {{
  const clip = allClips[activeClipIndex];
  const dur = clip.durationSeconds || 10;
  rangeStart = Math.max(0, Math.min(start, dur - 0.5));
  rangeEnd = Math.max(rangeStart + 0.5, Math.min(end, dur));
  isFullRange = (rangeStart === 0 && Math.abs(rangeEnd - dur) < 0.2);
  rangeStartEl.value = rangeStart;
  rangeEndEl.value = rangeEnd;
  renderStage(false);
  if (play) {{
    playerEl.currentTime = rangeStart;
    stopAtTime = isFullRange ? null : rangeEnd;
    playerEl.play().catch(() => {{ stopAtTime = null; }});
  }}
}}

function resetFullRange() {{
  const clip = allClips[activeClipIndex];
  const dur = clip.durationSeconds || 10;
  rangeStart = 0;
  rangeEnd = dur;
  isFullRange = true;
  stopAtTime = null;
  rangeStartEl.value = 0;
  rangeEndEl.value = dur;
  renderStage(false);
}}

function selectClip(index) {{
  activeClipIndex = index;
  const clip = allClips[activeClipIndex];
  const dur = clip.durationSeconds || 10;
  rangeStart = 0;
  rangeEnd = dur;
  isFullRange = true;
  stopAtTime = null;
  rangeStartEl.value = 0;
  rangeEndEl.value = dur;
  renderTabs();
  renderStage(true);
}}

async function handleFileUpload(file) {{
  if (!file) return;
  const titleEl = document.getElementById("uploadTitle");
  const subEl = document.getElementById("uploadSub");
  titleEl.textContent = `Analiz ediliyor: ${{file.name}}...`;
  subEl.textContent = "Log-Mel spektrogramı çıkarılıyor; Güncel (4c), Eski (20c) ve Yeni (20c) modeller çalıştırılıyor...";
  try {{
    const endpoint = location.protocol.startsWith("http")
      ? "/api/predict"
      : "http://127.0.0.1:8000/api/predict";
    const res = await fetch(endpoint, {{
      method: "POST",
      headers: {{
        "Content-Type": "application/octet-stream",
        "X-File-Name": encodeURIComponent(file.name)
      }},
      body: file
    }});
    const data = await res.json();
    if (!res.ok || data.error) {{
      throw new Error(data.error || "Sunucu hatası");
    }}
    const blobUrl = URL.createObjectURL(file);
    const detected = ORDER
      .filter(c => data.predictions.CNN[c].present)
      .map(c => LABELS[c]);
    const newClip = {{
      isUploaded: true,
      file: data.file,
      category: "Kullanıcı Kaydı",
      subtitle: detected.length ? `Tespit: ${{detected.join(", ")}}` : "Belirgin hedef kaynak yok",
      durationSeconds: data.durationSeconds,
      windowsAnalyzed: data.windowsAnalyzed,
      bars: data.bars,
      predictions: data.predictions,
      timelines: data.timelines,
      oldPredictions: data.oldPredictions,
      oldTimelines: data.oldTimelines,
      tryPredictions: data.tryPredictions,
      tryTimelines: data.tryTimelines,
      blobUrl: blobUrl,
      truth: null
    }};
    allClips.unshift(newClip);
    selectClip(0);
    titleEl.textContent = `Analiz tamamlandı: ${{file.name}}`;
    subEl.textContent = `${{formatDuration(data.durationSeconds)}} uzunluğundaki kayıt ${{data.windowsAnalyzed}} pencere ile analiz edildi.`;
  }} catch (err) {{
    titleEl.textContent = "Tahmin sunucusuna bağlanılamadı!";
    subEl.textContent = "Dosya yükleme için terminalde 'python -m web.serveApp' komutunun açık olduğundan emin ol. (" + err.message + ")";
  }}
}}

document.getElementById("fileInput").addEventListener("change", e => {{
  if (e.target.files.length) handleFileUpload(e.target.files[0]);
}});

const dropZone = document.getElementById("dropZone");
dropZone.addEventListener("dragover", e => {{
  e.preventDefault();
  dropZone.classList.add("dragover");
}});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", e => {{
  e.preventDefault();
  dropZone.classList.remove("dragover");
  if (e.dataTransfer.files.length) handleFileUpload(e.dataTransfer.files[0]);
}});

document.querySelectorAll(".model-btn").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".model-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activeModel = btn.dataset.model;
    renderStage(false);
  }});
}});

editionSelectEl.addEventListener("change", () => {{
  activeEdition = editionSelectEl.value;
  renderStage(false);
}});

document.getElementById("applyRangeBtn").addEventListener("click", () => {{
  const s = parseFloat(rangeStartEl.value) || 0;
  const e = parseFloat(rangeEndEl.value) || 10;
  if (e > s) setAndPlayRange(s, e, true);
}});

document.getElementById("resetRangeBtn").addEventListener("click", resetFullRange);

// Drag or click on waveform to select time range
let dragStartSec = null;
waveEl.addEventListener("pointerdown", e => {{
  const clip = allClips[activeClipIndex];
  const dur = clip.durationSeconds || 10;
  const rect = waveEl.getBoundingClientRect();
  const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  dragStartSec = Math.round(ratio * dur * 2) / 2;
  waveEl.setPointerCapture(e.pointerId);
}});

waveEl.addEventListener("pointerup", e => {{
  if (dragStartSec === null) return;
  const clip = allClips[activeClipIndex];
  const dur = clip.durationSeconds || 10;
  const rect = waveEl.getBoundingClientRect();
  const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  const dragEndSec = Math.round(ratio * dur * 2) / 2;
  const s = Math.min(dragStartSec, dragEndSec);
  const end = Math.max(dragStartSec, dragEndSec);
  dragStartSec = null;
  if (end - s >= 1.5) {{
    setAndPlayRange(s, end, true);
  }} else {{
    playerEl.currentTime = ratio * dur;
  }}
}});

playerEl.addEventListener("timeupdate", () => {{
  if (stopAtTime !== null && playerEl.currentTime >= stopAtTime) {{
    playerEl.pause();
    stopAtTime = null;
  }}
  const dur = playerEl.duration || (allClips[activeClipIndex].durationSeconds || 10);
  const ratio = dur ? playerEl.currentTime / dur : 0;
  const bars = waveEl.querySelectorAll(".wave-bar");
  const activeCount = Math.floor(ratio * bars.length);
  bars.forEach((b, idx) => b.classList.toggle("played", idx <= activeCount && ratio > 0));
}});

checkServer();
selectClip(0);
</script>
</body>
</html>
"""
    web_dir = ROOT / "web"
    web_dir.mkdir(exist_ok=True)
    out_path = web_dir / "index.html"
    out_path.write_text(html, encoding="utf8")
    print(f"Saved enriched web application to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
