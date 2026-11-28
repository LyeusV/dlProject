"""Generate the single-page HTML application (web/index.html) with file upload and official test clips."""
import csv
import json

import numpy as np
import soundfile as sf
import torch
from scipy.special import expit

from audioFeatures import TARGET_CLASSES, log_mel
from compareRepresentations import summary
from predictAudio import DISPLAY_ORDER, LABELS_TR, compute_waveform_bars
from prepareFeatures import audio_path
from trainLstm import DATA, ROOT, InstrumentCnn, InstrumentLstm, InstrumentRnn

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
    cols = [mapping[c] for c in TARGET_CLASSES]
    test_set = set((DATA / "partitions/split01_test.csv").read_text(encoding="utf8").splitlines())

    with np.load(DATA / "openmic-2018.npz", allow_pickle=True, encoding="latin1") as archive:
        lookup = {k: i for i, k in enumerate(archive["sample_key"])}
        y_true = archive["Y_true"][:, cols]
        y_mask = archive["Y_mask"][:, cols]
        vgg_x = archive["X"]

    meta = {}
    with (DATA / "openmic-2018-metadata.csv").open(encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            if row["sample_key"] in {k for k, _, _ in DEMO_CLIPS}:
                meta[row["sample_key"]] = row

    lock = json.loads((ROOT / "docs/validationThresholds.json").read_text(encoding="utf8"))
    models = {}
    for name, (run, constructor) in [
        ("CNN", ("openMicCnn4c", InstrumentCnn)),
        ("LSTM", ("openMicLstm4c", InstrumentLstm)),
        ("RNN", ("openMicRnn4c", InstrumentRnn)),
    ]:
        state = torch.load(ROOT / "models" / f"{run}Best.pt", map_location="cpu", weights_only=True)
        model = constructor(state["config"]["hidden"], len(TARGET_CLASSES))
        model.load_state_dict(state["model"])
        models[name] = model.eval()

    vgg_state = np.load(ROOT / "models/vggishFourSources.npz", allow_pickle=True)
    vgg_center, vgg_scale, vgg_weights = vgg_state["center"], vgg_state["scale"], vgg_state["weights"]

    items = []
    for key, category, subtitle in DEMO_CLIPS:
        if key not in test_set:
            raise ValueError(f"Demo clip {key} is not in official test split!")
        row = lookup[key]
        ogg_path = audio_path(key)
        samples, _ = sf.read(ogg_path, dtype="float32", always_2d=True)
        mono = samples.mean(axis=1)
        mel = log_mel(ogg_path)
        tensor = torch.from_numpy(mel).unsqueeze(0)

        preds = {}
        for name, model in models.items():
            with torch.inference_mode():
                probs = model(tensor).sigmoid()[0].numpy()
            thresholds = lock[name]["thresholds"]
            preds[name] = {
                TARGET_CLASSES[i]: dict(
                    percent=round(float(probs[i] * 100), 1),
                    threshold=round(float(thresholds[i] * 100), 1),
                    present=bool(probs[i] >= thresholds[i]),
                )
                for i in range(len(TARGET_CLASSES))
            }

        vgg_feat = (summary(vgg_x[row : row + 1]) - vgg_center) / vgg_scale
        vgg_probs = expit(vgg_feat @ vgg_weights[:, :-1].T + vgg_weights[:, -1])[0]
        preds["VGGish"] = {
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
                durationSeconds=10.0,
                windowsAnalyzed=1,
                audioServer=f"/audio/{key}.ogg",
                audioRelative=f"../dataset/openmic-2018/audio/{key[:3]}/{key}.ogg",
                bars=compute_waveform_bars(mono),
                truth=truth,
                predictions=preds,
            )
        )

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
    max-width: 980px;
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
    max-width: 680px;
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
  .upload-actions {{
    display: flex;
    align-items: center;
    gap: 0.65rem;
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
    font-size: 0.86rem;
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
  .metric-pill {{
    font-size: 0.82rem;
    color: var(--muted);
  }}
  .metric-pill b {{
    color: var(--text);
  }}
  .clip-tabs {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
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
  audio {{
    width: 100%;
    height: 38px;
    margin: 0.35rem 0 0.7rem;
    border-radius: 8px;
  }}
  .waveform {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 4px;
    height: 92px;
    padding: 0.75rem 0.5rem;
    margin: 0.35rem 0 1.35rem;
    background: rgba(13, 17, 23, 0.6);
    border-radius: 12px;
    border: 1px solid rgba(255, 255, 255, 0.04);
    cursor: pointer;
  }}
  .wave-bar {{
    flex: 1;
    background: var(--blue);
    border-radius: 99px;
    min-height: 8px;
    opacity: 0.7;
    transition: opacity 0.15s ease, background 0.15s ease;
  }}
  .wave-bar.played {{
    opacity: 1;
    background: #72a7fb;
  }}
  .section-title {{
    font-size: 1.02rem;
    font-weight: 650;
    margin: 0 0 0.9rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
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
    min-width: 108px;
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
    margin-top: 1.35rem;
    font-size: 0.85rem;
    background: var(--card-alt);
    border-radius: 12px;
    overflow: hidden;
  }}
  .compare-table th, .compare-table td {{
    padding: 0.6rem 0.85rem;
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
    background: rgba(0, 0, 0, 0.2);
  }}
  .compare-table tr:last-child td {{
    border-bottom: none;
  }}
  .timeline-box {{
    margin-top: 1.25rem;
    background: var(--card-alt);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.9rem 1rem;
    display: none;
  }}
  .timeline-box h3 {{
    margin: 0 0 0.6rem;
    font-size: 0.9rem;
    color: var(--muted);
  }}
  @media (max-width: 640px) {{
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
      <p class="lead">İster bilgisayarından bir <b>MP3 / WAV / OGG</b> şarkı yükle, ister aşağıdaki <b>resmî OpenMIC test kesitlerinden</b> birine tıklayarak <b>2D CNN, BiLSTM ve BiRNN</b> modellerini canlı karşılaştır.</p>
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
        <p class="upload-sub" id="uploadSub">Şarkı 10 saniyelik pencerelere bölünür ve CNN, LSTM, RNN modelleriyle aynı anda analiz edilir.</p>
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
    <div class="metric-pill" id="modelSummary">Seçili model: <b>openMicCnn4cBest.pt</b> · mAP: <b>0.9671</b> · AUC: <b>0.9489</b></div>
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
    </div>

    <audio id="audioPlayer" controls preload="metadata"></audio>
    <div class="waveform" id="waveform" title="Şarkı konumuna gitmek için tıkla"></div>

    <div class="section-title">
      <div>Tespit edilen ses kaynakları</div>
      <span id="thresholdNote">Karar eşikleri doğrulama kümesinde kalibre edilmiştir</span>
    </div>
    <div id="barsContainer"></div>

    <table class="compare-table">
      <thead>
        <tr id="compareHeader">
          <th>Kaynak</th>
          <th>Gerçek Etiket</th>
          <th>2D CNN</th>
          <th>BiLSTM</th>
          <th>BiRNN</th>
          <th>VGGish</th>
        </tr>
      </thead>
      <tbody id="compareBody"></tbody>
    </table>

    <div class="timeline-box" id="timelineBox">
      <h3>10 Saniyelik Pencere Zaman Çizelgesi (<span id="timelineModelName">CNN</span>)</h3>
      <div id="timelineContent"></div>
    </div>
  </div>
</div>

<script>
const PRESET_CLIPS = {json.dumps(items, ensure_ascii=False)};
const ORDER = {json.dumps(DISPLAY_ORDER)};
const LABELS = {json.dumps(LABELS_TR, ensure_ascii=False)};
const MODEL_INFO = {{
  CNN: "Seçili model: <b>openMicCnn4cBest.pt</b> · Test Macro F1: <b>0.9133</b> · mAP: <b>0.9671</b> · AUC: <b>0.9489</b>",
  LSTM: "Seçili model: <b>openMicLstm4cBest.pt</b> · Test Macro F1: <b>0.8772</b> · mAP: <b>0.9278</b> · AUC: <b>0.9004</b>",
  RNN: "Seçili model: <b>openMicRnn4cBest.pt</b> · Test Macro F1: <b>0.8706</b> · mAP: <b>0.9306</b> · AUC: <b>0.8987</b>",
  VGGish: "Seçili model: <b>vggishFourSources.npz</b> · Doğrulama Macro F1: <b>0.9284</b> · Önceden eğitilmiş AudioSet referansı"
}};

let allClips = [...PRESET_CLIPS];
let activeClipIndex = 0;
let activeModel = "CNN";
let serverOnline = false;

const tabsEl = document.getElementById("clipTabs");
const playerEl = document.getElementById("audioPlayer");
const waveEl = document.getElementById("waveform");
const barsEl = document.getElementById("barsContainer");
const compareEl = document.getElementById("compareBody");
const compareHeaderEl = document.getElementById("compareHeader");
const vggBtnEl = document.getElementById("vggBtn");
const timelineBoxEl = document.getElementById("timelineBox");
const timelineContentEl = document.getElementById("timelineContent");

function formatDuration(sec) {{
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return `${{String(m).padStart(2, "0")}}:${{String(s).padStart(2, "0")}}`;
}}

async function checkServer() {{
  try {{
    const res = await fetch("http://127.0.0.1:8000/api/health");
    if (res.ok) {{
      serverOnline = true;
      const badge = document.getElementById("serverBadge");
      badge.classList.add("online");
      document.getElementById("serverText").textContent = "Canlı Tahmin Sunucusu Aktif";
    }}
  }} catch (e) {{
    serverOnline = false;
  }}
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
  const hasVgg = Boolean(clip.predictions.VGGish);
  vggBtnEl.style.display = hasVgg ? "inline-block" : "none";
  if (!hasVgg && activeModel === "VGGish") {{
    activeModel = "CNN";
    document.querySelectorAll(".model-btn").forEach(b => b.classList.toggle("active", b.dataset.model === "CNN"));
  }}

  const titleText = clip.isUploaded
    ? clip.file
    : `${{clip.artist}} — ${{clip.title}} (${{clip.file}})`;
  const durText = formatDuration(clip.durationSeconds || 10);
  const subText = clip.isUploaded
    ? `${{durText}} · Analiz tamamlandı (${{clip.windowsAnalyzed}} kesit incelendi)`
    : `${{durText}} · Analiz tamamlandı · ${{clip.subtitle}}`;

  document.getElementById("songTitle").textContent = titleText;
  document.getElementById("songSub").textContent = subText;
  document.getElementById("modelSummary").innerHTML = MODEL_INFO[activeModel];

  if (reloadAudio) {{
    if (clip.blobUrl) {{
      playerEl.src = clip.blobUrl;
    }} else if (location.protocol.startsWith("http")) {{
      playerEl.src = clip.audioServer;
    }} else {{
      playerEl.src = clip.audioRelative;
    }}
  }}

  waveEl.innerHTML = clip.bars.map(h => `<div class="wave-bar" style="height:${{Math.round(h * 100)}}%"></div>`).join("");

  const modelPreds = clip.predictions[activeModel];
  barsEl.innerHTML = ORDER.map(cls => {{
    const p = modelPreds[cls];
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

  const modelCols = hasVgg ? ["CNN", "LSTM", "RNN", "VGGish"] : ["CNN", "LSTM", "RNN"];
  compareHeaderEl.innerHTML = `
    <th>Kaynak</th>
    ${{clip.truth ? '<th>Gerçek Etiket</th>' : ''}}
    <th>2D CNN</th>
    <th>BiLSTM</th>
    <th>BiRNN</th>
    ${{hasVgg ? '<th>VGGish</th>' : ''}}
  `;
  compareEl.innerHTML = ORDER.map(cls => {{
    const truthTd = clip.truth
      ? `<td><span class="truth-badge truth-${{clip.truth[cls]}}">${{clip.truth[cls]}}</span></td>`
      : "";
    const cells = modelCols.map(m => {{
      const p = clip.predictions[m][cls];
      const color = p.present ? "#3dd68c" : "#8b949e";
      return `<td style="color:${{color}}; font-weight:${{m === activeModel ? '700' : '400'}}">%${{p.percent.toFixed(1)}} (${{p.present ? 'Var' : 'Yok'}})</td>`;
    }}).join("");
    return `<tr><td>${{LABELS[cls]}}</td>${{truthTd}}${{cells}}</tr>`;
  }}).join("");

  if (clip.timelines && clip.timelines[activeModel] && clip.timelines[activeModel].length > 1) {{
    timelineBoxEl.style.display = "block";
    document.getElementById("timelineModelName").textContent = activeModel;
    const rows = clip.timelines[activeModel].map(w => {{
      const badges = ORDER.map(cls => {{
        const val = w.scores[cls];
        const th = clip.predictions[activeModel][cls].threshold;
        const hi = val >= th;
        return `<span style="display:inline-block;margin-left:0.5rem;color:${{hi ? '#3dd68c' : '#8b949e'}}">${{LABELS[cls]}}: <b>%${{Math.round(val)}}</b></span>`;
      }}).join("");
      return `<div style="padding:0.35rem 0;border-bottom:1px solid rgba(255,255,255,0.05);font-size:0.82rem;display:flex;justify-content:space-between;flex-wrap:wrap">
        <span style="color:var(--muted)">${{formatDuration(w.start)}} – ${{formatDuration(w.end)}}</span>
        <div>${{badges}}</div>
      </div>`;
    }}).join("");
    timelineContentEl.innerHTML = rows;
  }} else {{
    timelineBoxEl.style.display = "none";
  }}
}}

function selectClip(index) {{
  activeClipIndex = index;
  renderTabs();
  renderStage(true);
}}

async function handleFileUpload(file) {{
  if (!file) return;
  const titleEl = document.getElementById("uploadTitle");
  const subEl = document.getElementById("uploadSub");
  titleEl.textContent = `Analiz ediliyor: ${{file.name}}...`;
  subEl.textContent = "Log-Mel spektrogramı çıkarılıyor ve CNN, LSTM, RNN modelleri çalıştırılıyor...";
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
      blobUrl: blobUrl,
      truth: null
    }};
    allClips.unshift(newClip);
    activeClipIndex = 0;
    renderTabs();
    renderStage(true);
    titleEl.textContent = `Analiz tamamlandı: ${{file.name}}`;
    subEl.textContent = `${{formatDuration(data.durationSeconds)}} uzunluğundaki kayıt ${{data.windowsAnalyzed}} pencere ile analiz edildi. Yeni dosya yüklemek için tıkla.`;
  }} catch (err) {{
    titleEl.textContent = "Tahmin sunucusuna bağlanılamadı!";
    subEl.textContent = "Dosya yükleme için terminalde 'python src/serveApp.py' komutunun açık olduğundan emin ol. (" + err.message + ")";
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

waveEl.addEventListener("click", e => {{
  if (!playerEl.duration) return;
  const rect = waveEl.getBoundingClientRect();
  const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  playerEl.currentTime = ratio * playerEl.duration;
}});

playerEl.addEventListener("timeupdate", () => {{
  const ratio = playerEl.duration ? playerEl.currentTime / playerEl.duration : 0;
  const bars = waveEl.querySelectorAll(".wave-bar");
  const activeCount = Math.floor(ratio * bars.length);
  bars.forEach((b, idx) => b.classList.toggle("played", idx <= activeCount && ratio > 0));
}});

checkServer();
renderTabs();
renderStage(true);
</script>
</body>
</html>
"""
    web_dir = ROOT / "web"
    web_dir.mkdir(exist_ok=True)
    out_path = web_dir / "index.html"
    out_path.write_text(html, encoding="utf8")
    print(f"Saved web application to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
