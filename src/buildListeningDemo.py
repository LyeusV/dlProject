"""Build an interactive HTML listening demo with real official test clips and live model comparisons."""
import base64
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.special import expit

from audioFeatures import TARGET_CLASSES, log_mel
from compareRepresentations import summary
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

LABELS_TR = {
    "guitar": "Gitar",
    "piano": "Piyano",
    "voice": "Vokal",
    "violin": "Keman",
}
DISPLAY_ORDER = ["guitar", "piano", "voice", "violin"]


def waveform_bars(path, count=72):
    samples, _ = sf.read(path, dtype="float32", always_2d=True)
    mono = np.abs(samples.mean(axis=1))
    chunks = np.array_split(mono, count)
    peaks = np.array([float(np.sqrt(np.mean(c ** 2))) if len(c) else 0.0 for c in chunks])
    if peaks.max() > 1e-6:
        peaks = peaks / peaks.max()
    return [round(max(0.12, min(1.0, float(v))), 3) for v in peaks]


def main():
    mapping = json.loads((DATA / "class-map.json").read_text())
    cols = [mapping[c] for c in TARGET_CLASSES]
    test_set = set((DATA / "partitions/split01_test.csv").read_text().splitlines())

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

    lock = json.loads((ROOT / "docs/validationThresholds.json").read_text())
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
        b64_audio = base64.b64encode(ogg_path.read_bytes()).decode("ascii")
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
                audio=f"data:audio/ogg;base64,{b64_audio}",
                bars=waveform_bars(ogg_path),
                truth=truth,
                predictions=preds,
            )
        )

    html = f"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Enstrüman ve Vokal Tespiti · Resmî Test Dinleme Paneli</title>
<style>
  :root {{
    --bg: #0f1318;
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
    padding: 2rem 1rem 4rem;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, system-ui, sans-serif;
    line-height: 1.5;
  }}
  .container {{
    max-width: 960px;
    margin: 0 auto;
  }}
  header {{
    margin-bottom: 1.5rem;
  }}
  h1 {{
    font-size: 1.55rem;
    margin: 0 0 0.35rem;
    font-weight: 650;
  }}
  .lead {{
    color: var(--muted);
    margin: 0;
    font-size: 0.95rem;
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
    padding: 0.85rem 1.1rem;
    margin-bottom: 1.25rem;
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
    padding: 0.45rem 0.85rem;
    font-size: 0.88rem;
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
    grid-template-columns: repeat(auto-fill, minmax(215px, 1fr));
    gap: 0.6rem;
    margin-bottom: 1.25rem;
  }}
  .clip-tab {{
    text-align: left;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 0.7rem 0.85rem;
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
    font-size: 0.73rem;
    font-weight: 600;
    color: #8ab4f8;
    margin-bottom: 0.2rem;
  }}
  .clip-tab .title {{
    display: block;
    font-size: 0.88rem;
    font-weight: 600;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .clip-tab .sub {{
    display: block;
    font-size: 0.75rem;
    color: var(--muted);
    margin-top: 0.15rem;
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
    margin-bottom: 1rem;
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
    margin: 0.4rem 0 0.8rem;
    border-radius: 8px;
  }}
  .waveform {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 4px;
    height: 92px;
    padding: 0.75rem 0.5rem;
    margin: 0.4rem 0 1.4rem;
    background: rgba(15, 19, 24, 0.55);
    border-radius: 12px;
    border: 1px solid rgba(255, 255, 255, 0.04);
  }}
  .wave-bar {{
    flex: 1;
    background: var(--blue);
    border-radius: 99px;
    min-height: 8px;
    opacity: 0.72;
    transition: opacity 0.15s ease, transform 0.15s ease, background 0.15s ease;
  }}
  .wave-bar.played {{
    opacity: 1;
    background: #6ea2f5;
  }}
  .section-title {{
    font-size: 1.02rem;
    font-weight: 650;
    margin: 0 0 1rem;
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
    grid-template-columns: 90px 1fr 64px 28px 115px;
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
    position: relative;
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
    margin-top: 1.4rem;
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
  @media (max-width: 640px) {{
    .source-row {{
      grid-template-columns: 74px 1fr 52px 24px 92px;
      gap: 0.5rem;
    }}
  }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>Çoklu Müzik Enstrümanı ve Vokal Tespiti · Test Paneli</h1>
    <p class="lead">OpenMIC-2018 resmî test kümesinden seçilen gerçek 10 saniyelik kesitler. Yukarıdan modeli (<b>2D CNN</b>, <b>LSTM</b>, <b>RNN</b> veya referans <b>VGGish</b>) ve test kesitini seçerek tahmin oranlarını gerçek etiketlerle karşılaştırabilirsin.</p>
  </header>

  <div class="toolbar">
    <div class="model-group" id="modelButtons">
      <button class="model-btn active" data-model="CNN">2D CNN (Test F1: %91.3)</button>
      <button class="model-btn" data-model="LSTM">BiLSTM (Test F1: %87.7)</button>
      <button class="model-btn" data-model="RNN">BiRNN (Test F1: %87.1)</button>
      <button class="model-btn" data-model="VGGish">VGGish Referans (Val F1: %92.8)</button>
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
    <div class="waveform" id="waveform"></div>

    <div class="section-title">
      <div>Tespit edilen ses kaynakları</div>
      <span id="thresholdNote">Karar eşiği doğrulama kümesinde kalibre edilmiştir</span>
    </div>
    <div id="barsContainer"></div>

    <table class="compare-table">
      <thead>
        <tr>
          <th>Kaynak</th>
          <th>Gerçek Etiket (OpenMIC)</th>
          <th>2D CNN</th>
          <th>BiLSTM</th>
          <th>BiRNN</th>
          <th>VGGish</th>
        </tr>
      </thead>
      <tbody id="compareBody"></tbody>
    </table>
  </div>
</div>

<script>
const CLIPS = {json.dumps(items, ensure_ascii=False)};
const ORDER = {json.dumps(DISPLAY_ORDER)};
const LABELS = {json.dumps(LABELS_TR, ensure_ascii=False)};
const MODEL_INFO = {{
  CNN: "Seçili model: <b>openMicCnn4cBest.pt</b> · Test Macro F1: <b>0.9133</b> · mAP: <b>0.9671</b> · AUC: <b>0.9489</b>",
  LSTM: "Seçili model: <b>openMicLstm4cBest.pt</b> · Test Macro F1: <b>0.8772</b> · mAP: <b>0.9278</b> · AUC: <b>0.9004</b>",
  RNN: "Seçili model: <b>openMicRnn4cBest.pt</b> · Test Macro F1: <b>0.8706</b> · mAP: <b>0.9306</b> · AUC: <b>0.8987</b>",
  VGGish: "Seçili model: <b>vggishFourSources.npz</b> · Doğrulama Macro F1: <b>0.9284</b> · Önceden eğitilmiş AudioSet referansı"
}};

let activeClipIndex = 0;
let activeModel = "CNN";

const tabsEl = document.getElementById("clipTabs");
const playerEl = document.getElementById("audioPlayer");
const waveEl = document.getElementById("waveform");
const barsEl = document.getElementById("barsContainer");
const compareEl = document.getElementById("compareBody");

function renderTabs() {{
  tabsEl.innerHTML = CLIPS.map((clip, i) => `
    <button class="clip-tab ${{i === activeClipIndex ? 'active' : ''}}" onclick="selectClip(${{i}})">
      <span class="tag">#${{i + 1}} · ${{clip.category}}</span>
      <span class="title">${{clip.artist}} — ${{clip.title}}</span>
      <span class="sub">${{clip.subtitle}}</span>
    </button>
  `).join("");
}}

function renderStage(reloadAudio = false) {{
  const clip = CLIPS[activeClipIndex];
  document.getElementById("songTitle").textContent = `${{clip.artist}} — ${{clip.title}} (${{clip.key}}.ogg)`;
  document.getElementById("songSub").textContent = `00:10 · Resmî test kesiti (${{clip.category}}) · ${{clip.subtitle}}`;
  document.getElementById("modelSummary").innerHTML = MODEL_INFO[activeModel];

  if (reloadAudio) {{
    playerEl.src = clip.audio;
  }}

  waveEl.innerHTML = clip.bars.map(h => `<div class="wave-bar" style="height:${{Math.round(h * 100)}}%"></div>`).join("");

  const modelPreds = clip.predictions[activeModel];
  barsEl.innerHTML = ORDER.map(cls => {{
    const p = modelPreds[cls];
    const t = clip.truth[cls];
    const clsState = p.present ? "present" : "absent";
    const icon = p.present ? "✓" : "−";
    return `
      <div class="source-row">
        <div class="source-name">${{LABELS[cls]}}</div>
        <div class="bar-track">
          <div class="bar-fill ${{clsState}}" style="width: ${{Math.max(2, p.percent)}}%"></div>
        </div>
        <div class="source-pct">%${{Math.round(p.percent)}}</div>
        <div><span class="status-icon ${{clsState}}" title="Eşik: %${{p.threshold}}">${{icon}}</span></div>
        <div class="truth-badge truth-${{t}}">Gerçek: ${{t}}</div>
      </div>
    `;
  }}).join("");

  compareEl.innerHTML = ORDER.map(cls => {{
    const t = clip.truth[cls];
    const cells = ["CNN", "LSTM", "RNN", "VGGish"].map(m => {{
      const p = clip.predictions[m][cls];
      const color = p.present ? "#3dd68c" : "#8b949e";
      return `<td style="color:${{color}}; font-weight:${{m === activeModel ? '700' : '400'}}">%${{p.percent.toFixed(1)}} (${{p.present ? 'Var' : 'Yok'}})</td>`;
    }}).join("");
    return `
      <tr>
        <td>${{LABELS[cls]}}</td>
        <td><span class="truth-badge truth-${{t}}">${{t}}</span></td>
        ${{cells}}
      </tr>
    `;
  }}).join("");
}}

function selectClip(index) {{
  activeClipIndex = index;
  renderTabs();
  renderStage(true);
}}

document.querySelectorAll(".model-btn").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".model-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activeModel = btn.dataset.model;
    renderStage(false);
  }});
}});

playerEl.addEventListener("timeupdate", () => {{
  const ratio = playerEl.duration ? playerEl.currentTime / playerEl.duration : 0;
  const bars = waveEl.querySelectorAll(".wave-bar");
  const activeCount = Math.floor(ratio * bars.length);
  bars.forEach((b, idx) => b.classList.toggle("played", idx <= activeCount && ratio > 0));
}});

renderTabs();
renderStage(true);
</script>
</body>
</html>
"""
    out_path = DATA.parent / "listeningDemo.html"
    out_path.write_text(html, encoding="utf8")
    print(f"Saved interactive demo to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
