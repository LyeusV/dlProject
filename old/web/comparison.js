"use strict";

const el = id => document.getElementById(id);
const shared = ["guitar", "piano", "violin", "voice"];
const labels = {
  accordion: "Akordeon", banjo: "Banjo", bass: "Bas", cello: "Viyolonsel",
  clarinet: "Klarnet", cymbals: "Zil", drums: "Davul", flute: "Flüt",
  guitar: "Gitar", mallet_percussion: "Tokmaklı vurmalılar", mandolin: "Mandolin",
  organ: "Org", piano: "Piyano", saxophone: "Saksafon", synthesizer: "Sentezleyici",
  trombone: "Trombon", trumpet: "Trompet", ukulele: "Ukulele", violin: "Keman", voice: "Vokal"
};
const format = new Intl.NumberFormat("tr-TR", { maximumFractionDigits: 1 });
const pct = value => "%" + format.format(value);
const architectures = ["CNN", "LSTM", "RNN"];
const editions = {historical:"Eski", current:"Güncel"};
let analysis, audioUrl, busy = false, stopAt = null;
let selection, indices = [];
function setSelection(start, end, option, play = false) {
  const full = option === "-1" || (option === "custom" && start === 0 && end === analysis.durationSeconds);
  selection = {start, end, full};
  indices = analysis.timelines.CNN.flatMap((w,i) =>
    (full || (option === "custom" ? w.end > start && w.start < end : String(i) === option)) ? [i] : []);
  el("start").value = start;
  el("end").value = end;
  el("end").setCustomValidity("");
  el("window").value = full ? "-1" : option;
  const player = el("player");
  player.pause();
  stopAt = null;
  player.currentTime = start;
  if (play) playSelection();
  render();
}
function playSelection() {
  const player = el("player");
  player.currentTime = selection.start;
  stopAt = selection.full ? null : selection.end;
  player.play().catch(() => { stopAt = null; });
}
function rangeScore(arch, edition, key) {
  const scores = indices.map(i => analysis.timelines[arch][i][edition][key]).sort((a,b) => a-b);
  if (!scores.length) return null;
  const rank = (scores.length - 1) * .75;
  const lower = Math.floor(rank);
  return scores[lower] + (rank-lower) * (scores[Math.ceil(rank)]-scores[lower]);
}
const time = seconds => Math.floor(seconds / 60) + ":" + String(Math.floor(seconds % 60)).padStart(2, "0");
const interval = w => time(w.start) + " – " + time(w.end);
function cell(row, tag, value) {
  const node = document.createElement(tag);
  node.textContent = value;
  row.append(node);
  return node;
}
function resultCell(row, arch, edition, key) {
  const prediction = analysis.predictions[arch][edition][key];
  const half = el("threshold").value === "half";
  const threshold = half ? 50 : prediction.threshold;
  const score = selection.full ? prediction.percent : rangeScore(arch, edition, key);
  if (score === null) { cell(row,"td","—"); return; }
  const present = selection.full ? (half ? prediction.presentAtHalf : prediction.present) : score >= threshold;
  const td = cell(row, "td", pct(score));
  td.title = "Karar eşiği " + pct(threshold);
  if (present) td.className = "positive";
  cell(td, "small", present ? "Var" : "Yok");
}
function selectWindow(index, play) {
  const w = analysis.timelines.CNN[index];
  setSelection(w?.start ?? 0, w?.end ?? analysis.durationSeconds, String(index), play);
}
function paintChart() {
  const chart = el("chart");
  chart.replaceChildren();
  const source = el("source").value;
  for (const arch of architectures) {
    const segments = analysis.timelines[arch];
    for (const [edition, label] of Object.entries(editions)) {
      const row = cell(chart, "div", "");
      row.className = "track";
      cell(row, "span", arch + " · " + label);
      const canvas = cell(row, "canvas", "");
      canvas.width = Math.max(1, Math.round(canvas.clientWidth * devicePixelRatio));
      canvas.height = 30;
      const ctx = canvas.getContext("2d");
      const scale = canvas.width / Math.max(analysis.durationSeconds, 0.1);
      segments.forEach((w, i) => {
        const end = Math.min(w.end, segments[i+1]?.start ?? w.end);
        const score = w[edition][source];
        const x = w.start * scale, width = Math.max(1,(end-w.start)*scale);
        ctx.fillStyle = "hsl(" + (edition === "current" ? 162 : 38) + " 55% " + (13 + .62*score) + "%)";
        ctx.fillRect(x,0,width,30);
      });
      if (!selection.full) {
        ctx.strokeStyle = "white";
        ctx.lineWidth = 2;
        ctx.strokeRect(selection.start*scale+1,1,Math.max(1,(selection.end-selection.start)*scale-2),28);
      }
      function hit(event) {
        const seconds = event.offsetX / canvas.clientWidth * analysis.durationSeconds;
        return segments.findLastIndex(w => seconds >= w.start && seconds < w.end);
      }
      canvas.onmousemove = event => {
        const w = segments[hit(event)];
        canvas.title = w ? interval(w) + " · " + labels[source] + " " + pct(w[edition][source]) : "Analiz penceresi yok";
      };
      let anchor;
      canvas.onpointerdown = event => {
        if (event.button !== 0) return;
        anchor = event.offsetX;
        canvas.setPointerCapture(event.pointerId);
      };
      canvas.onpointercancel = () => { anchor = undefined; };
      canvas.onpointerup = event => {
        if (anchor === undefined) return;
        const first = anchor, last = event.offsetX;
        anchor = undefined;
        if (Math.abs(last-first) < 4) {
          const i = hit(event);
          if (i >= 0) selectWindow(i,true);
          return;
        }
        const seconds = x => Math.max(0,Math.min(analysis.durationSeconds,x / canvas.clientWidth * analysis.durationSeconds));
        setSelection(seconds(Math.min(first,last)), seconds(Math.max(first,last)), "custom");
      };
      const threshold = el("threshold").value === "half" ? 50 : analysis.predictions[arch][edition][source].threshold;
      const count = indices.filter(i => segments[i][edition][source] >= threshold).length;
      cell(row, "span", count + "/" + indices.length).title = "Seçimde eşiği geçen / değerlendirilen pencere sayısı";
    }
  }
  const axis = cell(chart, "div", "");
  axis.className = "track";
  cell(axis,"span","");
  const ticks = cell(axis,"div","");
  ticks.className = "ticks";
  for (const fraction of [0,.25,.5,.75,1]) cell(ticks,"span",time(analysis.durationSeconds*fraction));
}
function render() {
  if (!analysis) return;
  el("scope").textContent = (selection.full ? "Kaydın tamamı" : interval(selection)) + " · " + indices.length + " pencere · pencere skorlarının 75. yüzdeliği";
  el("shared").replaceChildren();
  el("other").replaceChildren();
  for (const key of [...shared, ...Object.keys(analysis.predictions.CNN.historical).filter(k => !shared.includes(k))]) {
    const common = shared.includes(key);
    const row = cell(el(common ? "shared" : "other"), "tr", "");
    cell(row,"th", labels[key] || key).scope = "row";
    for (const arch of architectures) {
      resultCell(row,arch,"historical",key);
      if (common) resultCell(row,arch,"current",key);
    }
  }
  paintChart();
  const key = el("source").value, windows = indices.map(i => analysis.timelines.CNN[i]);
  if (!windows.length) { el("peak").textContent = "Bu aralıkta analiz penceresi yok."; return; }
  const peak = windows.reduce((best,w) => w.current[key] > best.current[key] ? w : best);
  el("peak").textContent = "Güncel CNN · en yüksek " + labels[key].toLocaleLowerCase("tr") + " skoru " + pct(peak.current[key]) + " (" + interval(peak) + ")";
}
async function analyze(loadFile, sample = null) {
  if (busy) return;
  busy = true;
  analysis = undefined;
  stopAt = null;
  el("truth").textContent = "";
  if (!sample) el("sample").value = "";
  el("results").hidden = true;
  el("player").hidden = true;
  el("player").pause();
  el("choose").disabled = el("sample").disabled = true;
  el("status").textContent = "Kayıt hazırlanıyor…";
  try {
    const file = await loadFile();
    if (!file || file.size === 0 || file.size > 100 * 1024 * 1024)
      throw new Error("1 bayt ile 100 MiB arasında bir ses dosyası seçin.");
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    audioUrl = URL.createObjectURL(file);
    el("player").src = audioUrl;
    el("player").hidden = false;
    el("fileLabel").textContent = file.name;
    el("status").textContent = "Üç mimariyle eski ve güncel tahminler hesaplanıyor…";
    const response = await fetch("/api/predict", {
      method: "POST", headers: { "X-File-Name": encodeURIComponent(file.name) }, body: file
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Analiz tamamlanamadı.");
    analysis = result;
    const windows = el("window");
    windows.replaceChildren(new Option("Kaydın tamamı", "-1"));
    const custom = new Option("Özel aralık","custom");
    custom.disabled = true;
    windows.add(custom);
    el("start").max = el("end").max = result.durationSeconds;
    result.timelines.CNN.forEach((w, index) => {
      windows.add(new Option(time(w.start) + " – " + time(w.end), String(index)));
    });
    el("status").textContent = time(result.durationSeconds) + " · " + result.windowsAnalyzed + " pencere";
    el("results").hidden = false;
    if (sample) el("truth").textContent = "OpenMIC etiketleri · " + shared.map(k => labels[k] + " " + (k in sample.known ? (sample.known[k] ? "var" : "yok") : "bilinmiyor")).join(" / ");
    selectWindow(-1,false);
  } catch (err) {
    el("status").textContent = err.message;
  } finally {
    el("choose").disabled = el("sample").disabled = false;
    busy = false;
  }
}

const heading = el("heading");
const first = cell(heading,"tr","");
cell(first,"th","Kaynak").rowSpan = 2;
for (const arch of architectures) cell(first,"th",arch).colSpan = 2;
const second = cell(heading,"tr","");
for (const arch of architectures) for (const label of Object.values(editions)) cell(second,"th",label);
for (const key of shared) el("source").add(new Option(labels[key],key));
el("threshold").onchange = el("source").onchange = render;
el("window").onchange = () => selectWindow(Number(el("window").value), false);
el("listen").onclick = playSelection;
el("whole").onclick = () => selectWindow(-1,false);
el("rangeForm").oninput = () => el("end").setCustomValidity("");
el("rangeForm").onsubmit = event => {
  event.preventDefault();
  const start = el("start").valueAsNumber, end = el("end").valueAsNumber;
  if (!(end > start)) {
    el("end").setCustomValidity("Bitiş, başlangıçtan sonra olmalı.");
    el("end").reportValidity();
    return;
  }
  setSelection(start,end,"custom");
};
el("player").ontimeupdate = () => {
  if (stopAt !== null && el("player").currentTime >= stopAt) { el("player").pause(); stopAt = null; }
};
window.addEventListener("resize", () => { if (analysis && selection) paintChart(); });
el("choose").onclick = () => el("file").click();
el("file").onchange = event => {
  const file = event.target.files[0];
  if (file) analyze(() => file);
  event.target.value = "";
};
async function loadSamples() {
  const response = await fetch("/api/samples");
  if (!response.ok) throw new Error();
  const samples = await response.json();
  for (const s of samples) el("sample").add(new Option(labels[s.focus] + " · " + s.artist + " — " + s.title,s.key));
  el("sample").onchange = () => {
    const s = samples.find(item => item.key === el("sample").value);
    if (!s) return;
    analyze(async () => {
      const response = await fetch("/api/sample/" + s.key);
      if (!response.ok) throw new Error("Test kesiti yerel veri klasöründe bulunamadı.");
      return new File([await response.blob()],s.key + ".ogg",{type:"audio/ogg"});
    },s);
  };
}
loadSamples().catch(() => { el("status").textContent = "Test örnekleri yüklenemedi. Kendi ses dosyanı seçebilirsin."; });
const drop = el("dropZone");
drop.ondragover = event => { event.preventDefault(); drop.classList.add("drag"); };
drop.ondragleave = () => drop.classList.remove("drag");
drop.ondrop = event => {
  event.preventDefault();
  drop.classList.remove("drag");
  const file = event.dataTransfer.files[0];
  if (file) analyze(() => file);
};
