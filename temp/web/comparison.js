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
const time = value => format.format(value) + " sn";
let analysis;
let audioUrl;
let busy = false;

function resultCell(prediction, segmentScore) {
  const cell = document.createElement("td");
  const useHalf = el("threshold").value === "half";
  const threshold = useHalf ? 50 : prediction.threshold;
  const score = document.createElement("strong");
  const note = document.createElement("small");
  if (segmentScore === undefined) {
    const present = useHalf ? prediction.presentAtHalf : prediction.present;
    score.textContent = pct(prediction.percent) + (present ? " · Var" : " · Yok");
    if (present) score.className = "present";
  } else {
    score.textContent = pct(segmentScore);
  }
  note.textContent = "Eşik " + pct(threshold);
  cell.append(score, note);
  return cell;
}

function render() {
  if (!analysis) return;
  const arch = el("architecture").value;
  const group = analysis.predictions[arch];
  const segment = analysis.timelines[arch][Number(el("window").value)];
  el("summary").textContent = segment
    ? "Seçilen zaman aralığında her modelin verdiği varlık skoru."
    : "Kayıt skoru, analiz edilen pencerelerdeki skorların 75. yüzdeliğidir.";
  el("shared").replaceChildren();
  el("other").replaceChildren();
  const others = Object.keys(group.historical).filter(key => !shared.includes(key));
  for (const key of [...shared, ...others]) {
    const row = document.createElement("tr");
    const name = document.createElement("th");
    name.scope = "row";
    name.textContent = labels[key] || key;
    row.append(name, resultCell(group.historical[key], segment?.historical[key]));
    if (shared.includes(key)) {
      row.append(resultCell(group.current[key], segment?.current[key]));
      el("shared").append(row);
    } else {
      el("other").append(row);
    }
  }
}

async function analyze(loadFile) {
  if (busy) return;
  busy = true;
  analysis = undefined;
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
    result.timelines.CNN.forEach((w, index) => {
      windows.add(new Option(time(w.start) + " – " + time(w.end), String(index)));
    });
    el("status").textContent = time(result.durationSeconds) + " · " + result.windowsAnalyzed + " pencere";
    el("results").hidden = false;
    render();
  } catch (err) {
    el("status").textContent = err.message;
  } finally {
    el("choose").disabled = el("sample").disabled = false;
    busy = false;
  }
}

el("architecture").onchange = el("threshold").onchange = render;
el("window").onchange = () => {
  const segment = analysis.timelines[el("architecture").value][Number(el("window").value)];
  if (segment) el("player").currentTime = segment.start;
  render();
};
el("choose").onclick = () => el("file").click();
el("file").onchange = event => {
  const file = event.target.files[0];
  if (file) analyze(() => file);
  event.target.value = "";
};
el("sample").onclick = () => analyze(async () => {
  const response = await fetch("/api/sample");
  if (!response.ok) throw new Error("Doğrulama örneğine erişilemedi.");
  return new File([await response.blob()], response.headers.get("X-File-Name"), { type: "audio/ogg" });
});
const drop = el("dropZone");
drop.ondragover = event => { event.preventDefault(); drop.classList.add("drag"); };
drop.ondragleave = () => drop.classList.remove("drag");
drop.ondrop = event => {
  event.preventDefault();
  drop.classList.remove("drag");
  const file = event.dataTransfer.files[0];
  if (file) analyze(() => file);
};
