const labels = {
  accordion: "Akordeon", banjo: "Banjo", bass: "Bas", cello: "Viyolonsel",
  clarinet: "Klarnet", cymbals: "Zil", drums: "Davul", flute: "Flüt",
  guitar: "Gitar", mallet_percussion: "Tokmaklı vurmalılar", mandolin: "Mandolin",
  organ: "Org", piano: "Piyano", saxophone: "Saksafon", synthesizer: "Sentezleyici",
  trombone: "Trombon", trumpet: "Trompet", ukulele: "Ukulele", violin: "Keman", voice: "Vokal",
};
const focus = ["guitar", "piano", "violin", "voice"];
const models = ["CNN", "LSTM", "RNN"];
const el = id => document.getElementById(id);
const player = el("player");
const format = new Intl.NumberFormat("tr", { maximumFractionDigits: 1 });
let data;
let experiments;
let audioUrl;
let stopAt = Infinity;
let stopTimer;

function cell(row, tag, text) {
  const item = document.createElement(tag);
  item.textContent = text;
  row.append(item);
  return item;
}

function table(container, headers) {
  const table = document.createElement("table");
  const heading = table.createTHead().insertRow();
  headers.forEach(header => cell(heading, "th", header));
  container.replaceChildren(table);
  return table.createTBody();
}

function scoreCell(row, score, threshold, present) {
  const item = cell(row, "td", `%${format.format(score)} · ${present ? "Var" : "Yok"}`);
  item.title = `Eşik %${format.format(threshold)}`;
  item.className = present ? "present" : "absent";
}

function renderSummary(target, classes) {
  const body = table(el(target), ["Enstrüman", ...models]);
  for (const name of classes) {
    const row = body.insertRow();
    cell(row, "th", labels[name]);
    for (const model of models) {
      const prediction = data.predictions[model][name];
      scoreCell(row, prediction.percent, prediction.threshold, prediction.present);
    }
  }
}

function renderComparison() {
  const headers = models.flatMap(model => [`${model} · 4 sınıf`, `${model} · 20 sınıf`]);
  const body = table(el("comparison"), ["Enstrüman", ...headers]);
  for (const name of focus) {
    const row = body.insertRow();
    cell(row, "th", labels[name]);
    for (const model of models) {
      for (const width of ["4", "20"]) {
        const prediction = experiments[width].predictions[model][name];
        scoreCell(row, prediction.percent, prediction.threshold, prediction.present);
      }
    }
  }
}

function renderExperiment() {
  if (!experiments) return;
  data = experiments[el("width").value];
  renderSummary("focus", focus);
  const other = data.classes.filter(name => !focus.includes(name));
  el("moreInstruments").hidden = el("instrumentGroups").hidden = other.length === 0;
  if (other.length) renderSummary("other", other);
  else el("group").value = "focus";
  renderTimeline();
}

function renderTimeline() {
  if (!data) return;
  const model = el("model").value;
  const classes = el("group").value === "focus" ? focus : data.classes.filter(name => !focus.includes(name));
  const body = table(el("timeline"), ["Aralık (sn)", ...classes.map(name => labels[name])]);
  for (const window of data.timelines[model]) {
    const row = body.insertRow();
    const play = cell(cell(row, "td", ""), "button", `${format.format(window.start)} – ${format.format(window.end)}`);
    play.addEventListener("click", () => {
      el("start").value = window.start;
      el("end").value = Math.min(window.end, player.duration || data.durationSeconds);
      playRange();
    });
    for (const name of classes) {
      const threshold = data.predictions[model][name].threshold;
      scoreCell(row, window.scores[name], threshold, window.decisions[name]);
    }
  }
}

function watchRange() {
  clearTimeout(stopTimer);
  if (player.paused || !Number.isFinite(stopAt)) return;
  if (player.currentTime >= stopAt) {
    player.pause();
    player.currentTime = stopAt;
    stopAt = Infinity;
  } else {
    stopTimer = setTimeout(watchRange, Math.max(10, (stopAt - player.currentTime) * 1000 / player.playbackRate));
  }
}

async function playRange(whole = false) {
  const duration = player.duration || data.durationSeconds;
  const start = whole ? 0 : el("start").valueAsNumber;
  const end = whole ? duration : el("end").valueAsNumber;
  if (!(start >= 0 && end > start && end <= duration)) {
    el("playStatus").textContent = "Kayıt içinde geçerli bir başlangıç ve bitiş seç.";
    return;
  }
  try {
    el("playStatus").textContent = "";
    stopAt = whole ? Infinity : end;
    player.currentTime = start;
    await player.play();
    watchRange();
  } catch (error) {
    el("playStatus").textContent = error.message;
  }
}

["playing", "timeupdate", "pause", "ratechange"].forEach(event => player.addEventListener(event, watchRange));
el("model").addEventListener("change", renderTimeline);
el("group").addEventListener("change", renderTimeline);
el("width").addEventListener("change", renderExperiment);
el("range").addEventListener("submit", event => {
  event.preventDefault();
  playRange();
});
el("whole").addEventListener("click", () => playRange(true));

el("upload").addEventListener("submit", async event => {
  event.preventDefault();
  const file = el("audioFile").files[0];
  if (!file) return;
  const button = event.currentTarget.querySelector("button");
  const width = el("width");
  button.disabled = true;
  width.disabled = true;
  el("status").textContent = "İki deney de kaydı analiz ediyor…";
  try {
    const response = await fetch("/api/predict?width=both", {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream", "X-File-Name": encodeURIComponent(file.name) },
      body: file,
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    experiments = result.experiments;
    renderExperiment();
    renderComparison();
    player.pause();
    stopAt = Infinity;
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    audioUrl = URL.createObjectURL(file);
    player.src = audioUrl;
    el("start").value = 0;
    el("end").value = data.durationSeconds;
    player.onloadedmetadata = () => { el("end").value = player.duration; };
    el("recording").textContent = data.file;
    el("status").textContent = `${data.windowsAnalyzed} pencere · ${format.format(data.durationSeconds)} saniye`;
    el("results").hidden = false;
  } catch (error) {
    el("status").textContent = error.message;
  } finally {
    button.disabled = false;
    width.disabled = false;
  }
});
