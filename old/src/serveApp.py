"""Serve the historical/current OpenMIC comparison on a separate local port."""

import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import tempfile
from threading import Lock
from urllib.parse import unquote, urlsplit
import webbrowser

import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT.parent / "dataset"
HISTORY = ROOT / "docs" / "tempUploadHistory.json"
SAMPLES = json.loads((ROOT / "docs/testSamples.json").read_text(encoding="utf8"))
SAMPLE_KEYS = {item["key"] for item in SAMPLES}
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
PREDICT_LOCK = Lock()
ASSETS = {
    "/": ("index.html", "text/html"),
    "/index.html": ("index.html", "text/html"),
    "/comparison.js": ("comparison.js", "text/javascript"),
    "/comparison.css": ("comparison.css", "text/css"),
}


def save_history(result):
    """Caller serializes each upload; replace the history only after a complete write."""
    entries = json.loads(HISTORY.read_text(encoding="utf8")) if HISTORY.exists() else []
    entry = {key: value for key, value in result.items() if key != "bars"}
    entries.append({"timestamp": datetime.now(timezone.utc).isoformat(), **entry})
    with tempfile.NamedTemporaryFile(dir=HISTORY.parent, delete=False) as staging:
        staging_path = Path(staging.name)
    try:
        staging_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        staging_path.replace(HISTORY)
    finally:
        staging_path.unlink(missing_ok=True)


class AppHandler(BaseHTTPRequestHandler):
    def send_bytes(self, status, data, mime, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        if filename:
            self.send_header("X-File-Name", filename)
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status, payload):
        self.send_bytes(status, json.dumps(payload, ensure_ascii=False).encode("utf8"), "application/json; charset=utf-8")

    def do_GET(self):
        route = urlsplit(self.path).path
        if route in ASSETS:
            name, mime = ASSETS[route]
            self.send_bytes(200, (ROOT / "web" / name).read_bytes(), mime + "; charset=utf-8")
        elif route == "/api/health":
            self.send_json(200, {"ok": True, "models": ["CNN", "LSTM", "RNN"]})
        elif route == "/api/samples":
            self.send_json(200, SAMPLES)
        elif route.startswith("/api/sample/"):
            key = route.removeprefix("/api/sample/")
            if key not in SAMPLE_KEYS:
                self.send_error(404)
                return
            path = DATASET / "openmic-2018" / "audio" / key[:3] / f"{key}.ogg"
            if path.is_file():
                self.send_bytes(200, path.read_bytes(), "audio/ogg", path.name)
            else:
                self.send_json(404, {"error": "Test kesiti yerel veri klasöründe bulunamadı."})
        else:
            self.send_error(404)

    def do_POST(self):
        if urlsplit(self.path).path != "/api/predict":
            self.send_error(404)
            return
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            self.send_error(403)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= MAX_UPLOAD_BYTES:
            self.send_json(413 if length > MAX_UPLOAD_BYTES else 400, {"error": "Dosya boyutu 1 bayt ile 100 MiB arasında olmalı."})
            return
        filename = Path(unquote(self.headers.get("X-File-Name", "audio"))).name
        raw = self.rfile.read(length)
        if len(raw) != length:
            self.send_json(400, {"error": "Yükleme tamamlanamadı."})
            return
        with PREDICT_LOCK:
            from compareAudio import analyze_audio

            try:
                info = sf.info(BytesIO(raw))
                if info.duration > 1800 or info.frames * info.channels > 120_000_000:
                    raise ValueError("Dosya yerel analiz kapasitesini aşıyor. Daha kısa bir kesit seçin.")
            except (ValueError, RuntimeError) as err:
                self.send_json(422, {"error": str(err)})
                return
            try:
                result = analyze_audio(raw, filename)
            except FileNotFoundError as err:
                self.send_json(503, {"error": str(err)})
                return
            except (ValueError, RuntimeError, OSError) as err:
                self.send_json(422, {"error": str(err)})
                return
            try:
                save_history(result)
            except (OSError, ValueError, AttributeError) as err:
                self.send_json(500, {"error": f"Yükleme geçmişi kaydedilemedi: {err}"})
                return
        self.send_json(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    HISTORY.parent.mkdir(exist_ok=True)
    try:
        with HISTORY.open("x", encoding="utf8") as history:
            history.write("[]\n")
    except FileExistsError:
        pass
    with ThreadingHTTPServer(("127.0.0.1", args.port), AppHandler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"Model karşılaştırma servisi: {url}", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
