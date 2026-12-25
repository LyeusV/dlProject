"""Zero-dependency HTTP server for the HTML instrument recognition app (web/index.html)."""
import argparse
from datetime import datetime
import json
import mimetypes
import sys
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model.predictAudio import analyze_audio, get_models
from src.model.train.trainLstm import DATA, ROOT

WEB_DIR = ROOT / "web"
HISTORY_PATH = ROOT / "docs/web/uploadHistory.json"


def append_upload_history(result):
    entries = []
    if HISTORY_PATH.is_file():
        try:
            entries = json.loads(HISTORY_PATH.read_text(encoding="utf8"))
        except Exception:
            entries = []
    entry = dict(
        timestamp=datetime.now().isoformat(timespec="seconds"),
        file=result["file"],
        durationSeconds=result["durationSeconds"],
        windowsAnalyzed=result["windowsAnalyzed"],
        predictions=result["predictions"],
        timelines=result["timelines"],
    )
    entries.append(entry)
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


class AppHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"[HTTP] {self.address_string()} - {fmt % args}", flush=True)

    def _send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-File-Name")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self._send_json(200, {"ok": True})

    def do_GET(self):
        parsed = urlparse(self.path)
        route = unquote(parsed.path)
        if route == "/api/health":
            self._send_json(200, {"ok": True, "models": ["CNN", "LSTM", "RNN"]})
            return
        if route.startswith("/audio/"):
            key = Path(route).stem
            ogg_path = DATA / "audio" / key[:3] / f"{key}.ogg"
            if not ogg_path.is_file():
                self.send_error(404, "Audio clip not found")
                return
            content = ogg_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "audio/ogg")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self.wfile.write(content)
            return

        if route in ("/", "/index.html"):
            target = WEB_DIR / "index.html"
        else:
            target = (WEB_DIR / route.lstrip("/")).resolve()
            if not str(target).startswith(str(WEB_DIR.resolve())):
                self.send_error(403, "Forbidden")
                return
        if not target.is_file():
            self.send_error(404, "File not found")
            return
        mime, _ = mimetypes.guess_type(str(target))
        content = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{mime or 'text/html'}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/predict":
            self._send_json(404, {"error": "Unknown endpoint"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 100 * 1024 * 1024:
                self._send_json(400, {"error": "Geçersiz dosya boyutu (en fazla 100 MB)."})
                return
            raw_bytes = self.rfile.read(length)
            raw_name = self.headers.get("X-File-Name", "uploaded_audio.mp3")
            filename = unquote(raw_name)
            result = analyze_audio(raw_bytes, filename=filename)
            append_upload_history(result)
            print(
                f"[PREDICT] {filename} ({result['durationSeconds']}s, {result['windowsAnalyzed']} kesit) -> "
                f"CNN: { {k: v['percent'] for k, v in result['predictions']['CNN'].items()} }",
                flush=True,
            )
            self._send_json(200, result)
        except Exception as err:
            traceback.print_exc()
            self._send_json(400, {"error": f"Ses dosyası çözümlenemedi: {err}"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    get_models()
    server = ThreadingHTTPServer((args.host, args.port), AppHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"Enstrüman Tespiti Arayüzü hazır: {url}", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nSunucu kapatıldı.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
