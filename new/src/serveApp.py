"""Serve the experiment demo on loopback."""
import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

from predictAudio import analyze_audio, get_models
from trainModels import EXPERIMENT

WEB = EXPERIMENT / "web"
ASSETS = {
    "/": ("index.html", "text/html"),
    "/index.html": ("index.html", "text/html"),
    "/demo.js": ("demo.js", "text/javascript"),
    "/demo.css": ("demo.css", "text/css"),
}
MAX_UPLOAD = 100 * 1024 * 1024
INFERENCE = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def json_reply(self, status, result):
        self.reply(status, "application/json", json.dumps(result, ensure_ascii=False).encode())

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/health":
            self.json_reply(200, {"ok": True, "models": list(get_models()[0])})
        elif path in ASSETS:
            name, mime = ASSETS[path]
            self.reply(200, mime, (WEB / name).read_bytes())
        else:
            self.send_error(404)

    def do_POST(self):
        route = urlsplit(self.path)
        if route.path != "/api/predict":
            self.send_error(404)
            return
        try:
            width = int(parse_qs(route.query).get("width", ["20"])[0])
            if width not in (4, 20):
                raise ValueError("Select 4 or 20 output classes.")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_UPLOAD:
                raise ValueError("Choose an audio file up to 100 MB.")
            content = self.rfile.read(length)
            if len(content) != length:
                raise ValueError("The audio upload ended early.")
            name = unquote(self.headers.get("X-File-Name", "audio"))
            with INFERENCE:
                result = analyze_audio(content, name, width)
        except (ValueError, RuntimeError, FileNotFoundError) as error:
            self.json_reply(400, {"error": str(error)})
            return
        self.json_reply(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8002)
    args = parser.parse_args()
    get_models()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"http://127.0.0.1:{args.port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
