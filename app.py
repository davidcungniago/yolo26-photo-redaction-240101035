"""Local photo review UI. The input image is processed in memory."""
import argparse
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, UnidentifiedImageError

# Keep input decoding limited to the supported Pillow formats.
open_input = Image.open

import torch
from ultralytics import YOLO

from redact import clean_image, predict

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 20_000_000


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, payload, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def json(self, status, payload):
        self.respond(status, json.dumps(payload).encode(), "application/json")

    def do_GET(self):
        if self.path == "/":
            self.respond(200, (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/config":
            self.json(200, {"model": self.server.variant, "threshold": self.server.threshold})
        else:
            self.json(404, {"error": "Halaman tidak tersedia."})

    def do_POST(self):
        if self.path != "/detect":
            self.json(404, {"error": "Rute tidak tersedia."})
            return
        try:
            nbytes = int(self.headers.get("Content-Length", "0"))
            if not 0 < nbytes <= MAX_BYTES:
                raise ValueError("Pilih foto dengan ukuran maksimal 12 MB.")
            with open_input(io.BytesIO(self.rfile.read(nbytes)), formats=("JPEG", "PNG", "WEBP")) as raw:
                if raw.width * raw.height > MAX_PIXELS:
                    raise ValueError("Gunakan foto dengan resolusi maksimal 20 megapiksel.")
                image = clean_image(raw)
            with self.server.lock:
                detections = predict(self.server.model, image, self.server.threshold, self.server.device)
            self.json(200, {"detections": detections, "width": image.width, "height": image.height})
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
            self.json(400, {"error": "File foto tidak dapat dibaca."})
        except ValueError as error:
            self.json(400, {"error": str(error)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--variant", choices=("n", "s"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    report = json.loads((ROOT / "config/app.json").read_text())
    variant = args.variant or report["selected"]
    torch.set_num_threads(1)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.model = YOLO(ROOT / f"adaptation/runs/{variant}/weights/best.pt")
        server.variant = variant
        server.threshold = report["models"][variant]["threshold"]
        server.device = args.device
        server.lock = threading.Lock()
        print(f"YOLO26{variant} · http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
