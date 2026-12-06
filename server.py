#!/usr/bin/env python3
"""Local HTTP server and CORS-free proxy for Gufo Image Studio (Qwen-Image-2.1).

Zero third-party dependencies (Python 3 stdlib only). Serves the single-page
brush-inpaint & outpaint canvas UI, forwards /api/* requests to a running Gufo
server (`gufo serve image ...`), and optionally persists generated PNGs to
./outputs/ so results survive browser reloads.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INDEX_HTML = ROOT / "index.html"
OUTPUTS_DIR = ROOT / "outputs"
DEFAULT_GUFO_URL = os.environ.get("GUFO_IMAGE_URL", "http://127.0.0.1:8094")
PROXY_TIMEOUT_S = int(os.environ.get("GUFO_IMAGE_TIMEOUT", "900"))
MAX_BODY_BYTES = 48 * 1024 * 1024  # 48 MiB
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def normalize_gufo_url(raw: str | None) -> str:
    url = (raw or DEFAULT_GUFO_URL).strip().rstrip("/")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid Gufo URL: {raw!r}")
    return url


class StudioServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr: tuple[str, int], default_gufo_url: str, outputs_dir: Path | None = None):
        super().__init__(addr, StudioHandler)
        self.default_gufo_url = default_gufo_url
        self.outputs_dir = outputs_dir or OUTPUTS_DIR
        self.outputs_dir.mkdir(parents=True, exist_ok=True)


class StudioHandler(BaseHTTPRequestHandler):
    server: StudioServer

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write(f"[gufo-image-studio] {self.address_string()} - {fmt % args}\n")

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> bytes | None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Invalid Content-Length"}})
            return None
        if length <= 0 or length > MAX_BODY_BYTES:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE if length > MAX_BODY_BYTES else HTTPStatus.BAD_REQUEST,
                {"error": {"message": f"Invalid body size: {length} bytes"}},
            )
            return None
        return self.rfile.read(length)

    def _target_url(self) -> str:
        header_url = self.headers.get("X-Gufo-Url")
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        param_url = qs.get("gufo_url", [None])[0]
        return normalize_gufo_url(header_url or param_url or self.server.default_gufo_url)

    def _proxy(self, method: str, upstream_path: str, body: bytes | None = None,
               content_type: str | None = None) -> None:
        try:
            base = self._target_url()
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": str(exc)}})
            return

        url = base + upstream_path
        headers: dict[str, str] = {"Accept": "application/json"}
        if content_type:
            headers["Content-Type"] = content_type

        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=PROXY_TIMEOUT_S) as resp:
                data = resp.read()
                resp_ct = resp.headers.get("Content-Type", "application/json")
                self.send_response(resp.status)
                self.send_header("Content-Type", resp_ct)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
        except urllib.error.HTTPError as exc:
            err_body = exc.read()
            resp_ct = exc.headers.get("Content-Type", "application/json") if exc.headers else "application/json"
            self.send_response(exc.code)
            self.send_header("Content-Type", resp_ct)
            self.send_header("Content-Length", str(len(err_body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(err_body)
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
            self._send_json(
                HTTPStatus.BAD_GATEWAY,
                {"error": {"message": f"Gufo unreachable ({url}): {exc}"}},
            )

    def _handle_gallery_list(self) -> None:
        items = []
        pngs = sorted(
            self.server.outputs_dir.glob("*.png"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:40]
        for png in pngs:
            meta_path = png.with_suffix(".json")
            meta = {}
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text("utf-8"))
                except Exception:
                    meta = {}
            items.append({
                "filename": png.name,
                "url": f"/outputs/{png.name}",
                "prompt": meta.get("prompt", ""),
                "mode": meta.get("mode", ""),
                "size": meta.get("size", ""),
                "seed": meta.get("seed"),
                "elapsed": meta.get("elapsed", 0.0),
                "created_at": meta.get("created_at", int(png.stat().st_mtime)),
            })
        self._send_json(HTTPStatus.OK, {"items": items})

    def _handle_save(self) -> None:
        body = self._read_body()
        if body is None:
            return
        try:
            payload = json.loads(body.decode("utf-8"))
            b64 = payload.get("b64_png", "")
            if "," in b64 and b64.startswith("data:"):
                b64 = b64.split(",", 1)[1]
            raw = base64.b64decode(b64, validate=True)
            if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("Not a valid PNG")
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": f"Invalid PNG payload: {exc}"}})
            return

        ts = time.strftime("%Y%m%d-%H%M%S")
        ms = int((time.time() % 1) * 1000)
        tag = re.sub(r"[^a-z0-9_-]", "", str(payload.get("mode", "edit")).lower())[:20] or "edit"
        stem = f"{ts}-{ms:03d}-{tag}"
        png_path = self.server.outputs_dir / f"{stem}.png"
        meta_path = self.server.outputs_dir / f"{stem}.json"
        png_path.write_bytes(raw)
        meta = {
            "prompt": str(payload.get("prompt", ""))[:2000],
            "mode": str(payload.get("mode", "")),
            "size": str(payload.get("size", "")),
            "seed": payload.get("seed"),
            "elapsed": payload.get("elapsed", 0.0),
            "created_at": int(time.time()),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        self._send_json(HTTPStatus.OK, {"filename": png_path.name, "url": f"/outputs/{png_path.name}"})

    def do_GET(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path in ("/", "/index.html"):
            try:
                html = INDEX_HTML.read_bytes()
            except OSError as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc)}})
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(html)
            return

        if path == "/api/config":
            self._send_json(HTTPStatus.OK, {"default_gufo_url": self.server.default_gufo_url})
            return

        if path == "/api/health":
            self._proxy("GET", "/health")
            return

        if path == "/api/models":
            self._proxy("GET", "/v1/models")
            return

        if path == "/api/loras":
            self._proxy("GET", "/sdapi/v1/loras")
            return

        if path == "/api/gallery":
            self._handle_gallery_list()
            return

        if path.startswith("/outputs/"):
            name = path[len("/outputs/"):]
            if not SAFE_NAME_RE.match(name) or not name.endswith(".png"):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Invalid filename"}})
                return
            file_path = (self.server.outputs_dir / name).resolve()
            if file_path.parent != self.server.outputs_dir.resolve() or not file_path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": "Not found"}})
                return
            data = file_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "public, max-age=3600")
            self.end_headers()
            self.wfile.write(data)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown path: {path}"}})

    def do_POST(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path == "/api/save":
            self._handle_save()
            return
        if path not in ("/api/edit", "/api/generate"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown path: {path}"}})
            return

        body = self._read_body()
        if body is None:
            return
        content_type = self.headers.get("Content-Type", "application/octet-stream")
        upstream = "/v1/images/edits" if path == "/api/edit" else "/v1/images/generations"
        self._proxy("POST", upstream, body=body, content_type=content_type)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gufo Image Studio (Qwen-Image-2.1 Brush & Outpaint Editor)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787)")
    parser.add_argument("--gufo-url", default=DEFAULT_GUFO_URL, help="Default Gufo image server URL")
    args = parser.parse_args()

    default_url = normalize_gufo_url(args.gufo_url)
    srv = StudioServer((args.host, args.port), default_url)
    print(f"Gufo Image Studio listening on http://{args.host}:{args.port} (Gufo backend: {default_url})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
