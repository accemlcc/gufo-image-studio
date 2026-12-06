#!/usr/bin/env python3
"""End-to-end tests for Gufo Image Studio server & proxy contract."""

from __future__ import annotations

import base64
import json
import tempfile
import threading
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from server import StudioServer

# Minimal valid 1x1 PNG
TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a6pUAAAAASUVORK5CYII="
)


class MockGufoHandler(BaseHTTPRequestHandler):
    last_edit_body: bytes = b""
    last_edit_ct: str = ""
    last_gen_payload: dict = {}

    def log_message(self, fmt, *args):
        pass

    def _json(self, status: int, data: dict):
        raw = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"status": "ok"})
        elif self.path == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": "Qwen-Image-2.1"}]})
        elif self.path == "/sdapi/v1/loras":
            self._json(200, [{"name": "cinema_style", "alias": "cinema_style", "default_scale": 0.8, "metadata": {"format": "peft", "rank": "16-16"}}])
        else:
            self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(n)
        if self.path == "/v1/images/edits":
            MockGufoHandler.last_edit_body = body
            MockGufoHandler.last_edit_ct = self.headers.get("Content-Type", "")
            if b'name="mask"' in body:
                self._json(400, {"error": {"message": "mask uploads are unsupported"}})
                return
            self._json(200, {"data": [{"b64_json": base64.b64encode(TINY_PNG).decode()}]})
        elif self.path == "/v1/images/generations":
            MockGufoHandler.last_gen_payload = json.loads(body)
            self._json(200, {"data": [{"b64_json": base64.b64encode(TINY_PNG).decode()}]})
        else:
            self._json(404, {"error": {"message": "unknown"}})


def main():
    mock = ThreadingHTTPServer(("127.0.0.1", 0), MockGufoHandler)
    mock_port = mock.server_address[1]
    mock_url = f"http://127.0.0.1:{mock_port}"
    t_mock = threading.Thread(target=mock.serve_forever, daemon=True)
    t_mock.start()

    tmp_dir = tempfile.TemporaryDirectory()
    studio = StudioServer(("127.0.0.1", 0), mock_url, outputs_dir=Path(tmp_dir.name))
    studio_port = studio.server_address[1]
    studio_url = f"http://127.0.0.1:{studio_port}"
    t_studio = threading.Thread(target=studio.serve_forever, daemon=True)
    t_studio.start()

    try:
        # 1. Index HTML
        with urllib.request.urlopen(studio_url + "/") as r:
            assert r.status == 200
            html = r.read().decode("utf-8")
            assert "Gufo Image Studio" in html and "image[]" in html and "outpaint" in html

        # 2. Models & LoRAs proxy
        with urllib.request.urlopen(studio_url + "/api/models") as r:
            data = json.loads(r.read())
            assert data["data"][0]["id"] == "Qwen-Image-2.1"
        with urllib.request.urlopen(studio_url + "/api/loras") as r:
            loras = json.loads(r.read())
            assert loras[0]["name"] == "cinema_style" and loras[0]["default_scale"] == 0.8

        # 3. Multipart /api/edit with 2 image[] parts (original + mask)
        boundary = "----testbound123"
        mp = (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nReplace masked area\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"size\"\r\n\r\n1024x1024\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"image[]\"; filename=\"original.png\"\r\n"
            f"Content-Type: image/png\r\n\r\n"
        ).encode() + TINY_PNG + (
            f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"image[]\"; filename=\"mask.png\"\r\n"
            f"Content-Type: image/png\r\n\r\n"
        ).encode() + TINY_PNG + f"\r\n--{boundary}--\r\n".encode()

        req = urllib.request.Request(
            studio_url + "/api/edit",
            data=mp,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "X-Gufo-Url": mock_url,
            },
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            assert r.status == 200
            res = json.loads(r.read())
            assert base64.b64decode(res["data"][0]["b64_json"]) == TINY_PNG
        assert MockGufoHandler.last_edit_body.count(b'name="image[]"') == 2
        assert b'name="mask"' not in MockGufoHandler.last_edit_body

        # 4. JSON /api/generate
        req = urllib.request.Request(
            studio_url + "/api/generate",
            data=json.dumps({"prompt": "A red cube", "size": "1024x1024"}).encode(),
            headers={"Content-Type": "application/json", "X-Gufo-Url": mock_url},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            assert r.status == 200
            assert MockGufoHandler.last_gen_payload["prompt"] == "A red cube"

        # 5. Persistent gallery save & fetch
        save_req = urllib.request.Request(
            studio_url + "/api/save",
            data=json.dumps({
                "b64_png": "data:image/png;base64," + base64.b64encode(TINY_PNG).decode(),
                "prompt": "outpaint test",
                "mode": "outpaint",
                "size": "1280x768",
                "seed": 42,
                "elapsed": 12.3,
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(save_req) as r:
            saved = json.loads(r.read())
            assert saved["filename"].endswith("-outpaint.png")
        with urllib.request.urlopen(studio_url + "/api/gallery") as r:
            gal = json.loads(r.read())
            assert len(gal["items"]) == 1 and gal["items"][0]["mode"] == "outpaint"
        with urllib.request.urlopen(studio_url + saved["url"]) as r:
            assert r.read() == TINY_PNG

        # 6. Unreachable upstream -> clean 502 JSON
        req = urllib.request.Request(
            studio_url + "/api/models",
            headers={"X-Gufo-Url": "http://127.0.0.1:1"},
        )
        try:
            urllib.request.urlopen(req)
            raise AssertionError("Expected 502")
        except urllib.error.HTTPError as e:
            assert e.code == HTTPStatus.BAD_GATEWAY
            err = json.loads(e.read())
            assert "Gufo unreachable" in err["error"]["message"]

        print("ALL Gufo Image Studio proxy, gallery & contract tests PASSED!")
    finally:
        studio.shutdown()
        mock.shutdown()
        tmp_dir.cleanup()


if __name__ == "__main__":
    main()
