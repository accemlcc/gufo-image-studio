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
    last_chat_payload: dict = {}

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
        elif self.path == "/v1/videos/vid_001":
            self._json(200, {"id": "vid_001", "status": "completed", "progress": 100, "size": "512x512", "seconds": 5})
        elif self.path == "/v1/videos/vid_001/content":
            mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(len(mp4)))
            self.end_headers()
            self.wfile.write(mp4)
        else:
            self._json(404, {"error": {"message": "not found"}})

    def do_DELETE(self):
        if self.path == "/v1/videos/vid_001":
            self._json(200, {"id": "vid_001", "status": "cancelled"})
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
        elif self.path == "/v1/videos":
            MockGufoHandler.last_video_payload = json.loads(body)
            self._json(200, {"id": "vid_001", "status": "queued", "progress": 0, "size": "512x512", "seconds": 5})
        elif self.path == "/v1/chat/completions":
            MockGufoHandler.last_chat_payload = json.loads(body)
            self._json(200, {
                "model": MockGufoHandler.last_chat_payload.get("model", "mock-llm"),
                "choices": [{"message": {"content": '<think>drafting</think>\n"A moody 1950s black-and-white street scene in the rain."'}}],
            })
        else:
            self._json(404, {"error": {"message": "unknown"}})


class MockUnslothHandler(BaseHTTPRequestHandler):
    last_gen_payload: dict = {}
    last_auth: str = ""
    last_loras_path: str = ""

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
        MockUnslothHandler.last_auth = self.headers.get("Authorization", "")
        if self.headers.get("Authorization") == "Bearer bad-token":
            self._json(401, {"detail": "Invalid token"})
            return
        if self.path == "/api/inference/images/status":
            self._json(200, {
                "loaded": True,
                "repo_id": "krea/krea-2-turbo",
                "family": "krea-2",
                "generation_defaults": {"steps": 8, "guidance": 0.0},
            })
        elif self.path.startswith("/api/models/diffusion-loras"):
            MockUnslothHandler.last_loras_path = self.path
            self._json(200, {
                "loras": [{
                    "id": "fantasy_krea_v1",
                    "display_name": "Fantasy Style v1",
                    "source": "local",
                    "format": "safetensors",
                    "weight_default": 0.9,
                }]
            })
        elif self.path == "/api/inference/images/gallery/img_001/file":
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(TINY_PNG)))
            self.end_headers()
            self.wfile.write(TINY_PNG)
        else:
            self._json(404, {"detail": f"not found: {self.path}"})

    def do_POST(self):
        MockUnslothHandler.last_auth = self.headers.get("Authorization", "")
        n = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(n)
        if self.path == "/api/inference/images/generate":
            MockUnslothHandler.last_gen_payload = json.loads(body)
            self._json(200, {
                "images": [{
                    "id": "img_001",
                    "url": "/api/inference/images/gallery/img_001/file",
                    "seed": MockUnslothHandler.last_gen_payload.get("seed", 123),
                }]
            })
        else:
            self._json(404, {"detail": "unknown"})


def main():
    mock = ThreadingHTTPServer(("127.0.0.1", 0), MockGufoHandler)
    mock_port = mock.server_address[1]
    mock_url = f"http://127.0.0.1:{mock_port}"
    t_mock = threading.Thread(target=mock.serve_forever, daemon=True)
    t_mock.start()

    unsloth_mock = ThreadingHTTPServer(("127.0.0.1", 0), MockUnslothHandler)
    unsloth_url = f"http://127.0.0.1:{unsloth_mock.server_address[1]}"
    threading.Thread(target=unsloth_mock.serve_forever, daemon=True).start()

    tmp_dir = tempfile.TemporaryDirectory()
    studio = StudioServer(("127.0.0.1", 0), mock_url, outputs_dir=Path(tmp_dir.name), default_unsloth_url=unsloth_url)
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

        # 7. Unsloth Studio adapter: models, LoRAs, generate, outpaint edit, auth error
        u_hdrs = {
            "X-Backend-Type": "unsloth",
            "X-Gufo-Url": unsloth_url,
            "X-Backend-Token": "test-key-123",
        }
        with urllib.request.urlopen(urllib.request.Request(studio_url + "/api/models", headers=u_hdrs)) as r:
            udata = json.loads(r.read())
            assert udata["data"][0]["id"] == "krea/krea-2-turbo"
            assert udata["unsloth_status"]["family"] == "krea-2"
            assert udata["unsloth_status"]["defaults"]["steps"] == 8
            assert MockUnslothHandler.last_auth == "Bearer test-key-123"

        with urllib.request.urlopen(urllib.request.Request(studio_url + "/api/loras", headers=u_hdrs)) as r:
            uloras = json.loads(r.read())
            assert MockUnslothHandler.last_loras_path == "/api/models/diffusion-loras?family=krea-2"
            assert uloras[0]["name"] == "fantasy_krea_v1"
            assert uloras[0]["alias"] == "Fantasy Style v1"
            assert uloras[0]["recommended_scale"] == 0.9

        req = urllib.request.Request(
            studio_url + "/api/generate",
            data=json.dumps({
                "prompt": "A dragon over snowy mountains",
                "size": "1280x768",
                "steps": 8,
                "guidance_scale": 0.0,
                "n": 1,
                "seed": 77,
                "loras": [{"name": "fantasy_krea_v1", "scale": 0.85}],
                "reference_images": ["data:image/png;base64," + base64.b64encode(TINY_PNG).decode()],
            }).encode(),
            headers={**u_hdrs, "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            ures = json.loads(r.read())
            assert base64.b64decode(ures["data"][0]["b64_json"]) == TINY_PNG
            ug = MockUnslothHandler.last_gen_payload
            assert ug["width"] == 1280 and ug["height"] == 768 and ug["steps"] == 8
            assert ug["guidance"] == 0.0 and ug["batch_size"] == 1 and ug["seed"] == 77
            assert ug["loras"] == [{"id": "fantasy_krea_v1", "weight": 0.85}]

        mp_outpaint = (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nExtend forest\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"size\"\r\n\r\n1280x1024\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"edit_mode\"\r\n\r\noutpaint\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"image[]\"; filename=\"original.png\"\r\n"
            f"Content-Type: image/png\r\n\r\n"
        ).encode() + TINY_PNG + (
            f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"image[]\"; filename=\"mask.png\"\r\n"
            f"Content-Type: image/png\r\n\r\n"
        ).encode() + TINY_PNG + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(
            studio_url + "/api/edit",
            data=mp_outpaint,
            headers={**u_hdrs, "Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            ures = json.loads(r.read())
            assert base64.b64decode(ures["data"][0]["b64_json"]) == TINY_PNG
            ue = MockUnslothHandler.last_gen_payload
            assert ue["workflow"] == "outpaint" and ue["strength"] == 1.0
            assert ue["init_image"].startswith("data:image/png;base64,")
            assert ue["mask_image"].startswith("data:image/png;base64,")

        try:
            urllib.request.urlopen(urllib.request.Request(
                studio_url + "/api/models",
                headers={**u_hdrs, "X-Backend-Token": "bad-token"},
            ))
            raise AssertionError("Expected 401")
        except urllib.error.HTTPError as e:
            assert e.code == 401
            err = json.loads(e.read())
            assert "Unsloth Studio auth required" in err["error"]["message"]

        with urllib.request.urlopen(studio_url + "/health") as r:
            assert r.status == 200 and json.loads(r.read())["status"] == "ok"

        # 6. LLM Prompt Enhancer proxy (/api/llm/models + /api/llm/enhance, incl. /v1 normalization, <think> strip & Vision)
        llm_hdrs = {"X-Llm-Url": mock_url + "/v1"}
        with urllib.request.urlopen(urllib.request.Request(studio_url + "/api/llm/models", headers=llm_hdrs)) as r:
            lmodels = json.loads(r.read())
            assert lmodels["data"][0]["id"] == "Qwen-Image-2.1"

        enh_req = urllib.request.Request(
            studio_url + "/api/llm/enhance",
            data=json.dumps({
                "prompt": "eine dunkle gasse im regen",
                "mode": "full_edit",
                "style_id": "bw_50s",
                "style_prompt": "Classic 1950s B&W film",
                "custom_style": "wet cobblestones",
                "image_b64": "data:image/png;base64," + base64.b64encode(TINY_PNG).decode(),
            }).encode(),
            headers={**llm_hdrs, "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(enh_req) as r:
            eres = json.loads(r.read())
            assert eres["enhanced"] == "A moody 1950s black-and-white street scene in the rain.", eres
            cp = MockGufoHandler.last_chat_payload
            assert cp["reasoning_effort"] == "none"
            assert isinstance(cp["messages"][1]["content"], list)
            assert cp["messages"][1]["content"][0]["type"] == "image_url"
            assert "wet cobblestones" in cp["messages"][1]["content"][1]["text"]

        # 7. Video proxy, persistence & MP4 Range serving
        vid_hdrs = {"X-Video-Url": mock_url}
        with urllib.request.urlopen(urllib.request.Request(studio_url + "/api/video/health", headers=vid_hdrs)) as r:
            assert json.loads(r.read())["status"] == "ok"
        vgen_req = urllib.request.Request(
            studio_url + "/api/video/generate",
            data=json.dumps({
                "model": "minimax-h3-fast",
                "prompt": "A red fox in snow",
                "size": "512x512",
                "seconds": 5,
                "gufo": {"seed": 42},
            }).encode(),
            headers={**vid_hdrs, "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(vgen_req) as r:
            vjob = json.loads(r.read())
            assert vjob["id"] == "vid_001"
            assert MockGufoHandler.last_video_payload["gufo"]["seed"] == 42

        with urllib.request.urlopen(urllib.request.Request(studio_url + "/api/video/jobs/vid_001", headers=vid_hdrs)) as r:
            assert json.loads(r.read())["status"] == "completed"

        vsave_req = urllib.request.Request(
            studio_url + "/api/video/jobs/vid_001/save",
            data=json.dumps({"prompt": "A red fox in snow", "model": "minimax-h3-fast", "size": "512x512", "seconds": 5, "seed": 42, "elapsed": 12.3}).encode(),
            headers={**vid_hdrs, "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(vsave_req) as r:
            vsaved = json.loads(r.read())
            assert vsaved["filename"].endswith(".mp4")

        with urllib.request.urlopen(studio_url + "/api/video/gallery") as r:
            vg = json.loads(r.read())
            assert len(vg["items"]) == 1 and vg["items"][0]["filename"] == vsaved["filename"]

        range_req = urllib.request.Request(studio_url + vsaved["url"], headers={"Range": "bytes=0-7"})
        with urllib.request.urlopen(range_req) as r:
            assert r.status == 206 and len(r.read()) == 8

        vdel_req = urllib.request.Request(studio_url + "/api/video/jobs/vid_001", headers=vid_hdrs, method="DELETE")
        with urllib.request.urlopen(vdel_req) as r:
            assert json.loads(r.read())["status"] == "cancelled"

        # Video last-frame + stitch contract tests
        import shutil, subprocess
        bad_lf_req = urllib.request.Request(
            f"{studio_url}/api/video/last-frame",
            data=json.dumps({"filename": "../secret.mp4"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad_lf_req)
            assert False, "expected HTTP 400"
        except urllib.error.HTTPError as exc:
            assert exc.code == 400, exc.code

        if shutil.which("ffmpeg") and shutil.which("ffprobe"):
            out_dir = Path(tmp_dir.name)
            mp4_a = out_dir / "20261214-000001-000-video.mp4"
            mp4_b = out_dir / "20261214-000002-000-video.mp4"
            for mp4, color in ((mp4_a, "red"), (mp4_b, "blue")):
                subprocess.run([
                    "ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c={color}:s=64x64:d=0.5:r=24",
                    "-f", "lavfi", "-i", "anullsrc=r=32000:cl=stereo", "-t", "0.5",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(mp4),
                ], capture_output=True, check=True)
            lf_req = urllib.request.Request(
                f"{studio_url}/api/video/last-frame",
                data=json.dumps({"filename": mp4_a.name}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(lf_req) as r:
                lf_json = json.loads(r.read())
                assert lf_json["data_url"].startswith("data:image/png;base64,"), lf_json
                assert lf_json["frames"] == 12, lf_json

            st_req = urllib.request.Request(
                f"{studio_url}/api/video/stitch",
                data=json.dumps({"first": mp4_a.name, "second": mp4_b.name, "mode": "xfade", "fade_frames": 3}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(st_req) as r:
                st_json = json.loads(r.read())
                assert st_json["model"] == "stitch-xfade" and (out_dir / st_json["filename"]).is_file(), st_json

        print("ALL Gufo + Unsloth Studio + LLM Enhancer + Video proxy, gallery & contract tests PASSED!")
    finally:
        studio.shutdown()
        mock.shutdown()
        unsloth_mock.shutdown()
        tmp_dir.cleanup()


if __name__ == "__main__":
    main()
