#!/usr/bin/env python3
"""Local HTTP server and CORS-free proxy for Gufo Image Studio.

Zero third-party dependencies (Python 3 stdlib only). Serves the single-page
brush-inpaint & outpaint canvas UI, forwards /api/* requests to either:
  - Gufo (`gufo serve image ...`, default backend)
  - Unsloth Studio (`POST /api/inference/images/generate`, Krea 2 / FLUX 3 / etc.)
and persists generated PNGs to ./outputs/ so results survive browser reloads.
"""

from __future__ import annotations

import argparse
import base64
import email.parser
import email.policy
import http.client
import json
import os
import re
import shutil
import subprocess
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
DEFAULT_UNSLOTH_URL = os.environ.get("UNSLOTH_STUDIO_URL", "http://127.0.0.1:8888")
DEFAULT_LLM_URL = os.environ.get("GUFO_LLM_URL", "http://127.0.0.1:8101")
DEFAULT_VIDEO_URL = os.environ.get("GUFO_VIDEO_URL", "http://127.0.0.1:8099")
PROXY_TIMEOUT_S = int(os.environ.get("GUFO_IMAGE_TIMEOUT", "900"))
LLM_TIMEOUT_S = int(os.environ.get("GUFO_LLM_TIMEOUT", "60"))
MAX_BODY_BYTES = 48 * 1024 * 1024  # 48 MiB
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def normalize_gufo_url(raw: str | None) -> str:
    url = (raw or DEFAULT_GUFO_URL).strip().rstrip("/")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid backend URL: {raw!r}")
    return url


def normalize_llm_url(raw: str | None) -> str:
    url = (raw or DEFAULT_LLM_URL).strip().rstrip("/")
    for suffix in ("/v1/chat/completions", "/v1/models", "/chat/completions", "/v1"):
        if url.lower().endswith(suffix):
            url = url[:-len(suffix)].rstrip("/")
            break
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid LLM URL: {raw!r}")
    return url


def clean_enhanced_prompt(text: str) -> str:
    s = THINK_BLOCK_RE.sub("", text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    s = re.sub(r"^(?:enhanced\s+prompt|image\s+prompt|prompt)\s*:\s*", "", s, flags=re.IGNORECASE).strip()
    return s


def parse_size(size_str: str | None) -> tuple[int, int]:
    if not size_str or "x" not in str(size_str).lower():
        return 1024, 1024
    parts = str(size_str).lower().split("x", 1)
    try:
        w, h = int(parts[0]), int(parts[1])
        if w >= 256 and h >= 256:
            return w, h
    except ValueError:
        pass
    return 1024, 1024


def parse_multipart_form(body: bytes, content_type: str) -> tuple[dict[str, str], list[tuple[str, str, bytes]]]:
    """Parse multipart/form-data using stdlib email.parser (no cgi module needed)."""
    raw_msg = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1") + body
    msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(raw_msg)
    fields: dict[str, str] = {}
    files: list[tuple[str, str, bytes]] = []
    if not msg.is_multipart():
        return fields, files
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition") or ""
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename is not None:
            files.append((name, filename, payload))
        else:
            fields[name] = payload.decode("utf-8", errors="replace")
    return fields, files


def map_loras_to_unsloth(loras_raw) -> list[dict] | None:
    if loras_raw is None:
        return None
    if isinstance(loras_raw, str):
        try:
            loras_raw = json.loads(loras_raw)
        except Exception:
            return None
    if not isinstance(loras_raw, list):
        return None
    out = []
    for item in loras_raw:
        if not isinstance(item, dict):
            continue
        lid = str(item.get("name") or item.get("id") or "").strip()
        if not lid:
            continue
        try:
            w = float(item.get("scale", item.get("weight", 1.0)))
        except (TypeError, ValueError):
            w = 1.0
        out.append({"id": lid, "weight": max(0.0, min(2.0, round(w, 3)))})
    return out


class StudioServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        addr: tuple[str, int],
        default_gufo_url: str,
        outputs_dir: Path | None = None,
        default_unsloth_url: str = DEFAULT_UNSLOTH_URL,
        default_llm_url: str = DEFAULT_LLM_URL,
        default_video_url: str = DEFAULT_VIDEO_URL,
    ):
        super().__init__(addr, StudioHandler)
        self.default_gufo_url = default_gufo_url
        self.default_unsloth_url = default_unsloth_url
        self.default_llm_url = default_llm_url
        self.default_video_url = default_video_url
        self.outputs_dir = outputs_dir or OUTPUTS_DIR
        self.outputs_dir.mkdir(parents=True, exist_ok=True)


class StudioHandler(BaseHTTPRequestHandler):
    server: StudioServer

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write(f"[gufo-image-studio] {self.address_string()} - {fmt % args}\n")

    def _send_json(self, status: int, payload) -> None:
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

    def _backend_type(self) -> str:
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        raw = (self.headers.get("X-Backend-Type") or qs.get("backend", ["gufo"])[0] or "gufo").strip().lower()
        return "unsloth" if raw == "unsloth" else "gufo"

    def _backend_token(self) -> str:
        return (self.headers.get("X-Backend-Token") or "").strip()

    def _target_url(self) -> str:
        header_url = self.headers.get("X-Gufo-Url")
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        param_url = qs.get("gufo_url", [None])[0]
        fallback = self.server.default_unsloth_url if self._backend_type() == "unsloth" else self.server.default_gufo_url
        return normalize_gufo_url(header_url or param_url or fallback)

    def _video_target_url(self) -> str:
        header_url = self.headers.get("X-Video-Url")
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        param_url = qs.get("video_url", [None])[0]
        return normalize_gufo_url(header_url or param_url or self.server.default_video_url)

    def _upstream_request(
        self,
        method: str,
        base: str,
        path: str,
        body: bytes | None = None,
        content_type: str | None = None,
        token: str = "",
    ) -> tuple[int, bytes, str]:
        url = base + path
        headers: dict[str, str] = {"Accept": "application/json, image/png, */*"}
        if content_type:
            headers["Content-Type"] = content_type
        if token:
            headers["Authorization"] = token if token.lower().startswith("bearer ") else f"Bearer {token}"
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=PROXY_TIMEOUT_S) as resp:
                return resp.status, resp.read(), resp.headers.get("Content-Type", "application/json")
        except urllib.error.HTTPError as exc:
            err_body = exc.read()
            ct = exc.headers.get("Content-Type", "application/json") if exc.headers else "application/json"
            return exc.code, err_body, ct

    def _proxy(
        self,
        method: str,
        upstream_path: str,
        body: bytes | None = None,
        content_type: str | None = None,
        base_url: str | None = None,
    ) -> None:
        try:
            base = base_url if base_url is not None else self._target_url()
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": str(exc)}})
            return

        url = base + upstream_path
        try:
            status, data, resp_ct = self._upstream_request(
                method, base, upstream_path, body=body, content_type=content_type, token=self._backend_token()
            )
            self.send_response(status)
            self.send_header("Content-Type", resp_ct)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
            self._send_json(
                HTTPStatus.BAD_GATEWAY,
                {"error": {"message": f"Gufo unreachable ({url}): {exc}"}},
            )

    # --- Unsloth Studio adapter ---

    def _unsloth_error(self, status: int, raw: bytes) -> None:
        detail = ""
        try:
            parsed = json.loads(raw.decode("utf-8", errors="replace"))
            detail = parsed.get("detail") or parsed.get("error", {}).get("message") or str(parsed)
        except Exception:
            detail = raw.decode("utf-8", errors="replace")[:300]
        if status in (401, 403):
            detail = (
                f"Unsloth Studio auth required ({detail}). "
                "Enter an Unsloth API key or enable Keyless Local Access (full) in Unsloth Studio settings."
            )
        self._send_json(status, {"error": {"message": detail}})

    def _unsloth_get_status(self, base: str, token: str) -> tuple[int, dict | None, bytes]:
        status, raw, _ = self._upstream_request("GET", base, "/api/inference/images/status", token=token)
        if status != 200:
            return status, None, raw
        try:
            return 200, json.loads(raw.decode("utf-8")), raw
        except Exception:
            return 502, None, raw

    def _handle_unsloth_models(self) -> None:
        try:
            base = self._target_url()
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": str(exc)}})
            return
        token = self._backend_token()
        try:
            status, st, raw = self._unsloth_get_status(base, token)
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
            self._send_json(
                HTTPStatus.BAD_GATEWAY,
                {"error": {"message": f"Unsloth Studio unreachable ({base}): {exc}"}},
            )
            return
        if status != 200 or st is None:
            self._unsloth_error(status, raw)
            return

        loaded = bool(st.get("loaded"))
        model_id = str(st.get("repo_id") or st.get("model_path") or st.get("family") or "").strip()
        family = str(st.get("family") or "").strip()
        defaults = st.get("generation_defaults") or {}
        data = []
        if loaded and model_id:
            data.append({"id": model_id, "family": family, "defaults": defaults})
        self._send_json(
            HTTPStatus.OK,
            {
                "object": "list",
                "data": data,
                "unsloth_status": {
                    "loaded": loaded,
                    "model": model_id,
                    "family": family,
                    "defaults": defaults,
                },
            },
        )

    def _handle_unsloth_loras(self) -> None:
        try:
            base = self._target_url()
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": str(exc)}})
            return
        token = self._backend_token()
        try:
            st_code, st, _ = self._unsloth_get_status(base, token)
            family = str((st or {}).get("family") or "").strip() if st_code == 200 else ""
            q = f"?family={urllib.parse.quote(family)}" if family else ""
            code, raw, _ = self._upstream_request("GET", base, f"/api/models/diffusion-loras{q}", token=token)
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
            self._send_json(
                HTTPStatus.BAD_GATEWAY,
                {"error": {"message": f"Unsloth Studio unreachable ({base}): {exc}"}},
            )
            return
        if code != 200:
            self._unsloth_error(code, raw)
            return

        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_json(HTTPStatus.OK, [])
            return

        out = []
        for item in payload.get("loras") or []:
            lid = str(item.get("id") or "").strip()
            if not lid:
                continue
            wd = item.get("weight_default")
            out.append({
                "name": lid,
                "alias": str(item.get("display_name") or lid),
                "default_scale": None,
                "recommended_scale": float(wd) if isinstance(wd, (int, float)) else 0.8,
                "metadata": {
                    "format": str(item.get("format") or ""),
                    "rank": str(item.get("source") or ""),
                },
            })
        self._send_json(HTTPStatus.OK, out)

    def _unsloth_run_generate(self, req_payload: dict) -> None:
        try:
            base = self._target_url()
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": str(exc)}})
            return
        token = self._backend_token()
        encoded = json.dumps(req_payload).encode("utf-8")
        try:
            code, raw, _ = self._upstream_request(
                "POST",
                base,
                "/api/inference/images/generate",
                body=encoded,
                content_type="application/json",
                token=token,
            )
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
            self._send_json(
                HTTPStatus.BAD_GATEWAY,
                {"error": {"message": f"Unsloth Studio unreachable ({base}): {exc}"}},
            )
            return
        if code != 200:
            self._unsloth_error(code, raw)
            return

        try:
            resp = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_GATEWAY, {"error": {"message": f"Invalid Unsloth JSON: {exc}"}})
            return

        images = resp.get("images") or []
        if not images:
            self._send_json(HTTPStatus.BAD_GATEWAY, {"error": {"message": "Unsloth Studio returned no images"}})
            return

        out_data = []
        for img in images:
            img_url = str(img.get("url") or "").strip()
            if not img_url:
                continue
            fetch_path = img_url if img_url.startswith("/") else f"/{img_url}"
            try:
                fcode, png_bytes, _ = self._upstream_request("GET", base, fetch_path, token=token)
            except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
                self._send_json(
                    HTTPStatus.BAD_GATEWAY,
                    {"error": {"message": f"Failed to fetch image from Unsloth ({fetch_path}): {exc}"}},
                )
                return
            if fcode != 200:
                self._unsloth_error(fcode, png_bytes)
                return
            entry: dict = {"b64_json": base64.b64encode(png_bytes).decode("ascii")}
            if img.get("seed") is not None:
                entry["seed"] = img["seed"]
            out_data.append(entry)

        self._send_json(HTTPStatus.OK, {"data": out_data})

    def _handle_unsloth_generate(self, body: bytes) -> None:
        try:
            src = json.loads(body.decode("utf-8"))
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": f"Invalid JSON: {exc}"}})
            return

        w, h = parse_size(src.get("size"))
        req: dict = {
            "prompt": str(src.get("prompt") or "").strip(),
            "width": w,
            "height": h,
        }
        if not req["prompt"]:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Prompt is required"}})
            return
        if src.get("negative_prompt"):
            req["negative_prompt"] = str(src["negative_prompt"])
        if src.get("steps") is not None:
            req["steps"] = int(src["steps"])
        if src.get("guidance_scale") is not None:
            req["guidance"] = float(src["guidance_scale"])
        if src.get("seed") is not None:
            req["seed"] = int(src["seed"])
        if src.get("n") is not None:
            req["batch_size"] = max(1, min(32, int(src["n"])))
        loras = map_loras_to_unsloth(src.get("loras"))
        if loras is not None:
            req["loras"] = loras
        refs = src.get("reference_images")
        if isinstance(refs, list) and refs:
            req["reference_images"] = [str(r) for r in refs[:9] if isinstance(r, str) and r.startswith("data:image/")]
        self._unsloth_run_generate(req)

    def _handle_unsloth_edit(self, body: bytes, content_type: str) -> None:
        fields, files = parse_multipart_form(body, content_type)
        prompt = str(fields.get("prompt") or "").strip()
        if not prompt:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Prompt is required"}})
            return
        if not files:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Source image is required"}})
            return

        w, h = parse_size(fields.get("size"))
        req: dict = {
            "prompt": prompt,
            "width": w,
            "height": h,
        }
        if fields.get("negative_prompt"):
            req["negative_prompt"] = fields["negative_prompt"]
        if fields.get("steps"):
            req["steps"] = int(fields["steps"])
        if fields.get("guidance_scale"):
            req["guidance"] = float(fields["guidance_scale"])
        if fields.get("seed"):
            req["seed"] = int(fields["seed"])
        if fields.get("n"):
            req["batch_size"] = max(1, min(32, int(fields["n"])))
        loras = map_loras_to_unsloth(fields.get("loras"))
        if loras is not None:
            req["loras"] = loras

        # Separate primary image, mask (if uploaded as mask.png), and extra reference images.
        init_bytes: bytes | None = None
        mask_bytes: bytes | None = None
        extra_refs: list[bytes] = []
        for _fname_field, filename, raw in files:
            low = filename.lower()
            if low == "mask.png" and mask_bytes is None:
                mask_bytes = raw
            elif init_bytes is None:
                init_bytes = raw
            else:
                extra_refs.append(raw)

        if init_bytes is None:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Source image missing"}})
            return

        req["init_image"] = "data:image/png;base64," + base64.b64encode(init_bytes).decode("ascii")
        edit_mode = str(fields.get("edit_mode") or "").strip().lower()
        if mask_bytes is not None:
            req["mask_image"] = "data:image/png;base64," + base64.b64encode(mask_bytes).decode("ascii")
            req["strength"] = 1.0 if edit_mode == "outpaint" else 0.92
            if edit_mode == "outpaint":
                req["workflow"] = "outpaint"
        else:
            req["workflow"] = "edit"
            if extra_refs:
                req["reference_images"] = [
                    "data:image/png;base64," + base64.b64encode(r).decode("ascii")
                    for r in extra_refs[:9]
                ]

        self._unsloth_run_generate(req)

    # --- Gallery & static ---

    def _handle_video_gallery_list(self) -> None:
        items = []
        videos = sorted(
            self.server.outputs_dir.glob("*.mp4"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:40]
        for vid in videos:
            meta_path = vid.with_suffix(".json")
            meta = {}
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text("utf-8"))
                except Exception:
                    meta = {}
            items.append({
                "filename": vid.name,
                "url": f"/outputs/{vid.name}",
                "prompt": meta.get("prompt", ""),
                "model": meta.get("model", ""),
                "size": meta.get("size", ""),
                "seconds": meta.get("seconds"),
                "seed": meta.get("seed"),
                "elapsed": meta.get("elapsed", 0.0),
                "bytes": vid.stat().st_size,
                "created_at": meta.get("created_at", int(vid.stat().st_mtime)),
            })
        self._send_json(HTTPStatus.OK, {"items": items})

    def _handle_video_save(self, job_id: str) -> None:
        if not SAFE_NAME_RE.match(job_id):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Invalid job ID"}})
            return
        body = self._read_body()
        meta_req = {}
        if body:
            try:
                meta_req = json.loads(body.decode("utf-8"))
            except Exception:
                meta_req = {}
        try:
            base = self._video_target_url()
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": str(exc)}})
            return
        try:
            status, data, resp_ct = self._upstream_request("GET", base, f"/v1/videos/{job_id}/content")
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
            self._send_json(HTTPStatus.BAD_GATEWAY, {"error": {"message": f"Video server unreachable: {exc}"}})
            return
        if status >= 400:
            self.send_response(status)
            self.send_header("Content-Type", resp_ct)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        ext = ".ppm" if "ppm" in resp_ct.lower() else ".mp4"
        ts = time.strftime("%Y%m%d-%H%M%S")
        ms = int((time.time() % 1) * 1000)
        stem = f"{ts}-{ms:03d}-video"
        vid_path = self.server.outputs_dir / f"{stem}{ext}"
        vid_path.write_bytes(data)
        meta = {
            "job_id": job_id,
            "prompt": str(meta_req.get("prompt", ""))[:2000],
            "model": str(meta_req.get("model", "")),
            "size": str(meta_req.get("size", "")),
            "seconds": meta_req.get("seconds"),
            "seed": meta_req.get("seed"),
            "elapsed": meta_req.get("elapsed", 0.0),
            "bytes": len(data),
            "created_at": int(time.time()),
        }
        vid_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self._send_json(
            HTTPStatus.OK,
            {
                "filename": vid_path.name,
                "url": f"/outputs/{vid_path.name}",
                "bytes": len(data),
                **meta,
            },
        )

    def _resolve_output_mp4(self, filename: str) -> Path:
        if not filename or not SAFE_NAME_RE.match(filename) or not filename.endswith(".mp4"):
            raise ValueError("Invalid MP4 filename")
        root = self.server.outputs_dir.resolve()
        target = (root / filename).resolve()
        if target.parent != root or not target.is_file():
            raise FileNotFoundError(f"Video not found: {filename}")
        return target

    @staticmethod
    def _probe_video(path: Path) -> dict:
        ffprobe = shutil.which("ffprobe")
        if not ffprobe:
            raise RuntimeError("ffprobe not installed")
        proc = subprocess.run(
            [
                ffprobe, "-v", "error", "-count_frames",
                "-show_entries", "stream=codec_type,width,height,r_frame_rate,nb_read_frames",
                "-of", "json", str(path),
            ],
            capture_output=True, text=True, check=True, timeout=30,
        )
        info = json.loads(proc.stdout or "{}")
        streams = info.get("streams") or []
        v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        if not v_stream:
            raise RuntimeError(f"No video stream in {path.name}")
        has_audio = any(s.get("codec_type") == "audio" for s in streams)
        rate_str = str(v_stream.get("r_frame_rate") or "24/1")
        if "/" in rate_str:
            num, den = rate_str.split("/", 1)
            fps = float(num) / max(1.0, float(den))
        else:
            fps = float(rate_str)
        if fps <= 0:
            fps = 24.0
        n_frames = int(v_stream.get("nb_read_frames") or 0)
        return {
            "width": int(v_stream.get("width") or 512),
            "height": int(v_stream.get("height") or 512),
            "fps": fps,
            "frames": n_frames,
            "has_audio": has_audio,
        }

    def _handle_video_last_frame(self) -> None:
        body = self._read_body()
        if body is None:
            return
        try:
            req = json.loads(body.decode("utf-8"))
            target = self._resolve_output_mp4(str(req.get("filename", "")))
        except (json.JSONDecodeError, ValueError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": str(exc)}})
            return
        except FileNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": str(exc)}})
            return
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": "ffmpeg not installed"}})
            return
        try:
            meta = self._probe_video(target)
            n_frames = meta["frames"]
            if n_frames < 1:
                raise RuntimeError("Video has 0 frames")
            proc = subprocess.run(
                [
                    ffmpeg, "-v", "error", "-i", str(target),
                    "-vf", f"select='eq(n,{n_frames - 1})'",
                    "-fps_mode", "passthrough", "-frames:v", "1",
                    "-f", "image2pipe", "-vcodec", "png", "-",
                ],
                capture_output=True, check=True, timeout=30,
            )
            b64 = base64.b64encode(proc.stdout).decode("ascii")
            self._send_json(
                HTTPStatus.OK,
                {
                    "data_url": f"data:image/png;base64,{b64}",
                    "frames": n_frames,
                    "width": meta["width"],
                    "height": meta["height"],
                },
            )
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": f"Last-frame extract failed: {exc}"}})

    def _handle_video_stitch(self) -> None:
        body = self._read_body()
        if body is None:
            return
        try:
            req = json.loads(body.decode("utf-8"))
            first_path = self._resolve_output_mp4(str(req.get("first", "")))
            second_path = self._resolve_output_mp4(str(req.get("second", "")))
            mode = str(req.get("mode", "xfade")).lower()
            if mode not in ("xfade", "cut"):
                raise ValueError("mode must be 'xfade' or 'cut'")
            fade_frames = int(req.get("fade_frames", 3))
            if fade_frames < 1 or fade_frames > 24:
                raise ValueError("fade_frames must be 1..24")
        except (json.JSONDecodeError, ValueError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": str(exc)}})
            return
        except FileNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": str(exc)}})
            return
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": "ffmpeg not installed"}})
            return
        t0 = time.monotonic()
        try:
            m1 = self._probe_video(first_path)
            m2 = self._probe_video(second_path)
            if m1["frames"] < fade_frames + 1 or m2["frames"] < fade_frames + 1:
                raise RuntimeError("Clips are too short to stitch")
            fps = m1["fps"] or 24.0
            w, h = m1["width"], m1["height"]
            scale_pad = f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,format=yuv420p,fps={fps:g},setsar=1,setpts=PTS-STARTPTS"
            if mode == "xfade":
                fade_s = fade_frames / fps
                offset_s = (m1["frames"] - fade_frames) / fps
                v_filter = (
                    f"[0:v]{scale_pad}[v0];"
                    f"[1:v]{scale_pad}[v1];"
                    f"[v0][v1]xfade=transition=fade:duration={fade_s:.4f}:offset={offset_s:.4f}[outv]"
                )
                out_frames = m1["frames"] + m2["frames"] - fade_frames
                audio_fade_s = fade_s
            else:
                v_filter = (
                    f"[0:v]{scale_pad}[v0];"
                    f"[1:v]{scale_pad},trim=start_frame=1,setpts=PTS-STARTPTS[v1];"
                    f"[v0][v1]concat=n=2:v=1:a=0[outv]"
                )
                out_frames = m1["frames"] + m2["frames"] - 1
                audio_fade_s = 0.12

            cmd = [ffmpeg, "-y", "-i", str(first_path), "-i", str(second_path)]
            if m1["has_audio"] and m2["has_audio"]:
                fc = f"{v_filter};[0:a][1:a]acrossfade=d={audio_fade_s:.4f}:c1=tri:c2=tri[outa]"
                cmd += ["-filter_complex", fc, "-map", "[outv]", "-map", "[outa]", "-c:a", "aac", "-b:a", "192k"]
            else:
                cmd += ["-filter_complex", v_filter, "-map", "[outv]", "-an"]

            ts = time.strftime("%Y%m%d-%H%M%S")
            ms = int((time.time() % 1) * 1000)
            vid_path = self.server.outputs_dir / f"{ts}-{ms:03d}-video.mp4"
            cmd += ["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(vid_path)]
            subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=120)

            meta1_path = first_path.with_suffix(".json")
            meta1 = json.loads(meta1_path.read_text("utf-8")) if meta1_path.is_file() else {}
            elapsed = round(time.monotonic() - t0, 1)
            total_sec = round(out_frames / fps, 1)
            raw_bytes = vid_path.stat().st_size
            meta = {
                "job_id": f"stitch_{ts}",
                "prompt": str(meta1.get("prompt", ""))[:2000],
                "model": f"stitch-{mode}",
                "size": f"{w}x{h}",
                "seconds": total_sec,
                "seed": meta1.get("seed"),
                "elapsed": elapsed,
                "bytes": raw_bytes,
                "created_at": int(time.time()),
            }
            vid_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            self._send_json(
                HTTPStatus.OK,
                {
                    "filename": vid_path.name,
                    "url": f"/outputs/{vid_path.name}",
                    **meta,
                },
            )
        except subprocess.CalledProcessError as exc:
            msg = (exc.stderr or str(exc))[-300:]
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": f"ffmpeg stitch failed: {msg}"}})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": f"Video stitch failed: {exc}"}})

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

    # --- OpenAI-compatible Local/LAN LLM Prompt Enhancer ---

    def _llm_url(self) -> str:
        return normalize_llm_url(self.headers.get("X-Llm-Url") or self.server.default_llm_url)

    def _llm_request(self, method: str, path: str, payload: dict | None = None, timeout: int = LLM_TIMEOUT_S) -> tuple[int, dict | str]:
        base = self._llm_url()
        url = base + path
        headers = {"Accept": "application/json"}
        tok = (self.headers.get("X-Llm-Token") or "").strip()
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        body = None
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                try:
                    return resp.status, json.loads(raw)
                except json.JSONDecodeError:
                    return resp.status, raw
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                return exc.code, json.loads(raw)
            except json.JSONDecodeError:
                return exc.code, raw

    def _handle_llm_models(self) -> None:
        try:
            status, data = self._llm_request("GET", "/v1/models", timeout=10)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": str(exc)}})
            return
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
            self._send_json(HTTPStatus.BAD_GATEWAY, {"error": {"message": f"LLM server unreachable: {exc}"}})
            return
        if status >= 400:
            msg = data.get("error", {}).get("message") if isinstance(data, dict) else str(data)[:300]
            self._send_json(status, {"error": {"message": msg or f"HTTP {status}"}})
            return
        self._send_json(HTTPStatus.OK, data if isinstance(data, dict) else {"data": []})

    def _handle_llm_enhance(self) -> None:
        body = self._read_body()
        if body is None:
            return
        try:
            req = json.loads(body.decode("utf-8"))
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": f"Invalid JSON: {exc}"}})
            return

        user_prompt = str(req.get("prompt") or "").strip()
        mode = str(req.get("mode") or "generate").strip().lower()
        style_id = str(req.get("style_id") or "natural").strip().lower()
        style_prompt = str(req.get("style_prompt") or "").strip()
        custom_style = str(req.get("custom_style") or "").strip()
        model = str(req.get("model") or "").strip()
        image_b64 = str(req.get("image_b64") or "").strip()
        if image_b64 and not image_b64.startswith("data:image/"):
            image_b64 = ""

        if not user_prompt and mode != "outpaint":
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Prompt is empty"}})
            return

        t0 = time.monotonic()
        try:
            if not model:
                m_status, m_data = self._llm_request("GET", "/v1/models", timeout=10)
                if m_status == 200 and isinstance(m_data, dict):
                    models = [m.get("id") for m in (m_data.get("data") or []) if isinstance(m, dict) and m.get("id")]
                    if models:
                        model = str(models[0])
            if not model:
                model = "default"

            if style_id == "translate_en":
                sys_prompt = (
                    "You are a precise translator for AI image generation prompts. "
                    "Translate the user's input from any language into clear, natural English. "
                    "Preserve the exact intent without adding extra style buzzwords. "
                    "Output ONLY the final English prompt text — no quotes, no markdown, no explanations."
                )
            elif mode == "video":
                sys_prompt = (
                    "You are an expert prompt writer for AI text-to-video and image-to-video models (MiniMax H3). "
                    "Turn the user's idea (in any language) into ONE cohesive, vivid English video prompt (2-4 sentences). "
                    "Describe natural subject motion over time, camera movement, lighting, atmosphere, environment, "
                    "and subtle ambient sound/action cues. Keep motion physically plausible and avoid generic buzzword lists. "
                    "Output ONLY the final English prompt — no quotes, no markdown, no preamble."
                )
            elif mode in ("outpaint", "orig_plus_mask", "annotated", "full_edit"):
                sys_prompt = (
                    "You are an expert prompt writer for AI image editing and outpainting models (FLUX, Qwen-Image, Krea). "
                    "Turn the user's request (in any language) into ONE concise, vivid English edit/outpaint instruction "
                    "(2-4 sentences). Preserve what should remain unchanged, describe lighting, perspective, materials, "
                    "and seamless integration with the existing scene. "
                    "If an image is attached, carefully match its lighting, lens, palette, and environment. "
                    "Output ONLY the final English prompt — no quotes, no markdown, no preamble."
                )
            else:
                sys_prompt = (
                    "You are an expert prompt writer for local AI image generators (FLUX, Krea 2, Qwen-Image). "
                    "Translate and expand the user's idea (from any language) into ONE rich, cohesive English image prompt "
                    "(2-4 sentences) with concrete visual details: subject, pose/composition, environment, lighting, "
                    "textures, mood, and camera/art medium. Avoid generic buzzword lists like '8k, trending on artstation'. "
                    "Output ONLY the final English prompt — no quotes, no markdown, no preamble."
                )

            parts = []
            if mode == "outpaint" and not user_prompt:
                parts.append("Task: Seamless outpainting continuation of the attached image.")
            else:
                parts.append(f"User idea: {user_prompt}")
            if style_prompt and style_id != "translate_en":
                parts.append(f"Style / mood filter: {style_prompt}")
            if custom_style:
                parts.append(f"Additional user style notes: {custom_style}")
            user_text = "\n".join(parts)

            if image_b64:
                user_content = [
                    {"type": "image_url", "image_url": {"url": image_b64}},
                    {"type": "text", "text": user_text},
                ]
            else:
                user_content = user_text

            chat_payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_content},
                ],
                "temperature": 0.3 if style_id == "translate_en" else 0.65,
                "max_tokens": 320,
                "reasoning_effort": "none",
            }
            status, data = self._llm_request("POST", "/v1/chat/completions", payload=chat_payload)
            if status == 400 and "reasoning_effort" in chat_payload:
                chat_payload.pop("reasoning_effort", None)
                status, data = self._llm_request("POST", "/v1/chat/completions", payload=chat_payload)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": str(exc)}})
            return
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
            self._send_json(HTTPStatus.BAD_GATEWAY, {"error": {"message": f"LLM server error: {exc}"}})
            return

        if status >= 400:
            msg = data.get("error", {}).get("message") if isinstance(data, dict) else str(data)[:300]
            self._send_json(status, {"error": {"message": msg or f"LLM HTTP {status}"}})
            return

        choices = (data.get("choices") or []) if isinstance(data, dict) else []
        raw_text = ""
        if choices and isinstance(choices[0], dict):
            msg_obj = choices[0].get("message") or {}
            raw_text = str(msg_obj.get("content") or "")
        enhanced = clean_enhanced_prompt(raw_text)
        if not enhanced:
            self._send_json(HTTPStatus.BAD_GATEWAY, {"error": {"message": "LLM returned an empty prompt."}})
            return

        self._send_json(
            HTTPStatus.OK,
            {
                "enhanced": enhanced,
                "model": str((data.get("model") if isinstance(data, dict) else "") or model),
                "elapsed": round(time.monotonic() - t0, 2),
            },
        )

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

        if path == "/health":
            self._send_json(HTTPStatus.OK, {"status": "ok"})
            return

        if path == "/api/config":
            self._send_json(
                HTTPStatus.OK,
                {
                    "default_gufo_url": self.server.default_gufo_url,
                    "default_unsloth_url": self.server.default_unsloth_url,
                    "default_llm_url": self.server.default_llm_url,
                    "default_video_url": self.server.default_video_url,
                },
            )
            return

        if path == "/api/llm/models":
            self._handle_llm_models()
            return

        if path == "/api/video/health":
            try:
                self._proxy("GET", "/health", base_url=self._video_target_url())
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": str(exc)}})
            return

        if path == "/api/video/models":
            try:
                self._proxy("GET", "/v1/models", base_url=self._video_target_url())
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": str(exc)}})
            return

        if path == "/api/video/gallery":
            self._handle_video_gallery_list()
            return

        if path.startswith("/api/video/jobs/"):
            rest = path[len("/api/video/jobs/"):]
            job_id = rest[:-len("/content")] if rest.endswith("/content") else rest
            if not SAFE_NAME_RE.match(job_id):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Invalid job ID"}})
                return
            upstream = f"/v1/videos/{job_id}/content" if rest.endswith("/content") else f"/v1/videos/{job_id}"
            try:
                self._proxy("GET", upstream, base_url=self._video_target_url())
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": str(exc)}})
            return

        if path == "/api/health":
            if self._backend_type() == "unsloth":
                self._handle_unsloth_models()
            else:
                self._proxy("GET", "/health")
            return

        if path == "/api/models":
            if self._backend_type() == "unsloth":
                self._handle_unsloth_models()
            else:
                self._proxy("GET", "/v1/models")
            return

        if path == "/api/loras":
            if self._backend_type() == "unsloth":
                self._handle_unsloth_loras()
            else:
                self._proxy("GET", "/sdapi/v1/loras")
            return

        if path == "/api/gallery":
            self._handle_gallery_list()
            return

        if path.startswith("/outputs/"):
            name = path[len("/outputs/"):]
            if not SAFE_NAME_RE.match(name) or not (name.endswith(".png") or name.endswith(".mp4")):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Invalid filename"}})
                return
            file_path = (self.server.outputs_dir / name).resolve()
            if file_path.parent != self.server.outputs_dir.resolve() or not file_path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": "Not found"}})
                return
            data = file_path.read_bytes()
            ctype = "video/mp4" if name.endswith(".mp4") else "image/png"
            total = len(data)
            range_hdr = self.headers.get("Range")
            if range_hdr and range_hdr.startswith("bytes="):
                m = re.match(r"bytes=(\d*)-(\d*)", range_hdr)
                if m:
                    start = int(m.group(1)) if m.group(1) else 0
                    end = int(m.group(2)) if m.group(2) else (total - 1)
                    end = min(end, total - 1)
                    if 0 <= start <= end < total:
                        chunk = data[start:end + 1]
                        self.send_response(HTTPStatus.PARTIAL_CONTENT)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                        self.send_header("Content-Length", str(len(chunk)))
                        self.send_header("Cache-Control", "public, max-age=3600")
                        self.end_headers()
                        self.wfile.write(chunk)
                        return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(total))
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
        if path == "/api/llm/enhance":
            self._handle_llm_enhance()
            return
        if path == "/api/video/generate":
            body = self._read_body()
            if body is None:
                return
            content_type = self.headers.get("Content-Type", "application/json")
            try:
                self._proxy("POST", "/v1/videos", body=body, content_type=content_type, base_url=self._video_target_url())
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": str(exc)}})
            return
        if path == "/api/video/last-frame":
            self._handle_video_last_frame()
            return
        if path == "/api/video/stitch":
            self._handle_video_stitch()
            return
        if path.startswith("/api/video/jobs/") and path.endswith("/save"):
            job_id = path[len("/api/video/jobs/"):-len("/save")]
            self._handle_video_save(job_id)
            return
        if path not in ("/api/edit", "/api/generate"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown path: {path}"}})
            return

        body = self._read_body()
        if body is None:
            return
        content_type = self.headers.get("Content-Type", "application/octet-stream")
        if self._backend_type() == "unsloth":
            if path == "/api/generate":
                self._handle_unsloth_generate(body)
            else:
                self._handle_unsloth_edit(body, content_type)
            return

        upstream = "/v1/images/edits" if path == "/api/edit" else "/v1/images/generations"
        self._proxy("POST", upstream, body=body, content_type=content_type)

    def do_DELETE(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path.startswith("/api/video/jobs/"):
            job_id = path[len("/api/video/jobs/"):]
            if not SAFE_NAME_RE.match(job_id):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Invalid job ID"}})
                return
            try:
                self._proxy("DELETE", f"/v1/videos/{job_id}", base_url=self._video_target_url())
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": str(exc)}})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown path: {path}"}})


def main() -> None:
    parser = argparse.ArgumentParser(description="Gufo Image Studio (Gufo & Unsloth Studio Image Editor)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787)")
    parser.add_argument("--gufo-url", default=DEFAULT_GUFO_URL, help="Default Gufo image server URL")
    parser.add_argument("--unsloth-url", default=DEFAULT_UNSLOTH_URL, help="Default Unsloth Studio URL")
    parser.add_argument("--video-url", default=DEFAULT_VIDEO_URL, help="Default Gufo video server URL")
    args = parser.parse_args()

    default_url = normalize_gufo_url(args.gufo_url)
    default_unsloth = normalize_gufo_url(args.unsloth_url)
    default_video = normalize_gufo_url(args.video_url)
    srv = StudioServer(
        (args.host, args.port),
        default_url,
        default_unsloth_url=default_unsloth,
        default_video_url=default_video,
    )
    print(
        f"Gufo Image Studio listening on http://{args.host}:{args.port} "
        f"(Gufo: {default_url} | Video: {default_video} | Unsloth Studio: {default_unsloth})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
