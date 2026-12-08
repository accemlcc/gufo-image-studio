# Gufo Image Studio

A lightweight, zero-dependency local web UI for **[Gufo](https://github.com/gufo-org/gufo)** (Qwen-Image-2.1 Base & Turbo) and **[Unsloth Studio](https://unsloth.ai/)** (Krea 2, FLUX.3 Klein, FLUX.2, Qwen-Image, Z-Image) image generation, brush-masked inpainting, outpainting, and LoRA management.

Runs with **Python 3 standard library + HTML5 Canvas only** (no Node build step, no `pip install`, no Gufo core fork required).

## Why this exists

Gufo intentionally rejects traditional UNet `mask` uploads on `/v1/images/edits` (`mask uploads are unsupported; provide annotated reference images`) because Qwen-Image-2.1 is an instruction/reference DiT trained on multi-image conditioning rather than a masked UNet channel.

Gufo Image Studio bridges that gap cleanly:

- **Two-tab workflow (`Generate` & `Edit & Outpaint`)** so text-to-image stays calm and uncluttered, while brush editing and outpainting sit one click away.
- **Brush Inpainting via Gufo's qualified 2-reference path:** paints a mask on your image and sends `image[]=@original.png` + `image[]=@mask.png` (pure white on black) with `strength=1` and an automatic editable prompt prefix — plus **Annotated** (red highlight overlay) and **Full Image** modes.
- **Outpainting (Canvas Extension):** 1-click aspect ratios (`16:9`, `3:2`, `4:3`, `1:1`, `4:5`, `9:16`, `+25%`, `+50% L/R`) or manual per-side pixel padding, configurable seam overlap, and border fill modes:
  - **Pure White (no LoRA, 2 refs):** works out of the box with stock Qwen-Image-2.1 / Turbo.
  - **Flat Gray `#808080` (1 ref):** matches the exact training format of [AusBoss Qwen-Image-2.1 Outpaint LoRA](https://huggingface.co/ausboss/Qwen-Image-2.1-Outpaint-LoRA) (~25% faster since only 1 reference is encoded).
  - **Pure Black** (for bright white scenes) and **Edge Stretch + Blur**.
- **Live Pixel-Lock Compositor (real-time, no re-generation):** keeps 100% original pixels outside your painted mask / interior outpaint frame with edge-clamped feathering (no dark border halos), mask expansion, optional seam color-matching, and an interactive **Before / After** split slider.
- **Native Gufo & Unsloth Studio Backends (1-click switch):** Switch between **Gufo** (`http://127.0.0.1:8094`) and **Unsloth Studio** (`http://127.0.0.1:8888`) directly in the top bar. In Unsloth Studio mode, `server.py` adapts `/api/inference/images/status`, `/api/models/diffusion-loras`, and `/api/inference/images/generate` (including native `init_image`, `mask_image`, `workflow: "outpaint"`, and LoRA weights) so your full canvas workflow works seamlessly with Krea 2, FLUX.3 Klein, and Civitai LoRAs.
- **LoRA Discovery & Mixing:** Auto-discovers adapters on Gufo (`GET /sdapi/v1/loras`) or Unsloth Studio (`GET /api/models/diffusion-loras?family=...`) with per-adapter toggle, badge, and scale slider in both Generate and Edit tabs.
- **Multi-variant batches (`n = 1..4`)**, seed lock (`🔒` / `🎲`), extra reference images, zoom/pan, persistent `outputs/` gallery, and instant **EN / DE** language switch.

## Quickstart

### 1. Start Gufo image server

```bash
gufo serve image \
  -m /path/to/qwen-image-2.1-turbo \
  --served-model-name "Qwen-Image-2.1-Turbo" \
  --max-request-bytes 33554432 \
  -i 127.0.0.1 -p 8094
```

To expose LoRAs in the UI, pass one or more `--lora name=/path/to/adapter.safetensors` flags (adapter names must be 1–64 chars of `[A-Za-z0-9._-]`).

### 2. Start Gufo Image Studio

```bash
./start.sh 8787 http://127.0.0.1:8094
# or directly:
python3 server.py --host 127.0.0.1 --port 8787 --gufo-url http://127.0.0.1:8094
```

Open **http://127.0.0.1:8787** in your browser. You can switch between **Gufo** and **Unsloth Studio** (and change URLs or optional Unsloth API key) at any time in the top bar.

### Optional: Using Unsloth Studio as Backend

1. Start Unsloth Studio and load your desired diffusion model (e.g. **Krea 2 Turbo** or **FLUX.3 Klein**) in its web UI.
2. For local API calls from Gufo Image Studio, either enable **Keyless Local Access (`full`, loopback only)** in Unsloth Studio settings or paste an Unsloth API key into the optional `API Key` field in the top bar.
3. Select **Unsloth Studio** in the top-bar dropdown and click **Check** — compatible diffusion LoRAs and default steps/guidance populate automatically.

## Keyboard Shortcuts (Edit & Outpaint tab)

| Shortcut | Action |
|---|---|
| `Ctrl+Enter` | Generate / Run Edit / Run Outpaint |
| `B` / `E` | Brush / Eraser |
| `[` / `]` or `Alt + Wheel` | Decrease / Increase brush size |
| `Wheel` | Zoom in / out (`25%–400%`) |
| `Space + Drag` or Middle Mouse | Pan canvas |
| `0` | Fit canvas to view |
| `M` | Toggle mask overlay |
| `Ctrl+Z` / `Ctrl+Shift+Z` | Undo / Redo brush stroke |
| `Ctrl+V` | Paste image from clipboard |
| `←` / `→` | Step through generated variants & gallery |

## Architecture

- `server.py` — Python 3 stdlib `ThreadingHTTPServer` serving `index.html`, proxying `/api/models`, `/api/loras`, `/api/edit`, and `/api/generate` (CORS-free, 900s timeout), and persisting outputs to `./outputs/`.
- `index.html` — Self-contained single-page HTML5 Canvas studio with EN/DE i18n.
- `test_server.py` — End-to-end mock-Gufo contract tests for multipart `image[]` ordering, JSON generation, LoRA discovery, and persistent gallery API.

## Tests

```bash
python3 test_server.py
```

## Roadmap / TODO

- [ ] **Infinite-Canvas / Tile-Window Outpainting & Hi-Res Crop Inpainting:** Moveable, resolution-capped selection frame (e.g., `1024×1024` / up to `1.5 MP` on the 32-pixel grid) over a full-resolution master canvas — crops only the framed tile 1:1 for Gufo and stitches the result back via edge-clamped Pixel-Lock so iterative outpainting grows true pixel resolution and sharpness instead of downscaling the whole image (and unlocks full-resolution local detail inpainting on large images).
- [ ] **Optional Local LLM Prompt Enhancer (Multilingual & Vision-Aware):** Connect any OpenAI-compatible local LLM endpoint (e.g., a small Gufo Gemma 4 / Qwen4 instance alongside the image server, or a LAN Gufo LLM) to translate and expand short prompts from any language into rich English image prompts in ~1–2 seconds (`reasoning_effort: "none"`), with one-click revert (`Undo`) and selectable style/filter presets (`Photorealistic / Film`, `Cinematic`, `Fantasy / Illustration`, `Anime / Stylized`, `Clean Edit / Inpaint`, `Translate only → EN`). When a vision-capable LLM is configured, optionally send the current canvas in Edit/Outpaint mode so the enhancer automatically matches the original photo's lighting, style, and surroundings.
- [ ] **Additional Mask Tools:** Polygon lasso, rectangle/ellipse selection, and adjustable brush hardness directly while painting.
- [ ] **Prompt History & Reusable Presets:** Quick access to recent prompts and editable one-click edit/outpaint recipes.
- [ ] **Optional Local LoRA Preset Groups:** Save favorite LoRA + scale combinations per workflow (e.g., Outpaint, Multi-Angle, Photorealism).

## License

MIT — see [LICENSE](LICENSE).
