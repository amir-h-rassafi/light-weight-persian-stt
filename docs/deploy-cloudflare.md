# Hosting Live Studio at `stt.rassafi.com` (Cloudflare)

## Why Split UI and Inference on Cloudflare
Plain Cloudflare Workers have a 128 MB JS/WASM memory limit and no CUDA GPU or native PyTorch/ONNX Runtime, so they cannot run our `63.7M` `AmirHybrid` (`114.8M` `Koochik v4`) CUDA BF16 models or `WeSpeaker` ONNX embedder. Instead, Cloudflare Workers Static Assets serves the UI at [`https://stt.rassafi.com`](https://stt.rassafi.com), connecting over `wss://` to your GPU backend.

## 1. Deploy Studio UI with Wrangler (`wrangler.jsonc`)
Static assets in `docs/demo/` (plus [`docs/demo/_headers`](demo/_headers)) are configured in [`wrangler.jsonc`](../wrangler.jsonc) with `"custom_domain": true` for `stt.rassafi.com`:
```bash
npx wrangler deploy
```
On `https://stt.rassafi.com`, the UI automatically tries `https://api-stt.rassafi.com` first, or accepts `?backend=https://...` and the **⚙ Backend** URL box.

## 2. Expose the GPU Backend via Cloudflare Tunnel (or HF Spaces)
Our backend ([`scripts/run_web.py`](../scripts/run_web.py) / [`src/persian_stt/web_app.py`](../src/persian_stt/web_app.py)) already sets CORS (`allow_origins=["*"]`) for `/health`, `/api/config`, and `/ws/live`.

1. **Keep the local GPU server running (`CUDA BF16`, `17–24 ms` per chunk):**
   ```bash
   uv run python scripts/run_web.py --port 8000 --pace fast_160ms
   ```
2. **Option A — Quick test tunnel (no extra DNS setup):**
   ```bash
   cloudflared tunnel --url http://127.0.0.1:8000
   # Open https://stt.rassafi.com/?backend=https://<slug>.trycloudflare.com
   ```
3. **Option B — Permanent URL (`https://api-stt.rassafi.com`, auto-detected by `stt.rassafi.com`):**
   ```bash
   cloudflared tunnel login
   cloudflared tunnel create persian-stt
   cloudflared tunnel route dns persian-stt api-stt.rassafi.com
   cloudflared tunnel run --url http://127.0.0.1:8000 persian-stt
   ```
4. **Option C — Always-on Hugging Face Space:** Deploy [`deploy/hf-spaces/Dockerfile`](../deploy/hf-spaces/Dockerfile) and open `https://stt.rassafi.com/?backend=https://<user>-<space>.hf.space` (see [`docs/deploy-github-hf.md`](deploy-github-hf.md)).
