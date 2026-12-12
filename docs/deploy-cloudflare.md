# Hosting Live Studio on Cloudflare Pages + Tunnel

## Why Split UI and Inference on Cloudflare
Plain Cloudflare Workers have a 128 MB JS/WASM memory limit and no CUDA GPU or native PyTorch/ONNX Runtime, so they cannot run our `114.8M` `Koochik v4` CUDA BF16 model or `WeSpeaker` ONNX embedder. Instead, Cloudflare Pages serves the static Studio UI (`$0` / unlimited bandwidth), and connects over `wss://` to your GPU backend.

## 1. Deploy Static UI on Cloudflare Pages ($0)
1. In the **Cloudflare Dashboard → Workers & Pages → Create → Pages → Connect to Git**, select `amir-h-rassafi/light-weight-persian-stt`.
2. Configure build settings:
   - **Production branch:** `main` (or `fix/streaming-learning` before merging)
   - **Build command:** *(leave empty)*
   - **Build output directory:** `docs/demo`
3. Deploy — Cloudflare automatically applies [`docs/demo/_headers`](demo/_headers).

## 2. Connect a Live Inference Backend
Our backend ([`scripts/run_web.py`](../scripts/run_web.py) / [`src/persian_stt/web_app.py`](../src/persian_stt/web_app.py)) already sets CORS headers (`allow_origins=["*"]`), so Cloudflare Pages connects over `https://` / `wss://` with zero extra config.

### Option A — Free Local GPU via Cloudflare Tunnel (Best Accuracy & Latency)
Run the Studio server locally (`CUDA BF16`, `16.8 ms` per chunk):
```bash
uv run python scripts/run_web.py --port 8000 --pace fast_160ms
```
Then expose it over TLS:
- **Quick temporary URL:**
  ```bash
  cloudflared tunnel --url http://127.0.0.1:8000
  ```
- **Permanent named tunnel (custom domain `stt.yourdomain.com`):**
  ```bash
  cloudflared tunnel login
  cloudflared tunnel create persian-stt
  cloudflared tunnel route dns persian-stt stt.yourdomain.com
  cloudflared tunnel run --url http://127.0.0.1:8000 persian-stt
  ```

### Option B — Always-On Hugging Face Space
Deploy [`deploy/hf-spaces/Dockerfile`](../deploy/hf-spaces/Dockerfile) to a Hugging Face Space (`https://<user>-<space>.hf.space`), see [`docs/deploy-github-hf.md`](deploy-github-hf.md).

### Connect from the Cloudflare Pages URL
Open:
```text
https://<your-project>.pages.dev/?backend=https://stt.yourdomain.com
```
Or click **⚙ Backend** in the Studio top bar, paste the HTTPS backend URL, and click **Connect**.

## 3. Future Fit for P2P Mode
When we add multi-browser P2P sessions, **Cloudflare Workers + Durable Objects** are an ideal host for the lightweight WebRTC signaling room (`/ws/signal/{room}`) while audio/captions stay peer-to-peer over `RTCDataChannel`.
