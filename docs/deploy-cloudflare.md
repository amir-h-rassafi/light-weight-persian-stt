# Hosting Live Studio at `stt.rassafi.com` (100% In-Browser + Optional GPU)

## 100% In-Browser Default (Zero Backend Server Required)
Opening [`https://stt.rassafi.com`](https://stt.rassafi.com) now runs the entire Persian STT pipeline directly inside the user's browser Web Worker (`onnxruntime-web` WASM SIMD + `SharedArrayBuffer` via `COOP`/`COEP` in [`docs/demo/_headers`](demo/_headers)):

1. Export the stateful INT8 ONNX bundle (`99.03 MB`) + verify FLEURS-100:
   ```bash
   uv run python scripts/export_onnx.py --checkpoint checkpoints/amir_hybrid/best --out checkpoints/amir_hybrid_onnx
   ```
2. Shard `encoder_step.int8.onnx` into `<= 20 MiB` chunks (to stay under Cloudflare's 25 MiB per-file limit) and bundle self-hosted `onnxruntime-web` WASM assets into `docs/demo/` (gitignored):
   ```bash
   uv run python scripts/prepare_browser_models.py
   ```
3. Deploy UI + sharded ONNX + WASM assets via [`wrangler.jsonc`](../wrangler.jsonc):
   ```bash
   npx wrangler deploy
   ```
On first visit, the browser downloads and caches the `~101 MiB` ONNX + VAD shards in `CacheStorage`, then transcribes offline/locally at no server cost.

## Optional Remote GPU Backend (Cloudflare Tunnel or HF Spaces)
To use full PyTorch CUDA (`17–24 ms` per `160 ms` chunk) + `20`-speaker `WeSpeaker` tracking instead of single-mic browser WASM:
1. **Run the GPU server locally:**
   ```bash
   uv run python scripts/run_web.py --port 8000 --pace fast_160ms
   ```
2. **Expose over TLS via `cloudflared`:**
   ```bash
   cloudflared tunnel --url http://127.0.0.1:8000
   # Open https://stt.rassafi.com/?backend=https://<slug>.trycloudflare.com
   ```
   Or bind a named tunnel to `api-stt.rassafi.com` (`cloudflared tunnel login` → `create persian-stt` → `route dns persian-stt api-stt.rassafi.com` → `run --url http://127.0.0.1:8000 persian-stt`) or connect any URL via **⚙ Backend**.
