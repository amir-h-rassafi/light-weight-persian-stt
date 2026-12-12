# Deploying Live Studio UI (GitHub Pages + Hugging Face Spaces)

Because GitHub Pages only serves static HTML/JS/CSS and browsers cannot run our 114.8M PyTorch `forward_chunk` + CUDA BF16 + ONNX speaker pipeline natively inside static pages, the deployment cleanly splits into two pieces:

- **Static UI + 60 fps Browser DSP Visualization (GitHub Pages):** [`docs/demo/index.html`](demo/index.html) (kept identical to [`src/persian_stt/static/index.html`](../src/persian_stt/static/index.html)). Runs `AudioWorkletNode` capture, `AnalyserNode` 60 fps FFT/spectrograms, and the live **Side Architecture Visualizer**.
- **WebSocket Inference Backend (Hugging Face Spaces or local PC):** [`deploy/hf-spaces/Dockerfile`](../deploy/hf-spaces/Dockerfile) runs [`scripts/run_web.py`](../scripts/run_web.py) on port `7860` with CORS enabled for `/health`, `/api/config`, and `/ws/live`.

## 1. Deploy Backend on Hugging Face Spaces
1. Create a new **Docker** Space on Hugging Face (`huggingface.co/spaces`).
2. Copy this repo alongside `deploy/hf-spaces/Dockerfile` as the root `Dockerfile` (or point the Space build to it).
3. Wait for build & health check (`https://<user>-<space>.hf.space/health`).

## 2. Enable GitHub Pages
1. In your GitHub repo **Settings → Pages**: select **Deploy from a branch** → branch `main` (or `fix/streaming-learning`) → folder `/docs`.
2. Open:
   ```
   https://amir-h-rassafi.github.io/light-weight-persian-stt/demo/?backend=https://<user>-<space>.hf.space
   ```
   Or paste your Hugging Face Space / local tunnel URL into the top **Backend** box and click **Connect**.

*(Without a backend URL, the GitHub Pages site opens in interactive preview mode so visitors can still toggle models, filters, speaking pace presets, and inspect the live architecture diagram.)*
