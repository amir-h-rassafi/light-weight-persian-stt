# Lightweight Persian STT (`fa-IR` + `en`)

Real-time streaming Iranian Persian (`fa-IR`) Speech-to-Text in PyTorch + ONNX INT8 with live DSP filtering, 20-speaker ONNX tracking, and a single-viewport Studio UI running **100% in-browser** on [`stt.rassafi.com`](https://stt.rassafi.com) or connected to a GPU WebSocket server.

## Implemented Models & Benchmarks
Training runs: [`docs/training-approach.md`](docs/training-approach.md) | Model shapes & failure log: [`docs/experiments.md`](docs/experiments.md) | Ledger: [`experiments/runs.jsonl`](experiments/runs.jsonl)

<!-- METRICS_TABLE_START -->
| Run | Arch | Params | Vocab | Training Approach | `fa-IR` WER | `fa-IR` CER | `fa+en` CS-WER | Chunk / RTF | INT8 | Status |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `v2` | `amir_hybrid` | 63.7M | 1024 (fa+en) | [approach](docs/training-approach.md#v2) | 12.50% (FLEURS-100) | 4.24% (FLEURS-100) | — | 17–24ms / 160ms (CUDA BF16) | ~64 MB fp16 | completed; model v2; Modal L40S 6 ep ($3.24); web default |
| `v4.0-koochik-fa-en` | `v4_koochik_hybrid` | 114.8M | 1280 (fa+en) | [approach](docs/training-approach.md#v40-koochik-hybrid) | 12.78% (FLEURS) / 17.40% (CV) | 4.97% (FLEURS) | 34.30% (0.0% EN recall) | 16.8ms / 0.108 (CUDA) | ~115 MB fp16/bf16 | completed; Modal L40S $0.56 (846s); selectable in UI |
| `v0-rizeh-cv17` | `v3_rizeh_hybrid` | 31.6M | 1024 (fa+en) | [approach](docs/training-approach.md#v0-rizeh-cv17) | 19.45% (CV-200) / 22.40% (FLEURS-100) | 4.67% (CV) / 6.79% (FLEURS) | — | 160ms [70,1] CUDA/CPU | ~32 MB fp16 | completed; GitHub v0 release |
<!-- METRICS_TABLE_END -->

## What Is Built
- **Streaming PyTorch STT (`src/persian_stt/models/rizeh_hybrid.py`):** Cache-aware `forward_chunk` streaming (`160 ms`, `240 ms`, `560 ms` pace presets) for **`AmirHybrid`** (`63.74M`, model v2, web default, `12.50%` FLEURS-100 WER), **`v4_koochik_hybrid`** (`114.8M`), and **`ZipformerStream`** (`~45 MB` CPU INT4).
- **Decoupled Real-Time DSP & Anti-Click VAD (`src/persian_stt/dsp.py`, `src/persian_stt/speaker.py`):** `85 Hz` 4th-order HPF + `6.4 kHz` 2nd-order LPF (`hpf`) feeds STT and speaker embeddings cleanly, while adaptive Wiener + AGC drives anti-click Silero VAD and `50 fps` spectral waterfall visualizations.
- **20-Speaker ONNX Tracking:** `WeSpeaker ResNet34-LM` (`hpf`, `480 ms` pause buffer reset, 5 prototypes + EMA centroids) achieving **`0.7828` turn accuracy** and **`0.9139` return recall** on [`experiments/speaker_eval.json`](experiments/speaker_eval.json).
- **Studio Web UI & 100% Browser Deployment:** Zero-scroll single-viewport Studio ([`src/persian_stt/static/index.html`](src/persian_stt/static/index.html), [`browser_stt_worker.js`](src/persian_stt/static/browser_stt_worker.js), synced to [`docs/demo/`](docs/deploy-cloudflare.md)) runs sharded **`AmirHybrid`** ONNX INT8 (`99.03 MB`, `13.77%` FLEURS-100 WER / `0.0921` CPU RTF) + Silero VAD directly in browser WASM, with Live Pipeline Architecture SVG, 0–8 kHz Spectrum Analyzer, and 2D Signal/Filter Waterfalls.

## Quick Start & Documentation
- **Run live Studio server (`http://127.0.0.1:8000`):**
  ```bash
  uv sync --all-extras
  uv run pytest -v
  uv run python scripts/run_web.py --port 8000 --pace fast_160ms
  ```
- **Documentation:**
  - [Live Studio, DSP Front-End & 20-Speaker Benchmarks](docs/live-mic.md)
  - [Experiment Results & Architecture Shapes](docs/experiments.md)
  - [Completed Training Runs & Methods](docs/training-approach.md)
  - [Deploy Static UI on GitHub Pages + Hugging Face Spaces](docs/deploy-github-hf.md)
  - [Deploy Static UI on Cloudflare Pages + Tunnel](docs/deploy-cloudflare.md)
