# Lightweight Persian STT

[Open Live Studio](https://stt.rassafi.com) and allow microphone access for real-time Persian captions. The browser runs AmirHybrid v2 and optional WeSpeaker tracking locally.

## Run the server locally

Place the [model files](docs/live-mic.md) in `checkpoints/`, then run

```sh
uv sync --all-extras
uv run python scripts/run_web.py
```

Open [localhost:8000](http://127.0.0.1:8000). The default chunk is 160 ms.

## Architecture

```mermaid
flowchart TD
    Mic["Microphone · 16 kHz mono"] -->|Browser| Worker["Web Worker · Silero"]
    Worker --> ONNX["AmirHybrid v2 · ONNX"]
    Mic -->|Server| WS["WebSocket · speech detection"]
    WS --> ASR["Streaming recognizer"]
    WS --> Speaker["WeSpeaker · up to 20 speakers"]
    ASR --> Turns["Speaker turns"]
    Speaker --> Turns
    Worker --> LocalSpeaker["WeSpeaker worker"]
    LocalSpeaker --> UI["Live Studio"]
    ONNX --> UI
    Turns --> UI
```

[Model layers and decoder](src/persian_stt/models/ARCHITECTURE.md) · [Model variants](src/persian_stt/models/ARCHITECTURE.md#model-variants) · [Speaker tracking](docs/live-mic.md#audio-and-speaker-labels)

## Accuracy

On the same 100 Persian FLEURS clips, v2 scored **12.50% word error rate** in PyTorch and **13.77%** with the 99 MB browser model tested on CPU. Both produced text for every clip. The goal is below 5%.

[Results](docs/experiments.md) · [Training](docs/training-approach.md) · [Live audio](docs/live-mic.md) · [Cloudflare](docs/deploy-cloudflare.md) · [GitHub Pages](docs/deploy-github-hf.md)

<details>
<summary>Training run details</summary>

<!-- METRICS_TABLE_START -->
| Run | Arch | Params | Vocab | Training Approach | `fa-IR` WER | `fa-IR` CER | `fa+en` CS-WER | Chunk / RTF | INT8 | Status |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `v2` | `amir_hybrid` | 63.7M | 1024 (fa+en) | [approach](docs/training-approach.md#v2) | 12.50% (FLEURS-100) | 4.24% (FLEURS-100) | — | 17–24ms / 160ms (CUDA BF16) | ~64 MB fp16 | completed; model v2; Modal L40S 6 ep ($3.24); web default |
| `v4.0-koochik-fa-en` | `v4_koochik_hybrid` | 114.8M | 1280 (fa+en) | [approach](docs/training-approach.md#v40-koochik-hybrid) | 12.78% (FLEURS) / 17.40% (CV) | 4.97% (FLEURS) | 34.30% (0.0% EN recall) | 16.8ms / 0.108 (CUDA) | ~115 MB fp16/bf16 | completed; Modal L40S $0.56 (846s); selectable in UI |
| `v0-rizeh-cv17` | `v3_rizeh_hybrid` | 31.6M | 1024 (fa+en) | [approach](docs/training-approach.md#v0-rizeh-cv17) | 19.45% (CV-200) / 22.40% (FLEURS-100) | 4.67% (CV) / 6.79% (FLEURS) | — | 160ms [70,1] CUDA/CPU | ~32 MB fp16 | completed; GitHub v0 release |
<!-- METRICS_TABLE_END -->

</details>
