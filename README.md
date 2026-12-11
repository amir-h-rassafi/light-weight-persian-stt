# Lightweight Persian STT (`fa-IR` + `en`)

## Goal
Build a lightweight, high-accuracy (**`< 5%` `fa-IR` WER target**), **real-time streaming Iranian Persian (`fa-IR`) Speech-to-Text** model in **PyTorch** with **Persian–English code-switching** and **online same/different speaker tracking**—built step-by-step to learn every layer, run natively in a browser mic prototype, laptops, and mobile (`<60 MB` INT8), and release open-source (MIT) on [`huggingface.co/amirrassafi`](https://huggingface.co/amirrassafi).

[Model architecture and v2 streaming design](docs/model-architecture.md)

## Experiment Tracker
Training method, bilingual tokenizer & hyperparameters: [`docs/training-approach.md`](docs/training-approach.md) | Ledger: [`experiments/runs.jsonl`](experiments/runs.jsonl)

<!-- METRICS_TABLE_START -->
| Run | Arch | Params | Vocab | Training Approach | `fa-IR` WER | `fa-IR` CER | `fa+en` CS-WER | Chunk / RTF | INT8 | Status |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `v1.0-small` | `v1_fastconformer_ctc` | 20.0M | 1024 (fa+en) | [approach](docs/training-approach.md#v10-small) | — | — | — | 160ms / — | ~20 MB | baseline; CTC loss flat ~5.8 by step 2350 |
| `v1.1-med` | `v1_fastconformer_med` | 58.9M | 1024 (fa+en) | [approach](docs/training-approach.md#v11-med) | — | — | — | 160ms / — | ~59 MB | next run |
| `v1.2-warmstart-lm` | `v1_fastconformer_med` | 58.9M | 1024 (fa+en) | [approach](docs/training-approach.md#v12-warmstart-lm) | — | — | — | 160ms / — | ~59 MB | target <5% WER |
| `v2.0-modal-probe` | `v2_streaming_ctc` | 49.5M | 512 (fa+en) | [approach](docs/training-approach.md#v20-streaming) | 100.0% (dev) | 100.0% (dev) | — | 320+160ms / 0.163 (CPU) | ~49.5 MB weights | stopped on blank collapse; saved step 250 scored on 24 clips |
<!-- METRICS_TABLE_END -->

## Materials
- **Stack:** Python 3.12, `uv`, PyTorch (`bf16`), `torchaudio`, SentencePiece (512 pieces for v2), Starlette WebSockets, HF `datasets`, ONNX Runtime
- **Architectures (`v1`):** `v1_fastconformer_ctc` (**20.0M**, `12L d=256`) & `v1_fastconformer_med` (**58.9M**, `16L d=384`) — 16 kHz Log-Mel → 8x Conv Subsampling (`80 ms` stride) → Chunk-Streaming Conformer (`160 ms`) → CTC. Diagram: [`src/persian_stt/models/ARCHITECTURE.md`](src/persian_stt/models/ARCHITECTURE.md)
- **Datasets:** `Thomcles/Persian-Farsi-Speech` (CC BY 4.0), `Thomcles/YodaLingua-Farsi` (CC BY 4.0), `Perle-ai/ASR_Code_Switch` (MIT), `google/fleurs` (`fa_ir`); `ParsVoice` (`CC-BY-NC-4.0`) disabled by default
- **Compute:** Local RTX 3050 (6 GB VRAM) for dev/smoke/eval + Modal ($30/mo budget) for full training

## Phases
1. [Phase 1 — Setup & Streaming FastConformer Architecture](docs/phase-1-setup.md)
2. [Phase 2 — Iranian Persian & Code-Switching Data](docs/phase-2-data.md)
3. [Phase 3 — PyTorch Streaming CTC Training & Modal ($30/mo)](docs/phase-3-training.md)
4. [Phase 4 — WER/CER, CS-WER & Streaming Latency Evaluation](docs/phase-4-eval.md)
5. [Phase 5 — INT8/ONNX Export, Live Mic Demo & HF Release](docs/phase-5-release.md)

## Quick Check & Live Mic Prototype

For live Persian captions with speech filtering and speaker labels, use the [pretrained mic demo setup](docs/live-mic.md). It uses the compact streaming Rizeh model and does not require training a checkpoint first.

```bash
uv sync --extra dev --extra demo --extra data --extra train --extra eval
uv run python scripts/check_env.py
uv run python scripts/sync_readme_metrics.py --check
uv run pytest -v
uv run python scripts/smoke_phase2.py
uv run python scripts/train.py --mode smoke --arch v2_streaming_ctc --steps 500
uv run python scripts/eval.py --checkpoint checkpoints/smoke_v2_streaming_ctc/latest --fa-limit 10 --cs-limit 10
uv run python scripts/run_web.py --checkpoint checkpoints/smoke_v2_streaming_ctc/latest   # http://127.0.0.1:8000
```
