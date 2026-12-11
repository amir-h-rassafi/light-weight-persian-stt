# Lightweight Persian STT (`fa-IR`)

## Goal
Build a lightweight, high-accuracy, **real-time streaming Iranian Persian (`fa-IR`) Speech-to-Text** model in **PyTorch**—built step-by-step to learn every layer, run natively on laptops and mobile (`<100 MB` INT8), and release open-source (MIT) on [`huggingface.co/amirrassafi`](https://huggingface.co/amirrassafi).

## Materials
- **Stack:** Python 3.12, `uv`, PyTorch (`bf16`), `torchaudio`, SentencePiece, HF `datasets`, ONNX Runtime
- **Architecture (`v1`):** `v1_fastconformer_ctc` (~60M params) — 16 kHz Log-Mel (80 bins) → 8x Depthwise Conv Subsampling (`80 ms` stride) → Chunk-Streaming Conformer Encoder → 512-token Persian CTC head (versioned via `BaseSTT` for warm-start `v1.1` or transducer `v2`)
- **Datasets (`fa-IR`):** `Thomcles/Persian-Farsi-Speech` (Apache-2.0, ~417h), `Thomcles/YodaLingua-Farsi` (CC BY 4.0, ~72h), `google/fleurs` (`fa_ir` eval); `ParsVoice` (`CC-BY-NC-4.0`) disabled by default
- **Compute:** Local RTX 3050 (6 GB VRAM) for dev/smoke/eval + Modal ($30/mo budget) for full training

## Phases
1. [Phase 1 — Setup & Streaming FastConformer Architecture](docs/phase-1-setup.md)
2. [Phase 2 — Iranian Persian Data, Normalization & Tokenizer](docs/phase-2-data.md)
3. [Phase 3 — PyTorch Streaming CTC Training & Modal ($30/mo)](docs/phase-3-training.md)
4. [Phase 4 — WER/CER & Streaming Latency Evaluation](docs/phase-4-eval.md)
5. [Phase 5 — INT8/ONNX Export, Live Mic Demo & HF Release](docs/phase-5-release.md)

## Quick Check
```bash
uv sync --extra dev
uv run python scripts/check_env.py
uv run pytest -v
```
