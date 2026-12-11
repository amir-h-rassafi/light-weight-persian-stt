# Phase 1 — Setup & Streaming FastConformer Architecture

Full layer diagram, subsampling stack, and one Conformer block: [`src/persian_stt/models/ARCHITECTURE.md`](../src/persian_stt/models/ARCHITECTURE.md).

- **`BaseSTT` PyTorch Contract:** Every architecture in `src/persian_stt/arch.py` implements `compute_loss(batch)`, `decode_greedy(wav_16k, lengths)`, and `stream_step(chunk_16k, state)`. Data and eval pipelines depend only on this contract.
- **`v1_fastconformer_ctc` (20.0M) & `v1_fastconformer_med` (58.9M):** 16 kHz mono → 80-bin Log-Mel (`25 ms` window / `10 ms` hop) → 8x depthwise conv subsampling (`80 ms` stride) → chunk-masked streaming Conformer blocks → Linear + `torch.nn.CTCLoss`.
- **Early Trap Checks:**
  1. **Streaming vs Offline Gap:** Train with dynamic chunk-attention masks so live `160 ms` streaming matches full-utterance accuracy.
  2. **Versioned Escape Hatch:** Bump config version (e.g., `v1.1-med` or multilingual FastConformer warm-start) without changing data or eval code.
