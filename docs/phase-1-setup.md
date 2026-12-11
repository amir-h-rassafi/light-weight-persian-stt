# Phase 1 — Setup & Streaming FastConformer Architecture

- **`BaseSTT` PyTorch Contract:** Every architecture in `src/persian_stt/arch.py` implements `compute_loss(batch)`, `decode_greedy(wav_16k, lengths)`, and `stream_step(chunk_16k, state)`. Data and eval pipelines depend only on this contract.
- **`v1_fastconformer_ctc` (~60M params):** 16 kHz mono → 80-bin Log-Mel (`25 ms` window / `10 ms` hop) → 8x depthwise conv subsampling (`80 ms` stride) → chunk-masked streaming Conformer blocks (`d_model=256`, `12` layers, `4` heads) → Linear + `torch.nn.CTCLoss`.
- **Early Trap Checks:**
  1. **Streaming vs Offline Gap:** Train with dynamic chunk-attention masks so live `80–160 ms` streaming matches full-utterance accuracy.
  2. **Versioned `v1.1` Escape Hatch:** If training from scratch on ~490h `fa-IR` plateaus, bump to `v1.1` and warm-start the encoder from Apache-2.0 multilingual FastConformer weights without changing data or eval code.
