# Phase 4 — WER/CER & Streaming Latency Evaluation

- **Benchmarks:** Score every checkpoint (`smoke`, `v1_stage1`, `v1_stage2`, `int8_onnx`) on the locked `fa-IR` conversational/read split and `google/fleurs` (`fa_ir`).
- **Metrics (`eval.py`):**
  - **Normalized & Raw WER / CER:** Computed via `jiwer` after canonical `fa-IR` normalization (`ی`/`ک`/ZWNJ).
  - **Streaming Latency:** Per-chunk processing time (ms) at `160 ms` chunk size.
  - **Real-Time Factor (`RTF`):** Measured on both GPU BF16 and laptop CPU INT8.
  - **Noisy-Mic Robustness:** WER under `5–10 dB` SNR background noise.
