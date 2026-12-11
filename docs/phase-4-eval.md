# Phase 4 — WER/CER, Code-Switching & Latency Evaluation

- **Benchmarks:** Score every run in `experiments/runs.jsonl` on the locked `fa-IR` split, `google/fleurs` (`fa_ir`), and a `fa+en` code-switching test set, then sync to `README.md`.
- **Metrics (`eval.py`):**
  - **`fa-IR` WER / CER:** Word & Character Error Rate via `jiwer` after canonical `ی`/`ک`/ZWNJ normalization.
  - **`fa+en` CS-WER:** Code-switching WER on mixed Persian-English sentences (plus English technical-term recall).
  - **Streaming Latency & RTF:** Per-`160 ms` chunk compute time and Real-Time Factor on GPU BF16 and laptop CPU INT8.
  - **Speaker Change Detection:** Same vs. switched speaker F1 for `OnlineSpeakerTracker` across multi-speaker turns.
  - **Noisy-Mic Robustness:** WER under `5–10 dB` SNR background noise.
