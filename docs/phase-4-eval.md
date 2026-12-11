# Phase 4 — WER/CER, CS-WER & Streaming Latency Evaluation

- **Benchmarks:** Score every run on locked `google/fleurs` (`fa_ir` `test`) and `Perle-ai/ASR_Code_Switch` (`persian_english`) with one command:
  ```bash
  uv run python scripts/eval.py --checkpoint checkpoints/smoke_v1/latest --fa-limit 10 --cs-limit 10
  # add --log-run-id v1.0-small to upsert experiments/runs.jsonl and sync the README table
  ```
- **Metrics (`scripts/eval.py` → `results/eval_report.json`):**
  - **`fa-IR` WER / CER:** `jiwer` after canonical `ی`/`ک`/ZWNJ normalization (`wer_norm`), plus a strict ZWNJ-aware WER (`wer_strict_zwnj`).
  - **`fa+en` CS-WER & English-term recall:** Code-switching WER and `%` of English technical terms recovered.
  - **Noisy-Mic Robustness:** WER at `--snr-db` (default `10 dB`) Gaussian background noise.
  - **Streaming Latency & RTF:** Per-`160 ms` chunk compute time (mean / p95) and Real-Time Factor.
  - **Speaker Switch Accuracy:** Same vs. different speaker decision accuracy for `OnlineSpeakerTracker`.
