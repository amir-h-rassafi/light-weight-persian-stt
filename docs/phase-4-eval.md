# Phase 4 — WER/CER, CS-WER & Streaming Latency Evaluation

- **`amir_hybrid` pass line:** normalized WER **under 7%** on the locked 100-clip FLEURS `fa_ir` test watch (`iter_utterances(..., split="test", limit=100)`, `normalize_for_wer`, hybrid decode `att_context=[70, 1]`). The decision is `fleurs100_gate`. A score of 7.0% does not pass. Common Voice WER is not this gate. The 809M reference on this same 100-clip watch is 7.36% WER / 2.55% CER. With `--fa-limit 100`, `scripts/eval.py` prints `FLEURS-100 gate` and stores `fleurs100_gate` in the report.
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
