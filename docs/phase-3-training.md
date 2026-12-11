# Phase 3 — PyTorch Streaming CTC Training & Modal ($30/mo)

- **Pure PyTorch CTC Loop:** 16 kHz waveforms → on-GPU Log-Mel + SpecAugment → BF16 Streaming `FastConformerCTC` (`src/persian_stt/models/fastconformer.py`) → `CTCLoss(blank=0, zero_infinity=True)` with AdamW + cosine warmup.
- **Local 6 GB Smoke Run (`$0`):** At `20.0M` params (`v1_fastconformer_ctc`), training runs natively on the RTX 3050 (`uv run python scripts/train.py --mode smoke --steps 100`) to verify loss drops and `stream_step` emits Persian + English text.
- **Modal Cloud Training (`modal_app.py`, within $30/mo credits):** Persists `1,024`-token `bilingual` tokenizer and resumable BF16 checkpoints on `modal.Volume` (`A10G` prep `timeout=3600`, `L40S` training `timeout=7200`, unpinned region).
- **Next run after the 20M plateau:** `v1_fastconformer_med` (58.9M, `lr=8e-4`). The 20M loss flattened near 5.8 by step 2350. See [`docs/training-approach.md`](training-approach.md#decision-after-the-first-modal-run).

```bash
uv run modal run modal_app.py::train_modal --arch v1_fastconformer_med --lr 0.0008 --steps 10000
```
