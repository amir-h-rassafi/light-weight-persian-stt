# Phase 3 — PyTorch Streaming CTC Training & Modal

The [v2 training procedure](training-approach.md#v20-streaming) and [architecture](streaming-v2.md) document the current bounded streaming probe. The v1 commands below describe the earlier runs.

- **Pure PyTorch CTC Loop:** 16 kHz waveforms → on-GPU Log-Mel + SpecAugment → BF16 Streaming `FastConformerCTC` (`src/persian_stt/models/fastconformer.py`) → `CTCLoss(blank=0, zero_infinity=False)` with AdamW + cosine warmup.
- **Local 6 GB Smoke Run (`$0`):** The RTX 3050 ran the [two-clip v2 learning check](../experiments/v2_local_overfit.json). The smoke loader now uses intact training clips and scores training-set WER.
- **Modal Cloud Training (`modal_app.py`, within $30/mo credits):** Persists `1,024`-token `bilingual` tokenizer and resumable BF16 checkpoints on `modal.Volume` (`A10G` prep `timeout=3600`, `L40S` training `timeout=7200`, unpinned region).
- **Original follow-up proposed after the 20M plateau:** `v1_fastconformer_med` (58.9M, `lr=8e-4`). The 20M loss flattened near 5.8 by step 2350. See [`docs/training-approach.md`](training-approach.md#decision-after-the-first-modal-run).

```bash
uv run modal run modal_app.py::train_modal --arch v1_fastconformer_med --lr 0.0008 --steps 10000
```
