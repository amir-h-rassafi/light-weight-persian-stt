# Phase 3 — PyTorch Streaming CTC Training & Modal ($30/mo)

- **Pure PyTorch CTC Loop:** 16 kHz waveforms → on-GPU Log-Mel + SpecAugment → BF16 Streaming FastConformer → `CTCLoss(blank=0, zero_infinity=True)` with AdamW and cosine warmup.
- **Local 6 GB Smoke Run (`$0`):** At ~60M params, `v1_fastconformer_ctc` fits natively on the RTX 3050 (`batch_size=8` BF16). Run 100 steps on a tiny `fa-IR` shard to verify CTC loss drops and greedy decoding emits Persian text.
- **Modal Cloud Training (~$4–$6/run within $30/mo credits):** Cache 16 kHz shards on a persistent `modal.Volume`, train on `L40S`/`A10G` (unpinned region, preemptible, `--save-every-steps 1000`), then run Stage-2 noisy-mic and colloquial `fa-IR` fine-tuning.
