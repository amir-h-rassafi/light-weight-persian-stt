# Training Approach & Hyperparameters (`fa-IR + en`)

All runs in `experiments/runs.jsonl` share a causal-chunked **FastConformer-CTC** PyTorch architecture (`16 kHz` → `80` Log-Mel → `8x` depthwise conv subsampling → `80 ms` frame stride → `160 ms` streaming chunks). Diagram: [`src/persian_stt/models/ARCHITECTURE.md`](../src/persian_stt/models/ARCHITECTURE.md). **Target:** `< 5.0%` normalized `fa-IR` WER via our 3-step ladder below.

## Decision after the first Modal run

`v1.0-small` on an L40S, resumed from step 50, logged through step 2350 of 10000 (`batch 16`, grad accumulation 2, `lr=1e-3`, warmup 1000). Loss fell from about 25 to about 6 in the first 50 steps, then stayed in a 5.6–6.0 band. Spikes to about 7.0 at steps 750, 1550, and 2350 match slower batches at the end of each data pass. The step-50 checkpoint decodes to empty text (`fa-IR` WER 100% on 100 FLEURS lines). That is the CTC blank plateau, not a diverging optimizer.

**Next run is `v1_fastconformer_med` (58.9M).** The 20M net stays the laptop baseline. It is the largest tier that still fits the `< 60 MB` streaming cap, so there is no bigger model after this one. This run is still CTC only: `compute_loss` has no auxiliary attention head yet. Modal still trains on `yodalingua_fa`, `perle_fa_en_cs`, and `fleurs_fa_ir`, not the 85/10/5 mix below. Sub-5% stays the `v1.2-warmstart-lm` goal.

```bash
uv run modal run modal_app.py::train_modal --arch v1_fastconformer_med --lr 0.0008 --steps 10000
```

Checkpoints go to `checkpoints/v1_fastconformer_med` and do not resume the 20M run. `modal_app.py` sets warmup to `min(2000, steps // 10)`, so this 10000-step run warms up for 1000 steps.

## Model Tiers

### `v1.0-small`
- **Config:** [`configs/v1_fastconformer_ctc.yaml`](../configs/v1_fastconformer_ctc.yaml) — `12` layers, `d_model=256`, `4` heads, `conv_kernel=9`, `ffn_mult=4` → **20.0M params** (`~20 MB` INT8).
- **Goal:** Ultra-light baseline for mobile/laptop CPU, 100-step local 6 GB smoke runs, and fast ablations. Not the path to `< 5%` WER.
- **Optimizer:** AdamW (`lr=1e-3`, `weight_decay=1e-3`), cosine decay, BF16. The Modal runner warms up for `min(2000, steps // 10)` steps.

### `v1.1-med`
- **Config:** [`configs/v1_fastconformer_med.yaml`](../configs/v1_fastconformer_med.yaml) — `16` layers, `d_model=384`, `6` heads, `conv_kernel=9`, `ffn_mult=4` → **58.9M params** (`~59 MB` INT8).
- **Goal:** Next training run. More capacity for Persian acoustics on the same streaming stack. The planned CTC + auxiliary attention loss is not in the trainer yet, so this run is CTC only. The attention head, once added, is dropped at export.
- **Optimizer:** AdamW (`lr=8e-4`, `weight_decay=1e-3`), cosine decay, BF16. Pass `--lr 0.0008`. Warmup follows the Modal cap above, not 5000 steps.

### `v1.2-warmstart-lm`
- **Goal:** Reach **`< 5.0%` normalized `fa-IR` WER** in a `< 60 MB` streaming footprint.
- **Method:** Warm-start FastConformer encoder from Apache-2.0 multilingual speech weights, clean noisy transcripts via Whisper-Turbo teacher filtering/distillation, train with CTC + Aux Attention, and decode with a tiny 4-gram subword beam rescorer.

## Bilingual `fa-IR + en` Tokenizer (`vocab_size = 1024`)
- Trained with SentencePiece (`character_coverage=1.0`, `0=<blank>`, `1=<unk>`).
- **~70% Persian / ~30% English allocation:** Covers all Iranian Persian graphemes (`آ..ی`, ZWNJ `\u200c`) + high-frequency Persian morphemes alongside English `a–z` characters and common subwords (e.g., `deploy`, `server`, `API`) so unseen English technical terms/idioms never hit `<unk>`.

## Data Mix & Augmentations (`85 / 10 / 5`)
- **85% `fa-IR`:** `Thomcles/Persian-Farsi-Speech` (CC BY 4.0) + `Thomcles/YodaLingua-Farsi` (CC BY 4.0).
- **10% Clean English:** `openslr/librispeech_asr` (`clean-100`, CC BY 4.0) to anchor English phonetics.
- **5% Intra-Sentence Code-Switching:** `Perle-ai/ASR_Code_Switch` (`persian_english`, MIT) + pause-boundary Persian/English audio splice augmentation.
- **Regularization:** Dynamic chunk attention masks (`160 ms`–full), SpecAugment, and `5–20 dB` SNR noise mixing.

## Tracked Metrics
- **`fa-IR` WER / CER:** Standard & normalized Persian Word / Character Error Rate.
- **`fa+en` CS-WER:** Code-switching WER on mixed Persian-English sentences (plus English keyword recall).
- **Chunk / RTF:** `160 ms` streaming chunk compute time and Real-Time Factor (`< 1.0` = faster than real time).
