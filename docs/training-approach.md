# Training Approach & Hyperparameters (`fa-IR + en`)

The v1 runs in `experiments/runs.jsonl` share a causal-chunked **FastConformer-CTC** PyTorch architecture (`16 kHz` → `80` Log-Mel → `8x` depthwise conv subsampling → `80 ms` frame stride → `160 ms` streaming chunks). Diagram: [`src/persian_stt/models/ARCHITECTURE.md`](../src/persian_stt/models/ARCHITECTURE.md). **Target:** `< 5.0%` normalized `fa-IR` WER via our 3-step ladder below.

## Decision after the first Modal run

`v1.0-small` on an L40S, resumed from step 50, logged through step 2350 of 10000 (`batch 16`, grad accumulation 2, `lr=1e-3`, warmup 1000). Loss fell from about 25 to about 6 in the first 50 steps, then stayed in a 5.6–6.0 band. Spikes to about 7.0 at steps 750, 1550, and 2350 match slower batches at the end of each data pass. The step-50 checkpoint decodes to empty text (`fa-IR` WER 100% on 100 FLEURS lines). That is the CTC blank plateau, not a diverging optimizer.

**The original follow-up plan was `v1_fastconformer_med` (58.9M).** The 20M net stays the laptop baseline. It is the largest tier that still fits the `< 60 MB` streaming cap, so there is no bigger model after this one. This run is still CTC only: `compute_loss` has no auxiliary attention head yet. Modal still trains on `yodalingua_fa`, `perle_fa_en_cs`, and `fleurs_fa_ir`, not the 85/10/5 mix below. Sub-5% stays a goal for a future pretrained run.

```bash
uv run modal run modal_app.py::train_modal --arch v1_fastconformer_med --lr 0.0008 --steps 10000
```

Checkpoints go to `checkpoints/v1_fastconformer_med` and do not resume the 20M run. `modal_app.py` sets warmup to `min(2000, steps // 10)`, so this 10000-step run warms up for 1000 steps.

## v2.0-streaming

The [v2 architecture](streaming-v2.md) uses 512 bilingual BPE pieces and trains with CTC. Dynamic context uses full utterances in 50% of batches, 320 ms chunks in 25%, and 640 ms chunks in 25%. The deployment path always uses 320 ms chunks and 160 ms of right context. CTC requires at least one frame per target token, plus one for each adjacent repeat. The trainer reports the margin and raises if an alignment is impossible.

The bounded Modal probe uses BF16, AdamW at `3e-4`, 100 warmup steps in a 1,000-step schedule, gradient clipping at 1.0, and a 25-step logging interval. It measures streamed WER and CER on FLEURS validation and leaves the official test split untouched. The follow-up runner ends training at the first empty fixed probe and saves the step and stop reason.

```bash
uv run --extra cloud modal run modal_streaming_probe.py
```

The probe requests at most 30 minutes on an L40S with a 15-minute CPU preparation timeout and no retries. At [Modal's public rates](https://modal.com/pricing), the listed GPU, requested CPU and RAM total about $1.19 at both timeouts, before image build, storage and egress. The recorded run stopped early. This command starts a paid run if the dedicated volume does not already contain a report.

## Model Tiers

### `v1.0-small`
- **Config:** [`configs/v1_fastconformer_ctc.yaml`](../configs/v1_fastconformer_ctc.yaml) — `12` layers, `d_model=256`, `4` heads, `conv_kernel=9`, `ffn_mult=4` → **20.0M params** (`~20 MB` INT8).
- **Goal:** Ultra-light baseline for mobile/laptop CPU, 100-step local 6 GB smoke runs, and fast ablations. Not the path to `< 5%` WER.
- **Optimizer:** AdamW (`lr=1e-3`, `weight_decay=1e-3`), cosine decay, BF16. The Modal runner warms up for `min(2000, steps // 10)` steps.

### `v1.1-med`
- **Config:** [`configs/v1_fastconformer_med.yaml`](../configs/v1_fastconformer_med.yaml) — `16` layers, `d_model=384`, `6` heads, `conv_kernel=9`, `ffn_mult=4` → **58.9M params** (`~59 MB` INT8).
- **Goal:** More capacity for Persian acoustics on the same streaming stack. The planned CTC + auxiliary attention loss is not in the trainer yet, so this run is CTC only. The attention head, once added, is dropped at export.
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

## v4.0-koochik-hybrid
- **Base & script:** [`modal_koochik_train.py`](../modal_koochik_train.py) fine-tuned `Reza2kn/Shenava-Koochik-0.9` (**114.8M**, 17L FastConformer-Hybrid RNN-T + CTC, Apache-2.0) with a 1280-token bilingual SentencePiece expansion (`+256` English pieces from `Perle-ai/ASR_Code_Switch` + LibriSpeech) on a Modal L40S (`$0.5574`, `846.24 s`: 600 stage-1 joint/head steps + 1800 stage-2 encoder+decoder steps).
- **Verified results ([`v4_koochik_modal_report.json`](../experiments/v4_koochik_modal_report.json), [`v4_koochik_eval.json`](../experiments/v4_koochik_eval.json)):**
  - Modal `fa_dev`: WER dropped `13.43% → 11.70%` (`-1.73 pp`).
  - Streaming (`chunk=560 ms [70,6]`): FLEURS-100 WER `12.78%` (CER `4.97%`), Common Voice fa-100 WER `17.40%` (improved from `19.50%` base), `perle_100` CS-WER `34.30%`.
  - Streaming (`chunk=160 ms [70,1]`): FLEURS-100 WER `13.38%`, Common Voice fa-100 WER `19.31%`; cache-aware `forward_chunk` runs at `16.82 ms` mean (`21.52 ms` p95, RTF `0.1078`) on CUDA BF16 and `51.45 ms` (`59.19 ms` p95, RTF `0.3297`) on CPU.
- **Limitation / v4.1 fix:** `en_term_recall` remained `0.0%` on `perle_100` because newly added English joint output biases initialized near `-1.932` vs `-0.074` for Persian with a small English pool (`128` EN + `170` CS clips), causing English words to decode phonetically in Persian script. Next v4.1 run must zero-initialize/equalize expanded English biases and add large LibriSpeech EN coverage.

## amir-hybrid-v1
- **Base & script:** [`modal_amir_train.py`](../modal_amir_train.py) + [`configs/amir_hybrid.yaml`](../configs/amir_hybrid.yaml) widened the 256-d hybrid into `AmirHybrid` (**63.74M**, 16L FastConformer-Hybrid RNN-T + CTC, `d=384`, `h=6`, 1024 BPE, Apache-2.0) by zero-initializing newly added channels.
- **Verified results ([`amir_hybrid_report.json`](../experiments/amir_hybrid_report.json), [`experiments.md`](experiments.md)):**
  - Trained 6 epochs (`4560` steps/epoch) on human `fleurs_fa_ir` (`3013` clips) + Common Voice 17 `fa` (`27619` clips, `29.22 h`) on Modal L40S (`4446.3 s`, `$3.24` est.), reducing loss `7.5661 → 4.0292` and FLEURS-100 WER `23.62%` (expanded init) → **`12.50%`** (CER **`4.24%`**).
  - Saved at `checkpoints/amir_hybrid/best/` and set as the default streaming web STT backend in [`scripts/run_web.py`](../scripts/run_web.py).
