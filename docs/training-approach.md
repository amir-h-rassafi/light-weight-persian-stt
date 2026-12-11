# Training Approach & Hyperparameters (`fa-IR + en`)

All runs in `experiments/runs.jsonl` share a causal-chunked **FastConformer-CTC** PyTorch architecture (`16 kHz` → `80` Log-Mel → `8x` depthwise conv subsampling → `80 ms` frame stride → `160 ms` streaming chunks).

## Model Tiers

### `v1.0-small`
- **Config:** [`configs/v1_fastconformer_ctc.yaml`](../configs/v1_fastconformer_ctc.yaml) — `12` layers, `d_model=256`, `4` heads, `conv_kernel=9`, `ffn_mult=4` → **20.0M params** (`~20 MB` INT8).
- **Goal:** Ultra-light baseline for mobile/laptop CPU, 100-step local 6 GB smoke runs, and fast ablations.
- **Optimizer:** AdamW (`lr=1e-3`, `weight_decay=1e-3`), cosine decay, `5,000` warmup steps, BF16.

### `v1.1-med`
- **Config:** [`configs/v1_fastconformer_med.yaml`](../configs/v1_fastconformer_med.yaml) — `16` layers, `d_model=384`, `6` heads, `conv_kernel=9`, `ffn_mult=4` → **58.9M params** (`~59 MB` INT8).
- **Goal:** Higher acoustic capacity for conversational Tehrani Persian + English code-switching under noise.
- **Optimizer:** AdamW (`lr=8e-4`, `weight_decay=1e-3`), cosine decay, `5,000` warmup steps, BF16.

## Bilingual `fa-IR + en` Tokenizer (`vocab_size = 1024`)
- Trained with SentencePiece (`character_coverage=1.0`, `0=<blank>`, `1=<unk>`).
- **~70% Persian / ~30% English allocation:** Covers all Iranian Persian graphemes (`آ..ی`, ZWNJ `\u200c`) + high-frequency Persian morphemes alongside English `a–z` characters and common subwords (e.g., `deploy`, `server`, `API`) so unseen English technical terms/idioms never hit `<unk>`.

## Data Mix & Augmentations (`85 / 10 / 5`)
- **85% `fa-IR`:** `Thomcles/Persian-Farsi-Speech` (Apache-2.0) + `Thomcles/YodaLingua-Farsi` (CC BY 4.0).
- **10% Clean English:** `LibriSpeech clean-100` (CC BY 4.0) to anchor English phonetics.
- **5% Intra-Sentence Code-Switching:** `hammseda/persian-english-codeswitch-speech` (CC BY 4.0) + pause-boundary Persian/English audio splice augmentation.
- **Regularization:** Dynamic chunk attention masks (`160 ms`–full), SpecAugment, and `5–20 dB` SNR noise mixing.

## Tracked Metrics
- **`fa-IR` WER / CER:** Standard & normalized Persian Word / Character Error Rate.
- **`fa+en` CS-WER:** Code-switching WER on mixed Persian-English sentences (plus English keyword recall).
- **Chunk / RTF:** `160 ms` streaming chunk compute time and Real-Time Factor (`< 1.0` = faster than real time).
