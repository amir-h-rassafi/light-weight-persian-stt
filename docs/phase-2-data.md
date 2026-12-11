# Phase 2 — Iranian Persian (`fa-IR`) Data, Normalization & Tokenizer

- **Strict `fa-IR` Target:** Filter for standard and Tehrani Iranian Persian; avoid Dari (`fa-AF`) and Tajik (`tg`) accent drift.
- **Commercial-Safe Default Pool:** `Thomcles/Persian-Farsi-Speech` (Apache-2.0, ~417h) + `Thomcles/YodaLingua-Farsi` (CC BY 4.0, ~72h) + Common Voice `fa` (CC0). Keep `ParsVoice` (`CC-BY-NC-4.0`) behind `--allow-non-commercial`.
- **`fa-IR` Transcript Normalization:** Unify `ي`/`ى` → `ی` and `ك` → `ک`, preserve ZWNJ (`\u200c`), standardize digits to spoken Persian words, and strip non-speech markers.
- **Dedicated 512-Token Persian Tokenizer:** Train a compact `512`-token SentencePiece subword vocabulary (`0 = <blank>`) directly on normalized `fa-IR` transcripts—no 50k multilingual vocab bloat.
- **Audio & Eval Split:** 16 kHz mono, `0.5–25s` filter, SpecAugment + background noise augmentation for mic robustness, plus a locked `fa-IR` held-out test set and `google/fleurs` (`fa_ir`).
