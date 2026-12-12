# Phase 2 — Iranian Persian (`fa-IR`) & Code-Switching Data

- **Strict `fa-IR + en` Target:** Standard & Tehrani Iranian Persian plus mid-sentence English technical idioms; avoid Dari (`fa-AF`) and Tajik (`tg`) drift.
- **Commercial-Safe Default Pool (`85 / 10 / 5` mix):**
  - `85%` `fa-IR`: `Thomcles/Persian-Farsi-Speech` (CC BY 4.0, ~417h) + `Thomcles/YodaLingua-Farsi` (CC BY 4.0, ~72h).
  - `10%` English: `openslr/librispeech_asr` (`clean-100`, CC BY 4.0).
  - `5%` Code-Switched: `Perle-ai/ASR_Code_Switch` (`persian_english`, MIT) + pause-boundary Persian/English splice augmentation.
  - `MohammadJRanjbar/ParsVoice` (`CC-BY-NC-4.0`) stays off unless `--allow-non-commercial` is passed.
- **Bilingual Text Normalization:** Unify `ي`/`ى` → `ی` and `ك` → `ک`, preserve ZWNJ (`\u200c`), preserve ASCII English words in lowercase, and verbalize standalone Persian numbers.
- **1,024-Token Bilingual Tokenizer:** SentencePiece subword vocab (`0=<blank>`, `1=<unk>`, ~70% `fa-IR` / ~30% `en`, `character_coverage=1.0`) for zero-`<unk>` code-switching.
- **Audio & Eval Split:** `ffmpeg`-free in-memory decoding (`soundfile` → 16 kHz mono), `0.5–25s` & chars/sec filtering, SpecAugment + noise augmentation, plus SHA-256 leakage-checked splits (`scripts/smoke_phase2.py`).
- **v3 / v4 Clean Post-Training Pool:** For `v3_rizeh` and `v4_koochik` fine-tuning, `Thomcles/YodaLingua-Farsi` is excluded due to noisy auto-ASR transcripts; training uses local CC0 Common Voice `fa` (`5,194` clips) + `google/fleurs` (`1,428` train) + `SeyedAli/Persian-Speech-Dataset` (`2,160` train) + `Perle-ai/ASR_Code_Switch` (`170` train, strictly disjoint from `perle_100.pt`) + pause-spliced `fa+en` clips (`900` in v4).
