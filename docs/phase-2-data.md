# Phase 2 — Iranian Persian (`fa-IR`) & Code-Switching Data

- **Strict `fa-IR + en` Target:** Standard & Tehrani Iranian Persian plus mid-sentence English technical idioms; avoid Dari (`fa-AF`) and Tajik (`tg`) drift.
- **Commercial-Safe Default Pool (`85 / 10 / 5` mix):**
  - `85%` `fa-IR`: `Thomcles/Persian-Farsi-Speech` (Apache-2.0, ~417h) + `Thomcles/YodaLingua-Farsi` (CC BY 4.0, ~72h).
  - `10%` English: `LibriSpeech clean-100` (CC BY 4.0).
  - `5%` Code-Switched: `hammseda/persian-english-codeswitch-speech` (CC BY 4.0) + pause-boundary Persian/English splice augmentation.
  - `MohammadJRanjbar/ParsVoice` (`CC-BY-NC-4.0`) stays off unless `--allow-non-commercial` is passed.
- **Bilingual Text Normalization:** Unify `ي`/`ى` → `ی` and `ك` → `ک`, preserve ZWNJ (`\u200c`), preserve ASCII English words in lowercase, and verbalize standalone Persian numbers.
- **1,024-Token Bilingual Tokenizer:** SentencePiece subword vocab (`0=<blank>`, `1=<unk>`, ~70% `fa-IR` / ~30% `en`, `character_coverage=1.0`) for zero-`<unk>` code-switching.
- **Audio & Eval Split:** 16 kHz mono, `0.5–25s` filter, SpecAugment + noise augmentation, plus locked `fa-IR`, `google/fleurs` (`fa_ir`), and `fa+en` code-switching test sets.
