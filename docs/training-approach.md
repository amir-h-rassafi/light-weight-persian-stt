# Completed Training Runs & Methods (`fa-IR + en`)

Every completed checkpoint below uses our PyTorch FastConformer-Hybrid (**RNN-T + CTC**, `16 kHz` → `80` Log-Mel → `8x` depthwise conv subsampling → `80 ms` frame stride → cache-aware `forward_chunk` streaming at `160 ms`). Full tensor shapes and early CTC-only ablations are recorded in [`docs/experiments.md`](experiments.md).

## `v2`
- **Architecture & script:** [`modal_amir_train.py`](../modal_amir_train.py), [`configs/amir_hybrid.yaml`](../configs/amir_hybrid.yaml) — `AmirHybrid` (**63.74M**, 16L FastConformer-Hybrid RNN-T + CTC, `d_model=384`, `n_heads=6`, `vocab_size=1024`, Apache-2.0). This checkpoint is model **v2**. Weights: `checkpoints/v2` (the same files as `checkpoints/amir_hybrid/best`). Initialized from the `31.63M` (`d=256`) hybrid checkpoint with newly expanded channels zero-initialized.
- **Training data & cost:** Human transcripts only — `google/fleurs` `fa_ir` train (`3,013` clips) + Common Voice 17 Persian train (`27,619` clips, `29.22 h`). Trained 6 epochs (`4,560` steps/epoch, `lr=1e-5` AdamW) on a Modal L40S (`4,446.3 s`, `$3.24` est.).
- **Verified results ([`amir_hybrid_report.json`](../experiments/amir_hybrid_report.json)):** Train loss `7.5661 → 4.0292`; 100-clip `google/fleurs` `fa_ir` test WER dropped `23.62%` (expanded init) → **`12.50%`** (`4.24%` CER, `0` empty transcripts); cached `160 ms` streaming runs at `17.1–23.6 ms` per chunk on CUDA BF16 (`scripts/run_web.py` default).
- **Local check:** RTX 3050, 293 Persian clips from the on-disk DeepMine ASR sample: `13.57%` WER / `4.26%` CER, `0` empty ([`amir_local_deepmine.json`](../experiments/amir_local_deepmine.json)). That sample is not the FLEURS-100 gate.
- **Rescore of the same 100 clips** ([`v2_rescore_fleurs100.json`](../experiments/v2_rescore_fleurs100.json)): greedy stayed **`12.50%`** / **`4.24%`**. Acoustic beam 4 was **`12.62%`** / **`4.24%`**, `0` empty. A token trigram on FLEURS train text (test sentences held out) was wired in, and its two fixed weights did not finish before the 2 hour limit. Gate still not passed.
- **End benchmark on Modal** ([`v2_modal_benchmark.json`](../experiments/v2_modal_benchmark.json)): the saved checkpoint, L40S, greedy decode, `att_context` `[70, 1]`, `97.0 s`, about `$0.07`. Weights were not rewritten. These are three different exams:
  - FLEURS-100 gate: **`12.50%`** WER / **`4.24%`** CER, `n=100`, `0` empty. Gate not passed. Matches the training-time score.
  - FLEURS `fa_ir` test, every clip that passed the length filter: **`11.83%`** WER / **`3.86%`** CER, `n=839`, `0` empty. This is not the 100-clip gate.
  - Common Voice 17 Persian dev, the same 200-clip draw as published v0: **`20.48%`** WER / **`4.62%`** CER, `n=200`, `0` empty. v0 on that draw is `19.45%` / `4.67%`. This is not the FLEURS gate.

## `v4.0-koochik-hybrid`
- **Architecture & script:** [`modal_koochik_train.py`](../modal_koochik_train.py) — fine-tuned `Reza2kn/Shenava-Koochik-0.9` (**114.8M**, 17L FastConformer-Hybrid RNN-T + CTC, `d_model=512`, `n_heads=8`, Apache-2.0) with a `1,280`-token bilingual SentencePiece expansion (`+256` English pieces).
- **Training & cost:** Trained on Modal L40S (`846.24 s`, `$0.5574`): `600` stage-1 joint/head steps + `1,800` stage-2 encoder+decoder steps on Common Voice `fa`, `google/fleurs`, `SeyedAli/Persian-Speech-Dataset`, `Perle-ai/ASR_Code_Switch`, and pause-spliced `fa+en` clips.
- **Verified results ([`v4_koochik_modal_report.json`](../experiments/v4_koochik_modal_report.json), [`v4_koochik_eval.json`](../experiments/v4_koochik_eval.json)):**
  - Modal `fa_dev`: WER `13.43% → 11.70%` (`-1.73 pp`).
  - Streaming `560 ms` (`[70,6]`): FLEURS-100 WER `12.78%` (`4.97%` CER), Common Voice `fa-100` WER `17.40%`, PerLE CS-WER `34.30%` (`0.0%` Latin EN recall).
  - Streaming `160 ms` (`[70,1]`): FLEURS-100 WER `13.38%`, Common Voice `fa-100` WER `19.31%`; latency `16.82 ms` mean (`21.52 ms` p95, RTF `0.1078`) on CUDA BF16 and `51.45 ms` (`59.19 ms` p95, RTF `0.3297`) on CPU.

## `v0-rizeh-cv17`
- **Architecture & release:** `v3_rizeh_hybrid` (**31.63M**, 16L FastConformer-Hybrid RNN-T + CTC, `d_model=256`, `n_heads=4`, `vocab_size=1024`, Apache-2.0), published as [`v0`](https://github.com/amir-h-rassafi/light-weight-persian-stt/releases/tag/v0).
- **Training data:** Common Voice 17 Persian (`34,008` clips, `35.30 h`, speaker-disjoint dev/test).
- **Verified results ([`v3_rizeh_cv17_report.json`](../experiments/v3_rizeh_cv17_report.json), [`v0_fleurs100.json`](../experiments/v0_fleurs100.json)):** `19.45%` WER / `4.67%` CER on `200` CV17 dev clips; `22.40%` WER / `6.79%` CER (`0` empty) on `100` FLEURS `fa_ir` test clips.

## Evaluation & Normalization
- **Canonical Persian normalization (`normalize_for_wer`):** Unifies Arabic `ي`/`ى` → `ی` and `ك` → `ک`, preserves ZWNJ (`\u200c`) in `wer_strict_zwnj`, and scores normalized words with `jiwer` (`wer_norm`, `cer_norm`).
- **Locked FLEURS-100 watch (`scripts/eval.py --fa-limit 100`):** Evaluates the first `100` filtered `google/fleurs` `fa_ir` test clips against the `< 7.0%` `fleurs100_gate` threshold (alongside the untouched `809M` Whisper reference at `7.36%` WER / `2.55%` CER).
