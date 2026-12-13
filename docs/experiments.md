# Experiments

Each block below is one model. The title line is the model, the failure, and the WER. Open it for the architecture shape and the data. A WER only belongs to the test named next to it. The 100-clip FLEURS number and the 200-clip Common Voice number are different exams.

Shapes are the tensors in code: [`src/persian_stt/arch.py`](../src/persian_stt/arch.py), [`fastconformer.py`](../src/persian_stt/models/fastconformer.py), [`rizeh_hybrid.py`](../src/persian_stt/models/rizeh_hybrid.py). The CTC-only drawing is [`ARCHITECTURE.md`](../src/persian_stt/models/ARCHITECTURE.md).

## Tradeoff

| Model | Shape | Params | Data | Failure | WER |
| :--- | :--- | ---: | :--- | :--- | :--- |
| `v1_fastconformer_ctc` | 12 × 256, CTC, blank 0 | 20.0M | From-scratch mix | Blank plateau. Greedy text is empty. | 100% on 100 FLEURS lines |
| `v2_streaming_ctc` | 16 × 352, CTC, blank 0 | 49.5M | 128 FLEURS train clips | Blank collapse. 24 of 24 transcripts empty. | 100% WER and CER on 24 FLEURS validation clips |
| `v3_rizeh_hybrid` code-switch | 16 × 256, RNN-T + CTC, LSTM 640 | 31.63M | Mixed Persian plus a Perle code-switch slice | Did not beat its own start. English-term recall 0. | 15.49% vs 15.32% before, n=63. Code-switch 33.73%, n=24 |
| `v0` post-training | Same 16 × 256 hybrid | 31.63M | Common Voice 17 Persian, 35.30 h | Not empty. Gains flattened. Still above 7%. | 19.45% / 4.67% CER on 200 CV17 dev clips. 22.40% / 6.79% CER on 100 FLEURS test clips |
| `givia` | Whisper encoder-decoder | 809M | Untouched weights, then one epoch | The epoch raised the error. | 7.36% / 2.55% CER on 100 FLEURS, fp16. After one epoch, 12.90% |
| `v4_koochik_hybrid` | 17 × 512, RNN-T + CTC | 114.6M | Multi-set code-switch | English-term recall stayed 0. Code-switch WER rose. Above the 64M cap. | 13.43% → 11.70% on 63 Persian clips. 30.15% → 34.33% on 24 code-switch clips |
| `amir_hybrid` | 16 × 384, RNN-T + CTC, LSTM 640 | 63.74M | Human FLEURS train + CV17 train. Started from the 31.63M weights, new channels zero. | Run finished. Gate not passed. | 23.62% at init, then 15.47%, 14.44%, 14.17%, 13.02%, 12.74%, **12.50%** / 4.24% CER after epoch 6, 0 empty, on the 100-clip FLEURS watch. Gate not passed. A later Modal score of the saved file matched that watch and is recorded separately below. |

Wider CTC did not fix empty output. The hybrid that already emitted words did not go empty, and extra width past 32M is the `amir_hybrid` bet, capped at 64M. `v4_koochik_hybrid` is past that cap. Its 11.70% is a 63-clip mixed dev, not the FLEURS 100.

The saved v2 file was scored again on a Modal L40S after training, greedy, `att_context` `[70, 1]`. Report: [`experiments/v2_modal_benchmark.json`](../experiments/v2_modal_benchmark.json). The 100-clip FLEURS watch matched the training score: 12.50% WER, 4.24% CER, 0 empty, gate not passed. The rest of that filtered FLEURS test is a different count: 11.83% WER, 3.86% CER, n=839, 0 empty. The Common Voice 17 dev draw used for published v0 is another exam: 20.48% WER, 4.62% CER, n=200, 0 empty. v0 on that draw is 19.45% / 4.67%.

## Shapes

CTC and the hybrid share the front of the network and then split.

```mermaid
flowchart LR
  wav["16 kHz wave<br/>B x samples"] --> mel["log-mel<br/>B x 80 x T_10ms"]
  mel --> sub["8x subsample<br/>one vector / 80 ms"]
  sub --> enc["Conformer stack"]
  enc --> ctcpath["CTC only<br/>blank is id 0"]
  enc --> hybrid["RNN-T joint<br/>blank is id vocab"]
```

CTC time shrinks as 80 → 40 → 20 → 10 frequency bins, then a linear map to `d_model`. Blank is token 0 inside the 1024-way head. There is no token memory. Greedy decode is the argmax of each frame.

Hybrid subsampling keeps the convolution width at 256 and ends at 11 frequency bins (`256 × 11 = 2816`), then a linear map to `d_model`. Blank is a separate class at index `vocab_size`. A 640-wide LSTM reads the tokens already written. The joint adds the encoder vector and that state.

| `arch_id` | Layers | `d_model` | Heads | FFN | Front | Output | Measured |
| :--- | ---: | ---: | :--- | ---: | :--- | :--- | ---: |
| `v1_fastconformer_ctc` | 12 | 256 | 4 × 64 | 1024 | CTC conv, 10 bins | `Linear(256 → 1024)`, blank 0 | 20.0M |
| `v1_fastconformer_med` | 16 | 384 | 6 × 64 | 1536 | same CTC front | `Linear(384 → 1024)`, blank 0 | 58.9M |
| `v2_streaming_ctc` | 16 | 352 | 4 × 88 | 1408 | same CTC front | `Linear(352 → 512)`, blank 0 | 49.5M |
| `v3_rizeh_hybrid`, `v0` | 16 | 256 | 4 × 64 | 1024 | 256-ch conv, 2816 → 256 | LSTM 640, joint `256+640 → 640 → 1025`, CTC conv weight 0.3, blank 1024 | 31.63M |
| `amir_hybrid` | 16 | 384 | 6 × 64 | 1536 | 256-ch conv, 2816 → 384 | same LSTM 640 and joint width, blank 1024 | 63.74M |
| `v4_koochik_hybrid` | 17 | 512 | 8 × 64 | 2048 | 256-ch conv, 2816 → 512 | same LSTM 640, vocab registry 1280 | 114.6M |

Streaming for the hybrid rows is a 160 ms chunk, 5600 ms of left context, and 80 ms of right context. `v1` uses a 160 ms chunk and recomputes the clip. `v2` uses a 320 ms chunk and 160 ms of right context.

```mermaid
flowchart LR
  frame["encoder frame<br/>d_model"] --> joint["joint<br/>640"]
  lstm["LSTM 640<br/>tokens so far"] --> joint
  joint --> choice["vocab words or blank"]
  choice --> lstm
```

<details>
<summary><code>v1_fastconformer_ctc</code> — failure: blank collapse — WER 100% on 100 FLEURS lines</summary>

### Failure

Loss fell from about 25 to about 6 and stayed near 5.8 through step 2350. That is close to a uniform guess over 1024 tokens. The step-50 checkpoint decodes to empty text. CTC can keep a moderate lattice loss while the argmax of every frame is blank, and blank is id 0.

### WER

100% normalized WER on 100 FLEURS lines. No CER worth separating from that, because the hypothesis is empty.

### Architecture

12 layers, `d_model` 256, 4 heads of 64, FFN 1024, kernel 9, CTC `Linear(256 → 1024)`. Chunk 160 ms. No prediction network. Diagram: [`ARCHITECTURE.md`](../src/persian_stt/models/ARCHITECTURE.md). Config: [`configs/v1_fastconformer_ctc.yaml`](../configs/v1_fastconformer_ctc.yaml).

### Data

From-scratch training on the mixed loader (`yodalingua_fa`, `perle_fa_en_cs`, `fleurs_fa_ir`). Peak learning rate `1e-3`.

</details>

<details>
<summary><code>v2_streaming_ctc</code> — failure: blank collapse — WER 100% on 24 FLEURS validation clips</summary>

### Failure

On 128 FLEURS training clips the loss sat near 5.8–6.1 and the blank fraction reached 1.0. The saved step-250 checkpoint produced 24 empty transcripts on the held-out validation clips, clean and with 10 dB noise.

### WER

100% normalized WER and 100% CER, n=24. Ledger row `v2.0-modal-probe`.

### Architecture

16 layers, `d_model` 352, 4 heads, vocab 512, blank 0. Chunk 320 ms, right context 160 ms. Bounded streaming CTC, still no token LSTM.

### Data

128 FLEURS `fa_ir` training clips. 24 validation clips held out. Official test was not used.

</details>

<details>
<summary><code>v3_rizeh_hybrid</code> code-switch — failure: did not beat its start — WER 15.49% on 63 Persian clips</summary>

### Failure

The code-switch pass did not lower Persian WER. English-term recall stayed 0 on 24 Perle clips. These weights are `checkpoints/v3_rizeh_hybrid_fa_en/latest`. They are not `v0`.

### WER

Persian dev, n=63: 15.32% before, 15.49% after. CER 3.72% → 3.90%. Code-switch, n=24: 33.73% both times. Report: [`experiments/v3_rizeh_modal_report.json`](../experiments/v3_rizeh_modal_report.json).

### Architecture

16 layers, `d_model` 256, 4 heads of 64, FFN 1024, kernel 9. Prediction LSTM 640. Joint maps encoder 256 and LSTM 640 into 640, then 1025 classes. Blank is 1024. Auxiliary CTC is a 1×1 conv at weight 0.3. Measured size 31.63M. Vocab of this run's registry default is 1280. The published `v0` checkpoint uses 1024.

### Data

A mixed Persian train set plus a Perle Persian-English slice. Dev was 63 Persian clips and 24 code-switch clips, not FLEURS-100 and not Common Voice-200.

</details>

<details>
<summary><code>v0</code> — failure: plateau above 7% — WER 19.45% CV17-200 and 22.40% FLEURS-100</summary>

### Failure

Decode is not empty. The same Common Voice dev fell 25.51 → 20.48 → 20.05 → 19.71, then one more saved epoch reached 19.45 and the next epoch was stopped. Another pass of the same read-aloud speech is not moving like the first epoch. This is not a FLEURS win, and it is not under 7%.

### WER

Common Voice 17 Persian dev, 200 speaker-disjoint clips, `att_context` `[70, 1]`: **19.45%** normalized WER, **4.67%** CER. That is the published checkpoint, [`v0` on GitHub](https://github.com/amir-h-rassafi/light-weight-persian-stt/releases/tag/v0), local dir `checkpoints/v0-posttrain`. The three-epoch report at 19.71% is the earlier save: [`experiments/v3_rizeh_cv17_report.json`](../experiments/v3_rizeh_cv17_report.json).

FLEURS `fa_ir` test, first 100 filtered clips, same context and normalizer: **22.40%** WER, **6.79%** CER, 0 empty. [`experiments/v0_fleurs100.json`](../experiments/v0_fleurs100.json).

### Architecture

Same module as `v3_rizeh_hybrid`. Checkpoint `arch_spec.yaml`: vocab 1024, 16 layers, `d_model` 256, 4 heads, kernel 9, 8× subsample, 80 ms frames, chunk 160 ms, left context 5600 ms, right context 80 ms. License Apache-2.0. 31.63M.

### Data

Official Common Voice 17 Persian train, human-validated, down-votes removed, 0.8–16 s. Three epochs saw 27,617 clips, 29.22 h. The published epoch added up-voted `other` clips with dev and test speakers removed: 34,008 clips, 35.30 h, of which 6.08 h were the extra split.

</details>

<details>
<summary><code>givia</code> — failure: one epoch made it worse — WER 7.36% on 100 FLEURS clips</summary>

### Failure

The untouched checkpoint is the best one. One fine-tune epoch on FLEURS train moved a 7.40% watch to 12.90%. That run stays stopped.

### WER

100 FLEURS `fa_ir` clips, repository normalizer, laptop fp16: **7.36%** WER, **2.55%** CER. Checkpoint `checkpoints/givia_fleurs/best`. This is the same exam shape as the `v0` FLEURS-100 number (22.40%), not the Common Voice 19.45%.

### Architecture

Whisper encoder-decoder, about 809M parameters. It is not a Conformer and not an RNN-T. It does not fit the 64M cap.

### Data

The 7.36% figure is the untouched model. The failed epoch used FLEURS `fa_ir` train, 3013 clips, batch 4, learning rate `1e-5`.

</details>

<details>
<summary><code>v4_koochik_hybrid</code> — failure: code-switch got worse, and the net is past 64M — WER 11.70% on 63 clips</summary>

### Failure

Persian WER on the small mixed dev fell. Code-switch WER rose, and English-term recall stayed 0. The network is 114.6M, above the 64M cap set for `amir_hybrid`. Do not read 11.70% as a FLEURS or Common Voice score.

### WER

63 Persian clips: 13.43% → 11.70%. 24 code-switch clips: 30.15% → 34.33%. Report: [`experiments/v4_koochik_modal_report.json`](../experiments/v4_koochik_modal_report.json).

### Architecture

17 layers, `d_model` 512, 8 heads of 64, FFN 2048. Same 640-wide LSTM and joint style as `v3_rizeh_hybrid`. Registry vocab 1280. Config: [`configs/v4_koochik_hybrid_fa_en.yaml`](../configs/v4_koochik_hybrid_fa_en.yaml).

### Data

The multi-set code-switch recipe. Dev clips are the 63 + 24 split in the report.

</details>

<details>
<summary><code>amir_hybrid</code> — failure: gate not passed — WER 12.50% on 100 FLEURS clips after epoch 6</summary>

### Failure

The pass line is `fleurs100_gate`: normalized WER under 7% on the locked 100-clip watch. Six epochs finished at 12.50%, so the gate is false. 7.0% does not pass. `scripts/eval.py --fa-limit 100` prints the same gate. These weights are model v2, at `checkpoints/v2` and `checkpoints/amir_hybrid/best`. The report is [`experiments/amir_hybrid_report.json`](../experiments/amir_hybrid_report.json).

### WER

Same 100 FLEURS clips as `v0` at 22.40% / 6.79% and the untouched 809M model at 7.36% / 2.55%. Amir trained on the FLEURS train split, with these 100 test clips held out. The 7.36% line is that untouched model on the same clips. Train loss is the epoch mean of RNN-T + 0.3·CTC over 4560 steps, from the report. The sample still misses `مرزبندی`, written `مرضمندی`.

| Point | WER | CER | Empty | Train loss |
| :--- | ---: | ---: | ---: | ---: |
| Expanded start | 23.62% | 7.36% | 0 | — |
| Epoch 1 | 15.47% | 5.25% | 0 | 7.57 |
| Epoch 2 | 14.44% | 5.01% | 0 | 5.86 |
| Epoch 3 | 14.17% | 4.66% | 0 | 5.20 |
| Epoch 4 | 13.02% | 4.53% | 0 | 4.73 |
| Epoch 5 | 12.74% | 4.35% | 0 | 4.35 |
| Epoch 6 | 12.50% | 4.24% | 0 | 4.03 |

Learning rate `1e-5`, AdamW, six epochs, all completed. Cost $3.24 over 4446 GPU seconds. The $8 cap was not hit. `stop_reason` is `completed`. Model v2 weights are `checkpoints/v2` (gitignored) and the same files on volume `persian-stt-rizeh-v3` at `checkpoints/amir_hybrid/best`.

Stateful streaming ONNX export ([`onnx_streaming.py`](../src/persian_stt/models/onnx_streaming.py), [`export_onnx.py`](../scripts/export_onnx.py), [`amir_hybrid_onnx_eval.json`](../experiments/amir_hybrid_onnx_eval.json)): FP32 bundle **242.36 MB** matches PyTorch 3/3 exact tokens (`max_log_mel_abs_diff = 3.48e-4`); dynamic `QInt8` (`encoder_step.int8.onnx` + `decoder_step.int8.onnx`) with FP32 `joint_step.onnx` totals **99.03 MB** and scores **13.77% WER / 4.44% CER** on FLEURS-100 on CPU (`14.53 ms` mean, `24.84 ms` p95 per `160 ms` chunk, `RTF = 0.0921`).

### Architecture

16 layers, `d_model` 384, 6 heads of 64, FFN 1536. Convolution frontend stays 256 channels and projects 2816 → 384. Prediction LSTM and joint stay width 640. Vocab 1024, blank 1024. Measured **63.74M**. Class `AmirHybrid`. Config: [`configs/amir_hybrid.yaml`](../configs/amir_hybrid.yaml).

### Data

Human transcripts only. FLEURS `fa_ir` train, 3013 clips, repeated four times in the sampling list, plus Common Voice 17 Persian train, 27,619 clips, 29.22 h. The FLEURS test split is not training data. Rejected as labels: YodaLingua mishearings, the 373-hour Common Voice dump, gated Persian-Farsi-Speech, and YouTube or synthetic bundles. No model teacher rewrites these sentences. Training starts from the 31.63M hybrid copied into this wider net, with the new encoder channels at zero. A random start drove `ctc_blank` from 0.54 to 1.00 while the loss fell. The 809M model is the system the gate has to beat, and the model to use later on audio that has no human transcript.

</details>
