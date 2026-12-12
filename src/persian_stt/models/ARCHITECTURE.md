# Model architecture

This file is the CTC stack only (`v1_fastconformer_ctc`, `v1_fastconformer_med`). Hybrid shapes, the 64M `amir_hybrid` shape, and the experiment tradeoff table are in [`docs/experiments.md`](../../../docs/experiments.md).

Streaming FastConformer-CTC for Iranian Persian and English code-switching. A 16 kHz waveform becomes one vector every 80 ms, and CTC learns to line those vectors up with the 1,024-token SentencePiece text. There is no separate language-model decoder in the network.

Code: [`fastconformer.py`](fastconformer.py). Shapes and the two registered ids: [`arch.py`](../arch.py). Log-mel frontend: [`audio.py`](../data/audio.py).

## Two sizes

Same frontend, same 8× causal subsampling, same kernel 9, same 1,024-way CTC head, same 160 ms chunk. Only width and depth change.

| `arch_id` | Layers | `d_model` | Heads | Feed-forward | Params | Role |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `v1_fastconformer_ctc` | 12 | 256 | 4 × 64 | 1024 | 20.0M | Laptop baseline |
| `v1_fastconformer_med` | 16 | 384 | 6 × 64 | 1536 | 58.9M | Largest tier under the 60 MB streaming cap |

Numbers below use the 20M model. The 58.9M model swaps 256 for 384 and runs 16 blocks instead of 12.

## Forward pass

```mermaid
flowchart LR
  wav["16 kHz waveform"] --> mel["Log-mel<br/>80 bins, 10 ms hop"]
  mel --> norm["Per-clip<br/>mean and variance"]
  norm --> aug["SpecAugment<br/>training only"]
  aug --> sub["Causal subsample 8x<br/>80 ms frames"]
  sub --> blocks["12 FastConformer blocks"]
  blocks --> ctc["CTC linear<br/>256 to 1024, blank 0"]
  ctc --> text["Greedy collapse<br/>SentencePiece text"]
```

The log-mel uses a 25 ms window and a 10 ms hop, then per-clip normalization. In training, SpecAugment masks up to 27 frequency bins and up to 40 frames. The stack never sees the raw wave.

One encoder frame is 80 ms. A live chunk is 160 ms, which is 2 frames. `stream_step` keeps the last 15 s of audio and runs this whole path again. There is no stored key/value cache. The convolutions are causal, so the recompute does not peek at future audio.

## Subsampling

Three stride-2 convolutions shrink time by 2×2×2 = 8. Attention then runs on 80 ms frames instead of every 10 ms frame. Time is left-padded, so each 3×3 kernel sits on the current frame and two past frames.

`conv1` is a normal convolution: the spectrogram has 1 channel and the stack needs 256. `dw` is depthwise (`groups=256`): one private 3×3 filter per channel, and the stride throws away every other frame and bin. `pw` is a 1×1 convolution that mixes those channels. A depthwise step plus a pointwise step is the cheap stand-in for a full 3×3. `out_proj` flattens the 10 leftover frequency bins (`256 × 10 = 2560`) and maps them back to 256. After that the frequency axis is gone.

```mermaid
flowchart LR
  img["1 channel<br/>time x 80"] --> conv1["conv1<br/>3x3, stride 2"]
  conv1 --> a["256 x T/2 x 40"]
  a --> dw2["dw2 depthwise<br/>3x3, stride 2"]
  dw2 --> pw2["pw2<br/>1x1"]
  pw2 --> b["256 x T/4 x 20"]
  b --> dw3["dw3 depthwise<br/>3x3, stride 2"]
  dw3 --> pw3["pw3<br/>1x1"]
  pw3 --> c["256 x T/8 x 10"]
  c --> proj["out_proj<br/>2560 to 256"]
  proj --> seq["one 256-d vector<br/>per 80 ms"]
```

## One FastConformer block

The block repeats 12 times. The two feed-forwards are added at half scale, so the pair counts as one residual.

```mermaid
flowchart LR
  x["x"] --> ffn1["x + 0.5 FFN<br/>256 to 1024, SiLU"]
  ffn1 --> attn["x + gated RoPE attention<br/>4 heads of 64"]
  attn --> conv["x + causal conv<br/>kernel 9, 640 ms left"]
  conv --> ffn2["x + 0.5 FFN"]
  ffn2 --> ln["LayerNorm"]
```

Attention is pre-norm. Rotary positions are applied to queries and keys. A sigmoid gate then scales each dimension of the attention output before the output projection. The convolution is a GLU followed by a depthwise kernel of size 9 that only looks left, about 640 ms.

The attention mask is boolean, shape `(batch, 1, time, time)`. With `chunk_frames` unset, a frame can see the whole clip except padding. With it set, a frame sees its own chunk and only 32 frames of left context, which is 2.56 s. Training uses the open mask on half the steps and a 160 ms or 320 ms chunk on the other half. Evaluation and the microphone path use the 160 ms chunk.

## CTC head

`Linear(256 → 1024)` produces one distribution per 80 ms frame. Id 0 is the blank. The other ids are the bilingual SentencePiece pieces. The training loss is CTC with `zero_infinity=True`, averaged per target token and then over the batch. Greedy decode takes the argmax, drops repeats, drops blanks, and runs SentencePiece. The planned auxiliary attention loss is not in `compute_loss`.
