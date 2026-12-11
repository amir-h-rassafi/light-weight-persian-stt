# FastConformer-CTC architecture

Shapes below are `v1_fastconformer_ctc` (20.0M): 12 layers, `d_model=256`, 4 heads. `v1_fastconformer_med` (58.9M) uses the same modules at 16 layers, `d_model=384`, 6 heads. Code: `fastconformer.py`. Spec: `src/persian_stt/arch.py`.

## Forward pass

```mermaid
flowchart TD
  wav["16 kHz waveform"] --> mel["Log-mel: 80 bins, 25 ms window, 10 ms hop"]
  mel --> norm["Per-clip mean and variance norm"]
  norm --> aug["SpecAugment, training only"]
  aug --> sub["CausalConvSubsampling8x"]
  sub --> blocks["12 FastConformer blocks"]
  blocks --> ctc["CTC linear: 256 to 1024, blank id 0"]
  ctc --> text["Greedy argmax, drop repeats and blanks, SentencePiece"]
```

One encoder frame is 80 ms. A live chunk is 160 ms, which is 2 frames. `stream_step` keeps the last 15 s of audio and runs this whole path again. There is no key/value cache.

## Subsampling stack

Three stride-2 convolutions. Time is left-padded, so a frame does not see future audio. `dw` is depthwise: one private 3×3 filter per channel. `pw` is a 1×1 mix across channels. Together they are a cheap stand-in for a full 3×3 convolution.

```mermaid
flowchart TD
  img["batch, 1, time, 80"] --> conv1["conv1: Conv2d 1 to 256, kernel 3, stride 2"]
  conv1 --> a["SiLU: time/2, 40 bins"]
  a --> dw2["dw2: depthwise kernel 3, stride 2, groups=256"]
  dw2 --> pw2["pw2: pointwise 1x1, then SiLU"]
  pw2 --> b["time/4, 20 bins"]
  b --> dw3["dw3: depthwise kernel 3, stride 2"]
  dw3 --> pw3["pw3: pointwise 1x1, then SiLU"]
  pw3 --> c["time/8, 10 bins, 256 channels"]
  c --> proj["out_proj: flatten 256 times 10, Linear 2560 to 256"]
  proj --> seq["batch, time/8, 256 — one vector per 80 ms"]
```

## One FastConformer block

The two feed-forwards are added at half scale, so the pair counts as one residual. This block repeats 12 times.

```mermaid
flowchart TD
  x["x"] --> ffn1["x + 0.5 * FFN: 256 to 1024, SiLU, back to 256"]
  ffn1 --> attn["x + gated RoPE attention: 4 heads of 64"]
  attn --> conv["x + causal conv, kernel 9, looking 640 ms left"]
  conv --> ffn2["x + 0.5 * FFN"]
  ffn2 --> ln["LayerNorm"]
```

Attention uses a boolean mask. With `chunk_frames` unset, a frame can see the whole clip. With it set, a frame sees its own 160 ms or 320 ms chunk and 32 frames (2.56 s) of left context. Training picks that at random on half the steps. Evaluation uses the 160 ms mask.
