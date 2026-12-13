# Speech recognition architecture

**AmirHybrid v2** is the 63.7M-parameter model in Live Studio. Its configuration key is `amir_hybrid`. The earlier `v2_streaming_ctc` experiment has a different decoder.

[Live audio path](../../../README.md#architecture) · [Model code](rizeh_hybrid.py) · [Training](../../../docs/training-approach.md) · [Benchmarks](../../../docs/experiments.md)

## AmirHybrid v2

```mermaid
flowchart TD
    Audio["16 kHz mono audio"] --> Mel["80 log-mel bins every 10 ms"]
    Mel --> Sub["8× causal subsampling"]
    Sub --> Encoder["16 FastConformer blocks"]
    Encoder --> Joint["RNN-T joint network"]
    Encoder --> CTC["Auxiliary CTC head during training"]
    Predictor["640-unit LSTM"] --> Joint
    Joint --> Choice{"Greedy decode"}
    Choice -->|Blank| Advance["Advance one audio frame"]
    Choice -->|Token| Tokens["SentencePiece tokens"]
    Tokens --> Predictor
    Tokens --> Text["Live captions"]
```

| Stage | Computation |
| --- | --- |
| Features | 25 ms Hann window, 10 ms hop, 512-point FFT and 80 mel filters |
| Subsampling | Three stride-2 convolutions reduce time by 8×. Project 256 channels × 11 frequency bins to 384 features per 80 ms frame. |
| Encoder block | Half-step feed-forward → relative-position attention → causal convolution → half-step feed-forward → layer normalization. Six heads of 64, feed-forward width 1,536, convolution kernel 9. |
| Decoder | A one-layer LSTM tracks emitted tokens. The joint network combines audio and prediction vectors at width 640 and scores 1,024 tokens plus blank ID 1,024. |

**Training.** Expand the 256-wide Rizeh checkpoint to 384 channels, initialize the added channels to zero and optimize `RNN-T loss + 0.3 × CTC loss`. [Training script](../../../modal_amir_train.py)

**Inference.** Greedy decoding emits up to eight tokens per frame. A blank advances the audio without updating the LSTM. The browser loads four ONNX graphs. Pre-encoding and the joint network use FP32. The encoder and decoder steps use dynamic INT8 quantization. [Export code](onnx_streaming.py) · [Bundle dimensions](../../../experiments/amir_hybrid_onnx_eval.json)

## Streaming state

The microphone delivers 160 ms packets. The recognizer buffers one 80 ms frame before processing complete chunks. Within each chunk, frames can attend to one another. Each layer caches up to 70 past attention frames (5.6 s) and eight convolution frames. The decoder keeps its LSTM state and tokens until the turn ends.

| Pace | Encoder frames per chunk | Chunk duration | Silence before finalizing |
| --- | ---: | ---: | ---: |
| Fast | 2 | 160 ms | 1.28 s |
| Balanced | 3 | 240 ms | 1.92 s |
| Accurate | 7 | 560 ms | 2.40 s |

These are the Studio defaults with the bundled browser worker or the WeSpeaker server setup. A pause can delay the final transcript while partial captions are already visible. At the end of a turn, the recognizer flushes the remaining frames. [Browser worker](../static/browser_stt_worker.js) · [Server](../web_app.py)

## Model variants

The [registry](../arch.py) defines six FastConformer configurations. Dimensions below are layers × width. Vocabulary sizes follow each configuration. Earlier Rizeh and Koochik checkpoints can have 1,024 tokens before English vocabulary expansion.

| Configuration | Encoder | Heads | Vocabulary | Streaming method |
| --- | ---: | ---: | ---: | --- |
| [AmirHybrid v2](../../../configs/amir_hybrid.yaml) | 16 × 384 | 6 | 1,024 | Cached RNN-T |
| [Rizeh hybrid](../../../configs/v3_rizeh_hybrid_fa_en.yaml) | 16 × 256 | 4 | 1,280 | Cached RNN-T |
| [Koochik hybrid](../../../configs/v4_koochik_hybrid_fa_en.yaml) | 17 × 512 | 8 | 1,280 | Cached RNN-T |
| [Streaming CTC v2](../../../configs/v2_streaming_ctc.yaml) | 16 × 352 | 4 | 512 | 320 ms core with 160 ms lookahead |
| [Small CTC v1](../../../configs/v1_fastconformer_ctc.yaml) | 12 × 256 | 4 | 1,024 | Recompute up to 15 s |
| [Medium CTC v1](../../../configs/v1_fastconformer_med.yaml) | 16 × 384 | 6 | 1,024 | Recompute up to 15 s |

The [CTC models](fastconformer.py) collapse repeated predictions and drop blank ID 0. [Streaming CTC](streaming.py) commits only the central frames of each window, carrying the last token across boundaries.

The server also supports [Rizeh v1.6 Zipformer](zipformer.py) through sherpa-onnx. This separate transducer uses an INT4 encoder, INT8 decoder and joiner, and modified beam search with four active paths. [Server model discovery](../web_models.py)
