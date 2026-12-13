# Streaming model architecture

AmirHybrid v2 has 63.7 million parameters. It carries attention, convolution and decoder state across chunks.

```mermaid
flowchart TD
    Audio["16 kHz mono audio"] --> Mel["80 log-mel bins every 10 ms"]
    Mel --> Sub["8× causal subsampling"]
    Sub --> Encoder["16 FastConformer blocks"]
    Encoder --> Joint["RNN-T joint network"]
    History["Previous tokens"] --> Predictor["640-unit LSTM"] --> Joint
    Joint --> Text["Streaming captions"]
    Encoder --> CTC["Auxiliary CTC loss during training"]
```

Each encoder frame spans an 80 ms step. The default 160 ms chunk contains two frames, with up to 5.6 seconds of left context and 80 ms of lookahead. Each block uses six attention heads, a width of 384 and a feed-forward width of 1,536.

The browser export uses INT8 for the encoder and decoder and FP32 for the joint network. The earlier `v2_streaming_ctc` experiment used CTC alone and produced empty transcripts.

[Model code](rizeh_hybrid.py) · [Config](../../../configs/amir_hybrid.yaml) · [ONNX export](onnx_streaming.py) · [Earlier CTC models](fastconformer.py) · [Results](../../../docs/experiments.md)
