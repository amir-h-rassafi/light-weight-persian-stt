# Phase 5 — INT8/ONNX Export, Live Mic Demo & HF Release

- **Laptop & Mobile Export:** Export `v1_fastconformer_ctc` to FP16 and dynamic **INT8 ONNX (`~60 MB`)** for fast laptop CPU and mobile (`onnxruntime` / `sherpa-onnx` compatible) inference.
- **Real-Time Demo:** Live streaming CLI + RTL Persian Gradio microphone demo (`app.py`) with ring-buffer, VAD, and stateful chunk decoding.
- **Hugging Face Release:** Publish MIT `.safetensors` + `.onnx` weights, the `512`-token `fa-IR` SentencePiece model, and WER/latency benchmarks to [`https://huggingface.co/amirrassafi`](https://huggingface.co/amirrassafi).
