# Phase 5 — INT8/ONNX Export, Live Mic Demo & HF Release

- **Laptop & Mobile Export:** Export `v1_fastconformer_ctc` (20.0M) / `v1_fastconformer_med` (58.9M) to FP16 and dynamic **INT8 ONNX (`~20–59 MB`)** for fast laptop CPU and mobile (`onnxruntime` / `sherpa-onnx` compatible) inference.
- **Real-Time Demo:** Live streaming CLI + RTL Persian Gradio microphone demo (`app.py`) with ring-buffer, VAD, and stateful chunk decoding.
- **Hugging Face Release:** Publish MIT `.safetensors` + `.onnx` weights, the `1,024`-token `fa-IR+en` SentencePiece model, and WER/CER/CS-WER/latency benchmarks to [`https://huggingface.co/amirrassafi`](https://huggingface.co/amirrassafi).
