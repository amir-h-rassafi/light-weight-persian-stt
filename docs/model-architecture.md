# Model architecture

- [Experiment tradeoffs](experiments.md) is the toggle list: model, failure, WER, architecture shape, and data. CTC and hybrid tensor shapes are drawn there.
- [v2 streaming FastConformer CTC](streaming-v2.md) documents the layer diagram, bounded lookahead, stream protocol and experiment results.
- [v1 FastConformer diagrams](../src/persian_stt/models/ARCHITECTURE.md) describe the historical 20M and 59M checkpoints.
- [Pretrained streaming evaluation](pretrained-streaming-evaluation.md) compares a pretrained compact Zipformer with the v2 baseline and records the revised latency targets.
- [Live mic architecture](live-mic.md) documents the browser audio path, speech gate, streaming Zipformer and speaker tracking.
- `v4_koochik_hybrid` ([configs/v4_koochik_hybrid_fa_en.yaml](../configs/v4_koochik_hybrid_fa_en.yaml), [rizeh_hybrid.py](../src/persian_stt/models/rizeh_hybrid.py)) runs the 114.8M Apache-2.0 `Shenava-Koochik-0.9` 17-layer (`d=512, h=8`) FastConformer-Hybrid with cache-aware `forward_chunk` streaming (`19.6 ms` median / `22.6 ms` p95 on RTX 3050 BF16 per 160 ms chunk, `1280` bilingual BPE vocab).
