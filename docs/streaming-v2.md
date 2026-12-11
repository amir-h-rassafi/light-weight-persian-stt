# v2 streaming FastConformer CTC

The `v2_streaming_ctc` preset has **49,484,320 parameters**, a **320 ms output chunk**, **160 ms of right context**, and **2.56 seconds of left context**. INT8 weights would occupy roughly 49.5 MB before packaging and quantization metadata. The export size and mobile performance still need measurement.

```mermaid
flowchart LR
    A["16 kHz mono PCM"] --> B["Causal log-mel<br/>80 bands, 10 ms hop"]
    B --> C["3 stride-2 convolutions<br/>8× subsampling, 80 ms stride"]
    C --> D["Projection + LayerNorm<br/>352 channels"]
    D --> E["38-frame window<br/>32 left + 4 core + 2 right"]
    E --> F["16 FastConformer blocks<br/>4 heads, kernel 9"]
    F --> G["Keep 4 core frames<br/>linear CTC head, 512 BPE pieces"]
    G --> H["Stateful CTC collapse<br/>cumulative partial and final text"]
```

Each block uses two half-scale feed-forward layers around gated rotary attention and a causal depthwise convolution. The frontend uses a 25 ms Hann window inside a left-padded 512-point FFT and normalizes each frame across mel bands. This keeps a frame's features independent of future audio and batch padding. Input LayerNorm and small residual projections at initialization help preserve acoustic differences reaching the encoder.

| Component | v1 | v2 |
| --- | --- | --- |
| Audio features | Whole-clip normalization, including padded frames | Causal features with per-frame normalization |
| Encoder at inference | Reprocesses up to 15 seconds per call | Processes one bounded left/core/right window per output chunk |
| Timing | 160 ms attention chunks | 320 ms output chunks with 160 ms right context |
| Decoder | Re-decodes the rolling transcript | Commits core frames once, carries the previous CTC token across chunks, and flushes the tail |
| Training check | Falling loss | Exact CTC alignment checks, blank fraction, fixed transcript probe, and held-out WER |

All 16 layers see the same bounded window. They cannot chain attention into audio beyond it. The next core overlaps the previous window, but it commits a distinct range of frames. The implementation recomputes bounded windows and retains raw audio for convolution and STFT history. It has no key/value cache.

The 480 ms budget describes audio availability at the first chunk boundary, before compute, transport and capture scheduling. Feed 160 ms packets so delivery aligns with that boundary. A client that only sends audio every 320 ms can delay the first window until 640 ms. One local FP32 run with 160 ms packets on a Ryzen 7 8845HS, four PyTorch threads and 10 seconds of synthetic audio measured 52.26 ms p95 per packet and an RTF of 0.163. Buffering plus that p95 was about 532 ms, outside the 500 ms goal even before browser and network overhead.

## Stream boundaries, noise and overlap

- Feed continuous mono PCM to `stream_step`. File callers can pass an absolute `start_sample` to trim previously received samples and reject gaps. Send one state per stream.
- Call `finish_stream` at the endpoint to emit any remaining frames. The microphone demo preserves pauses within a turn and flushes before sending the final transcript or acknowledging Stop. It uses an RMS threshold and an existing speaker ID heuristic.
- Training can add Gaussian noise at 5–20 dB SNR and mask spectrogram bands and frames. The Gaussian test does not establish robustness to real background speech. Packet overlap is handled by sample index. Simultaneous speakers in the same audio still require separation or a policy to flag the affected segment.

## What the experiments established

The v1 step-50, step-400 and step-500 checkpoints selected blank on every frame of 12 cached clips, including when given full attention. Distinct recordings produced nearly identical logits. The v1 step-3000 smoke checkpoint repeated the same text across nine clips of equal duration. The old smoke loader also cropped longer audio at six seconds while leaving its transcript intact.

The v2 [local overfit check](../experiments/v2_local_overfit.json) used two intact bilingual clips padded to equal duration. Loss fell from **19.31 to 0.00146** and both streamed transcripts matched at step 250. This is an audio-dependent memorization check on training examples.

The [Modal v2 probe](https://modal.com/apps/amir-rassafi/main/ap-t4eh1tfyreobiJPqWxnZOF) trained from scratch on 128 FLEURS Persian training clips and reserved 24 validation clips. Loss hit **6.13** with **100% blank frames** at step 25 and mostly stayed around 5.8–6.0. Alignment checks passed. The run was stopped on request, with the last log at step 350. The first attempt stopped during CPU preparation without allocating a GPU. In local evaluation, the saved step-250 checkpoint scored **100% normalized WER and CER** on all 24 validation clips, with 24 empty transcripts for both clean input and the 10 dB Gaussian test. See the [loss log](../experiments/v2_modal_loss.jsonl), [local evaluation](../experiments/v2_modal_local_eval.json) and [training procedure](training-approach.md#v20-streaming).

Lookahead and corrected supervision improved the streaming contract and made a small learning check possible. They did not prevent collapse on the varied training data. Sub-5% held-out WER remains a goal. The next accuracy experiment should compare a compatible pretrained encoder or teacher supervision before changing the decoder.
