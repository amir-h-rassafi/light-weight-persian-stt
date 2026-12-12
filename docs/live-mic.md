# Live Persian Studio, Decoupled DSP & 20-Speaker Tracking

```mermaid
flowchart LR
    Mic["Browser Mic (AudioWorklet 160 ms)"] -->|PCM16 <= 10 KB queue| WS["WebSocket /ws/live"]
    WS --> DSP["Decoupled DSP Front-End"]
    DSP -->|"STT Feed: hpf (85 Hz–6.4 kHz)"| STT["Streaming STT (Amir Hybrid v1 63.7M CUDA / Koochik v4 / Zipformer)"]
    DSP -->|"VAD + Viz: Full Wiener + AGC (pre-AGC 50 fps FFT)"| VAD["Silero VAD Anti-Click Gate"]
    DSP -->|"Speaker Feed: hpf (no Wiener)"| SPK["ONNX Speaker Embedder (WeSpeaker ResNet34-LM)"]
    SPK --> Track["Anchor + 5 Prototypes + EMA Tracker (max 20)"]
    STT --> UI["Single-Viewport RTL Studio UI + Bidi LTR English"]
    Track --> UI
```

## Simplified Studio UI & Deployment Split
- **Single-viewport layout (`src/persian_stt/static/index.html`):** Fits inside one non-scrolling desktop viewport (`100dvh`), keeping only **Live Transcript** (internal sticky **Auto-Scroll**, `<bdi dir="ltr">` English isolation, click-to-rename speaker chips) beside three panels:
  1. **Live Pipeline Architecture:** Interactive SVG diagram updating live when switching STT model, speaker model, DSP front-end, or speaking pace (`fast_160ms` `[70,1]`, `slow_240ms` `[70,2]`, `accurate_560ms` `[70,6]`).
  2. **Spectrum Analyzer (`0–8 kHz`):** Overlay of raw mic FFT, cleaned pre-AGC spectrum, estimated noise floor, and active filter attenuation `|H(f)|`.
  3. **2D Signal & Filter Waterfalls (`50 fps`, `20 ms` pre-AGC frames):** Apples-to-apples EMA-smoothed Raw Mic Input vs. Cleaned Output (pre-AGC so noise cuts are clearly visible) plus a dark-background `0 → 36 dB` filter-cut heatmap (`#060910 → #1d4ed8 → #06b6d4 → #f59e0b → #f43f5e`).
- **GitHub Pages, Cloudflare Pages & HF Spaces split:** Static UI is mirrored at `docs/demo/index.html` and connects via `?backend=` or the `⚙ Backend` toggle to any local server, Cloudflare Tunnel, or Docker Space ([GitHub Pages + HF guide](deploy-github-hf.md), [Cloudflare Pages + Tunnel guide](deploy-cloudflare.md)).

## Decoupled DSP Front-End & Anti-Click VAD (`src/persian_stt/dsp.py`, `speaker.py`)
- **Bandpass + Wiener separation:** All stages share an `85 Hz` 4th-order Butterworth HPF and `6.4 kHz` 2nd-order LPF (`hpf`). **STT** and **Speaker** default to `hpf` to preserve voice formants and timbre; **Silero VAD** and live visualizations use `full` (Wiener + AGC). Note that wideband/in-band music overlapping `85 Hz–6.4 kHz` cannot be separated by fixed IIR + stationary Wiener filtering alone and requires a lightweight neural denoiser in a future iteration.
- **Anti-click VAD:** `SileroVoiceActivity` enforces `min_onset_frames=2` (~`64 ms`) and `min_speech_band_ratio=0.35` (`250 Hz–3.8 kHz` vs full-band energy) to drop short keyboard clicks and high-frequency tones.

### Front-End A/B WER (`rizeh_v1_6_zipformer`, `experiments/frontend_ab.json`)
| Front-End | FLEURS-50 Clean WER / CER | FLEURS-50 10 dB Noise WER | Common Voice fa-50 WER |
| :--- | :---: | :---: | :---: |
| `raw` (unfiltered) | `8.47%` / `3.02%` | `10.90%` | `13.13%` |
| `hpf` (`85 Hz–6.4 kHz`, default) | `8.71%` / **`2.92%`** | `11.29%` | **`12.74%`** |
| `full` (`HPF + Wiener + AGC`) | `8.94%` / `3.07%` | `12.00%` | `12.74%` |

## 20-Speaker Benchmark (`experiments/speaker_eval.json`, held-out `report` split)
`StreamingSpeakerDiarizer` resets the embedding ring after `480 ms` of silence (`speaker_reset_silence_sec=0.48`), uses `1.92 s` windows / `0.96 s` min speech, 5 prototypes + EMA centroids, and 1-hop fast return confirmation:

| Configuration | Speaker Acc | Turn Acc | Return Recall | Missed Speakers | False New | Embed p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (`campplus.onnx`, `full`, `thr=0.44`) | `0.5436` | `0.5212` | `0.5996` | `1.9333` | `0.00` | `34.12 ms` |
| **Tuned default (`wespeaker_en_voxceleb_resnet34_LM.onnx`, `hpf`, `thr=0.30`)** | **`0.7028`** | **`0.7828`** | **`0.9139`** | **`0.9333`** | **`0.00`** | `48.54 ms` |

## Run Locally
```bash
uv run python scripts/run_web.py --port 8000 --pace fast_160ms
# Open http://127.0.0.1:8000
```

## Future Roadmap: Shared Sessions & P2P Speaker Correction
- **Room sync via WebRTC DataChannel:** Share transcripts, speaker cluster IDs, and human rename events across browsers joined to the same room code without routing raw PCM mic audio through peers.
- **P2P speaker feedback loop:** Allow any participant clicking *Merge / Fix Speaker* on a misattributed turn to broadcast a signed turn correction (`turn_id`, target cluster centroid update) so all connected clients converge on corrected multi-speaker labels in real time.
