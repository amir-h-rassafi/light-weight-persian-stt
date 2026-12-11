# Live Persian captions and 20-speaker tracking

```mermaid
flowchart LR
    Mic[Browser mic] --> PCM[16 kHz mono PCM / 160 ms chunks]
    PCM --> WS[Local WebSocket]
    WS --> DSP[DSP: 80 Hz HPF + 7.6 kHz LPF + Wiener denoiser + AGC]
    DSP --> Gate[Silero VAD speech gate]
    Gate -->|Clean voiced audio + preroll| STT[Streaming STT: Rizeh Zipformer2 / FastConformer]
    Gate -->|Parallel per-chunk 1.44s voiced window| Feat[80-bin CMN Kaldi Fbank + F0 pitch]
    Feat --> Cam[CAM++ ONNX 512-d]
    Cam --> Track[20-speaker anchor+EMA tracker with 2-chunk confirmation]
    STT --> Captions[RTL live captions]
    Track --> Captions
```

- **Separated 3-stage pipeline:**
  1. **Signal processing (`src/persian_stt/dsp.py`):** Stateful 80 Hz Butterworth high-pass, 7.6 kHz low-pass, overlap-add adaptive Wiener spectral denoiser (22 ms lookahead), and voiced AGC run before VAD, STT, and speaker ID.
  2. **Streaming STT (`<= 1 s` delay):** Consumes only denoised, Silero-VAD-gated audio.
  3. **Parallel per-chunk speaker engine (`src/persian_stt/speaker.py`):** Extracts 80-bin mean-normalized Kaldi fbank features + pitch and runs `campplus.onnx` via ONNX Runtime **in parallel** on every voiced chunk, tracking up to **20 speakers** (`Speaker 1`..`Speaker 20`) with clean anchor + EMA centroids and 2-chunk confirmation.

## Run locally

Models live in `checkpoints/` (`rizeh-v1.6/`, `speaker/campplus.onnx`, `speaker/silero_vad.onnx`). `scripts/run_web.py` auto-detects them:

```bash
uv sync --all-extras
uv run python scripts/run_web.py --port 8000
# Open http://127.0.0.1:8000
```
