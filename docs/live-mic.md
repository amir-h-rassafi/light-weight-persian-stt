# Live Persian captions and speaker tracking

```mermaid
flowchart LR
    Mic[Browser mic] --> Browser[Echo cancellation and noise suppression]
    Browser --> PCM[16 kHz mono PCM / 160 ms packets]
    PCM --> WS[Local WebSocket]
    WS --> Gate[Silero speech detection]
    Gate -->|Speech with pre-roll and short pauses| ASR[Rizeh Zipformer2 RNN-T / 320 ms streaming encoder]
    Gate -->|Voiced audio by turn| Voice[CAM++ voice embedding]
    Voice --> Match[Session speaker matching]
    ASR --> Captions[Live transcript]
    Match --> Captions
```

The browser requests echo cancellation and noise suppression. The server's Silero detector gates idle background audio and keeps two packets of pre-roll to preserve speech onset. Short pauses inside a turn stay in the recognizer's audio stream. Three consecutive packets classified as non-speech end the turn. Silero can add its own silence-detection delay before that count starts.

The pretrained [Shenava Rizeh v1.6 streaming export](https://huggingface.co/Reza2kn/Shenava-Rizeh-v1.6-sherpa-onnx) runs on the local CPU with an INT4 encoder and INT8 decoder and joiner. The ASR files total 43.8 MB. Adding the 29.6 MB CAM++ model and 2.2 MB Silero model brings the demo's model assets to about 76 MB, above the 60 MB target if the cap covers the whole pipeline.

The speaker tracker compares normalized CAM++ embeddings with per-session voice centroids. Matching starts after 640 ms of voiced audio, or at turn end for a shorter turn with at least 250 ms of speech. The similarity threshold is 0.50 for CAM++. Labels stay attached to the turn as its text changes. Once three slots are filled, a turn below the threshold displays **Speaker unknown** and leaves the saved centroids intact. Restarting the mic connection clears its speaker labels. The app does not persist audio, transcripts or voice embeddings.

This is pause-based speaker tracking. Two people talking at once, a quick handoff without a pause, or vocals from a nearby speaker can yield wrong captions or speaker labels. The gate can skip idle noise but does not separate audio sources during speech. The next evaluation should time-stamp speaker changes and overlap independently of the words, then measure speaker-attributed WER and the fraction of speech that receives the wrong speaker label. Measure live word and endpoint latency separately.

## Run locally

Install the optional runtime and obtain the streaming model files `streaming/encoder.int4.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx` and `tokens.txt` from the model repository above. Get the [English VoxCeleb CAM++ export](https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx) and the [Silero export](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) from sherpa-onnx. Keep weights in the ignored `checkpoints/` folder. The Rizeh weights carry the publisher's GPL-3.0-or-later license.

```bash
uv sync --extra demo
uv pip install sherpa-onnx==2.0.4
uv run --no-sync python scripts/run_web.py \
  --zipformer checkpoints/rizeh-v1.6 \
  --speaker-model checkpoints/speaker/campplus.onnx \
  --vad-model checkpoints/speaker/silero_vad.onnx --port 8001
```

Open [the local mic page](http://127.0.0.1:8001), allow microphone access and select **Start Microphone**. Pause briefly between speakers. Omit `--vad-model` to compare against the volume-based gate. For the replay smoke check, four pause-separated DeepMine turns from three speakers were labeled **1 → 2 → 3 → 1**, both clean and mixed with synthesized instrumental audio at +10 dB speech-to-music ratio. A WebSocket replay with a fourth voice returned **1 → 2 → 3 → unknown → 1**. Isolated synthetic noise and instrumental audio produced zero nonempty captions. These replays do not measure performance on real background music, live microphones, or overlapping conversation.
