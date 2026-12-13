# Live captions

[Live Studio](https://stt.rassafi.com) downloads the model on first use. Allow microphone access and start speaking. In browser mode, AmirHybrid v2 and Silero run locally. Choose **Backend** to send audio to a server for speaker tracking.

## Local server files

The [server](../scripts/run_web.py) discovers models under `checkpoints/`. Weights are stored separately from Git.

| Feature | Files under `checkpoints/` |
| --- | --- |
| AmirHybrid v2 | `v2/model.safetensors`, `v2/arch_spec.yaml`, `v2/tokenizer.model` |
| Speech detection | `speaker/silero_vad.onnx` |
| Speaker tracking | `speaker/wespeaker_en_voxceleb_resnet34_LM.onnx` |

The server also looks for v2 in `amir_hybrid/best/`. Follow the [local setup](../README.md#run-the-server-locally) and check [server health](http://127.0.0.1:8000/health).

## Audio and speaker labels

**Browser.** The worker runs Silero on filtered audio and keeps two packets (320 ms) to preserve speech onset. It sends partial and final captions to Studio under a single speaker label. [Browser worker](../src/persian_stt/static/browser_stt_worker.js)

**Server.** Studio sends 16 kHz mono PCM16 packets to `/ws/live`. The server runs transcription and voice matching in parallel. Silero detects speech when installed. Otherwise, the server uses the audio level. [Server code](../src/persian_stt/web_app.py)

The server filters audio to 85 Hz–6.4 kHz for recognition and voice matching. Silero gets additional noise reduction and gain control. On 50 noisy FLEURS clips, stronger filtering raised Rizeh’s word error rate from 11.29% to 12.00%. [Filter comparison](../experiments/frontend_ab.json)

WeSpeaker tracks up to 20 speakers. Click a label to rename it. On the held-out test, it labeled **78.3% of turns** correctly and recognized **91.4% of returns**. Overlapping speech can still confuse the labels. [Speaker results](../experiments/speaker_eval.json)

### How the server tracks turns

1. At the fast preset, WeSpeaker starts after 960 ms of speech. Every 320 ms it compares up to 1.92 seconds of voiced audio with the session’s speaker profiles.
2. A 480 ms pause clears the voice window. The profiles remain available for returning speakers.
3. A confirmed switch finalizes the previous transcript and replays the boundary packet for the new speaker. A longer pause ends the turn according to the selected pace.

[Speaker tracker](../src/persian_stt/speaker.py) · [Streaming state and pace settings](../src/persian_stt/models/ARCHITECTURE.md#streaming-state)
