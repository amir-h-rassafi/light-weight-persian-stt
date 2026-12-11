"""Launch the real-time browser microphone & speaker-tracking prototype."""

import argparse
from pathlib import Path

import torch

import uvicorn

from persian_stt.hardware import detect_hardware
from persian_stt.models import FastConformerCTC
from persian_stt.speaker import OnnxSpeakerEmbedder, SileroVoiceActivity
from persian_stt.web_app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    models = parser.add_mutually_exclusive_group()
    models.add_argument(
        "--checkpoint",
        default=None,
        help="Optional FastConformerCTC checkpoint dir (e.g. checkpoints/smoke_v1/latest).",
    )
    models.add_argument("--zipformer", type=Path, help="Local Sherpa-ONNX model directory")
    parser.add_argument("--speaker-model", help="Local speaker embedding ONNX model")
    parser.add_argument("--vad-model", help="Local Silero voice activity ONNX model")
    args = parser.parse_args()
    torch.set_num_threads(4)

    stt_model = None
    if args.checkpoint:
        hw = detect_hardware()
        stt_model = FastConformerCTC.from_pretrained(args.checkpoint, device=hw.device)
        stt_model.eval()
        print(f"Loaded FastConformerCTC checkpoint from {args.checkpoint} on {hw.device}")

    elif args.zipformer:
        from persian_stt.models.zipformer import ZipformerStream

        stt_model = ZipformerStream(args.zipformer)
        print(f"Loaded Zipformer from {args.zipformer} on CPU", flush=True)

    embedder = OnnxSpeakerEmbedder(args.speaker_model) if args.speaker_model else None
    app = create_app(
        stt_model=stt_model,
        embedder=embedder,
        speaker_threshold=0.50 if embedder else 0.72,
        vad_rms_threshold=0.008,
        vad_factory=(lambda: SileroVoiceActivity(args.vad_model)) if args.vad_model else None,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
