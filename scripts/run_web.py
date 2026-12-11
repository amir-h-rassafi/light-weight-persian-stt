"""Launch the real-time browser microphone & speaker-tracking prototype."""

import argparse

import uvicorn

from persian_stt.hardware import detect_hardware
from persian_stt.models import FastConformerCTC
from persian_stt.web_app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional FastConformerCTC checkpoint dir (e.g. checkpoints/smoke_v1/latest).",
    )
    args = parser.parse_args()

    stt_model = None
    if args.checkpoint:
        hw = detect_hardware()
        stt_model = FastConformerCTC.from_pretrained(args.checkpoint, device=hw.device)
        stt_model.eval()
        print(f"Loaded FastConformerCTC checkpoint from {args.checkpoint} on {hw.device}")

    uvicorn.run(create_app(stt_model=stt_model), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
