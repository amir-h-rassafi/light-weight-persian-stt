"""Launch the real-time browser microphone, DSP denoiser & 20-speaker prototype."""

import argparse
from pathlib import Path

import torch
import uvicorn

from persian_stt.hardware import detect_hardware
from persian_stt.models import FastConformerCTC
from persian_stt.speaker import CamPlusOnnxEmbedder, SileroVoiceActivity
from persian_stt.web_app import create_app

ROOT = Path(__file__).resolve().parents[1]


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
    parser.add_argument("--speaker-model", default=None, help="Local speaker embedding ONNX model")
    parser.add_argument("--vad-model", default=None, help="Local Silero voice activity ONNX model")
    parser.add_argument("--max-speakers", type=int, default=20)
    parser.add_argument("--speaker-threshold", type=float, default=None)
    parser.add_argument("--no-denoise", action="store_true", help="Disable stateful DSP denoiser")
    args = parser.parse_args()
    torch.set_num_threads(4)

    default_v0 = ROOT / "checkpoints" / "v0-posttrain"
    default_v3 = ROOT / "checkpoints" / "v3_rizeh_hybrid_fa_en" / "latest"
    default_zip = ROOT / "checkpoints" / "rizeh-v1.6"
    default_spk = ROOT / "checkpoints" / "speaker" / "campplus.onnx"
    default_vad = ROOT / "checkpoints" / "speaker" / "silero_vad.onnx"

    stt_model = None
    if args.checkpoint:
        hw = detect_hardware()
        stt_model = FastConformerCTC.from_pretrained(args.checkpoint, device=hw.device)
        stt_model.eval()
        print(f"Loaded checkpoint from {args.checkpoint} on {hw.device}", flush=True)
    elif not args.zipformer and (
        (default_v0 / "model.safetensors").exists() or (default_v3 / "model.safetensors").exists()
    ):
        from persian_stt.models.rizeh_hybrid import RizehHybridFastConformer

        hw = detect_hardware()
        hybrid_dir = default_v0 if (default_v0 / "model.safetensors").exists() else default_v3
        stt_model = RizehHybridFastConformer.from_pretrained(hybrid_dir, device=hw.device)
        stt_model.eval()
        print(f"Loaded v3_rizeh_hybrid from {hybrid_dir} on {hw.device}", flush=True)
    elif args.zipformer or default_zip.exists():
        from persian_stt.models.zipformer import ZipformerStream

        zip_dir = args.zipformer or default_zip
        stt_model = ZipformerStream(zip_dir)
        print(f"Loaded Zipformer from {zip_dir} on CPU", flush=True)

    spk_path = args.speaker_model or (str(default_spk) if default_spk.exists() else None)
    vad_path = args.vad_model or (str(default_vad) if default_vad.exists() else None)
    embedder = CamPlusOnnxEmbedder(spk_path) if spk_path else None
    threshold = args.speaker_threshold if args.speaker_threshold is not None else (0.44 if embedder else 0.72)

    print(
        f"Pipeline: dsp={not args.no_denoise}, max_speakers={args.max_speakers}, "
        f"threshold={threshold}, speaker_onnx={bool(embedder)}, silero_vad={bool(vad_path)}",
        flush=True,
    )
    app = create_app(
        stt_model=stt_model,
        embedder=embedder,
        speaker_threshold=threshold,
        vad_rms_threshold=0.008,
        max_speakers=args.max_speakers,
        confirm_chunks=2,
        enable_dsp=not args.no_denoise,
        vad_factory=(lambda: SileroVoiceActivity(vad_path)) if vad_path else None,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
