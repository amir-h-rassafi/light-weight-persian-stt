"""Launch the real-time multi-model Persian STT, DSP lab & 20-speaker browser studio."""

import argparse
from pathlib import Path

import torch
import uvicorn

from persian_stt.hardware import detect_hardware
from persian_stt.speaker import SileroVoiceActivity
from persian_stt.web_app import create_app
from persian_stt.web_models import (
    SPEAKER_DIR,
    _load_speaker_tuned_config,
    build_speaker_registry,
    build_stt_registry,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--checkpoint", default=None, help="Optional FastConformerCTC checkpoint dir.")
    models.add_argument("--zipformer", type=Path, help="Local Sherpa-ONNX Zipformer directory.")
    parser.add_argument("--speaker-model", default=None, help="Local speaker embedding ONNX model.")
    parser.add_argument("--vad-model", default=None, help="Local Silero voice activity ONNX model.")
    parser.add_argument("--max-speakers", type=int, default=20)
    parser.add_argument("--speaker-threshold", type=float, default=None)
    parser.add_argument(
        "--pace",
        choices=("fast_160ms", "slow_240ms", "accurate_560ms"),
        default="fast_160ms",
        help="Default STT streaming frame preset & slow-speaker pause tolerance.",
    )
    parser.add_argument("--no-denoise", action="store_true", help="Disable stateful DSP denoiser.")
    args = parser.parse_args()
    torch.set_num_threads(4)

    hw = detect_hardware()
    stt_registry, default_stt_id = build_stt_registry(
        hw.device, checkpoint=args.checkpoint, zipformer=args.zipformer
    )
    stt_model = stt_registry[default_stt_id]["loader"]() if default_stt_id in stt_registry else None

    tuned = _load_speaker_tuned_config()
    spk_registry, default_spk_id = build_speaker_registry(
        tuned, speaker_model_arg=args.speaker_model, threshold_arg=args.speaker_threshold
    )
    embedder = spk_registry[default_spk_id]["loader"]() if default_spk_id in spk_registry else None

    default_vad = SPEAKER_DIR / "silero_vad.onnx"
    vad_path = args.vad_model or (str(default_vad) if default_vad.exists() else None)
    spk_meta = spk_registry.get(default_spk_id, {})

    print(
        f"Loaded default STT={default_stt_id} ({hw.device}, {len(stt_registry)} total) | "
        f"speaker={default_spk_id} thr={spk_meta.get('threshold', 0.34)} "
        f"({len(spk_registry)} total) | dsp={not args.no_denoise}",
        flush=True,
    )
    app = create_app(
        stt_model=stt_model,
        embedder=embedder,
        speaker_threshold=float(spk_meta.get("threshold", 0.34)),
        vad_rms_threshold=0.008,
        max_speakers=args.max_speakers,
        confirm_chunks=int(spk_meta.get("confirm_chunks", 2)),
        new_speaker_confirm_chunks=int(spk_meta.get("new_speaker_confirm_chunks", 3)),
        new_speaker_margin=float(spk_meta.get("new_speaker_margin", 0.08)),
        speaker_window_sec=float(spk_meta.get("speaker_window_sec", 2.88)),
        min_speaker_sec=float(spk_meta.get("min_speaker_sec", 1.60)),
        enable_dsp=not args.no_denoise,
        stt_frontend="hpf",
        speaker_frontend=str(spk_meta.get("speaker_frontend", "hpf")),
        stt_backend=str(stt_registry.get(default_stt_id, {}).get("backend", "custom")),
        speaker_model_name=str(spk_meta.get("label", default_spk_id)),
        vad_factory=(lambda: SileroVoiceActivity(vad_path)) if vad_path else None,
        stt_models=stt_registry,
        default_stt_model_id=default_stt_id,
        speaker_models=spk_registry,
        default_speaker_model_id=default_spk_id,
        default_pace_preset=args.pace,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
