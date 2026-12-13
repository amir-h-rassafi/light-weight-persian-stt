"""Launch the real-time multi-model Persian STT, DSP lab & 20-speaker browser studio."""

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import uvicorn

from persian_stt.hardware import detect_hardware
from persian_stt.models import FastConformerCTC
from persian_stt.speaker import SherpaSpeakerEmbedder, SileroVoiceActivity
from persian_stt.web_app import create_app

ROOT = Path(__file__).resolve().parents[1]
SPEAKER_DIR = ROOT / "checkpoints" / "speaker"
SPEAKER_EVAL_JSON = ROOT / "experiments" / "speaker_eval.json"
KOOCHIK_EVAL_JSON = ROOT / "experiments" / "v4_koochik_eval.json"
KOOCHIK_MODAL_JSON = ROOT / "experiments" / "v4_koochik_modal_report.json"

SPEAKER_LABELS = {
    "wespeaker_en_voxceleb_resnet34_LM.onnx": (
        "WeSpeaker ResNet34-LM",
        0.34,
        "256-d ResNet34 • VoxCeleb LM (~56 ms CPU)",
    ),
    "campplus.onnx": (
        "3D-Speaker CAM++",
        0.34,
        "512-d Context-Aware TDNN (~30 ms CPU)",
    ),
    "3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx": (
        "3D-Speaker ERes2NetV2 (213ms — slow)",
        0.43,
        "192-d ERes2NetV2 Multi-Scale (~213 ms CPU)",
    ),
    "nemo_en_titanet_large.onnx": (
        "NeMo TitaNet-Large",
        0.28,
        "192-d Depthwise MegaBlock (~75 ms CPU)",
    ),
    "wespeaker_en_voxceleb_resnet293_LM.onnx": (
        "WeSpeaker ResNet293-LM (450ms — slow)",
        0.34,
        "256-d Deep ResNet293 (~450 ms CPU)",
    ),
}


def _koochik_v4_healthy() -> bool:
    if KOOCHIK_EVAL_JSON.exists():
        data = json.loads(KOOCHIK_EVAL_JSON.read_text(encoding="utf-8"))
        s0 = data.get("koochik_step0_ctx_70_1", {}).get("fleurs_clean", {}).get("wer_norm")
        v4 = data.get("koochik_v4_ctx_70_1", {}).get("fleurs_clean", {}).get("wer_norm")
        if s0 is not None and v4 is not None:
            return float(v4) <= float(s0) + 2.0
    if KOOCHIK_MODAL_JSON.exists():
        data = json.loads(KOOCHIK_MODAL_JSON.read_text(encoding="utf-8"))
        bef = data.get("before", {}).get("fa_dev", {}).get("wer_norm")
        aft = data.get("after_best", {}).get("fa_dev", {}).get("wer_norm")
        if bef is not None and aft is not None:
            return float(aft) <= float(bef) + 2.0
    return True


def _load_speaker_tuned_config() -> dict[str, Any]:
    if SPEAKER_EVAL_JSON.exists():
        data = json.loads(SPEAKER_EVAL_JSON.read_text(encoding="utf-8"))
        sel = data.get("selected_config")
        if isinstance(sel, dict) and sel.get("model"):
            return sel
    return {
        "model": "wespeaker_en_voxceleb_resnet34_LM.onnx",
        "frontend": "hpf",
        "threshold": 0.34,
        "new_speaker_margin": 0.08,
        "speaker_window_sec": 2.88,
        "min_speaker_sec": 1.60,
        "confirm_chunks": 2,
        "new_speaker_confirm_chunks": 3,
    }


def build_stt_registry(
    hw_device: str,
    *,
    checkpoint: str | None = None,
    zipformer: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], str]:
    from persian_stt.models.rizeh_hybrid import RizehHybridFastConformer
    from persian_stt.models.zipformer import ZipformerStream

    is_cuda = str(hw_device).startswith("cuda")
    dev_label = "CUDA BF16" if is_cuda else "CPU FP32"
    registry: dict[str, dict[str, Any]] = {}
    if checkpoint:
        ckpt_p = Path(checkpoint)
        registry["custom_checkpoint"] = {
            "label": f"Checkpoint ({ckpt_p.parent.name}/{ckpt_p.name})",
            "params": "custom",
            "backend": "fastconformer_ctc",
            "arch_summary": "FastConformer-CTC • PyTorch",
            "device": str(hw_device).upper(),
            "license": "MIT",
            "loader": lambda p=ckpt_p: FastConformerCTC.from_pretrained(p, device=hw_device).eval(),
        }

    v2_ckpt = ROOT / "checkpoints" / "v2"
    amir_ckpt = v2_ckpt if (v2_ckpt / "model.safetensors").exists() else ROOT / "checkpoints" / "amir_hybrid" / "best"
    if (amir_ckpt / "model.safetensors").exists():
        registry["amir_hybrid"] = {
            "label": "v2 (Apache-2.0)",
            "params": "63.7M",
            "backend": "amir_hybrid",
            "arch_summary": "16L FastConformer-Hybrid (RNN-T+CTC) • d=384 h=6 • 1024 BPE",
            "device": dev_label,
            "license": "Apache-2.0",
            "loader": lambda p=amir_ckpt: FastConformerCTC.from_pretrained(p, device=hw_device).eval(),
        }

    amir_onnx = ROOT / "checkpoints" / "amir_hybrid_onnx"
    if (amir_onnx / "encoder_step.int8.onnx").exists():
        from persian_stt.models.onnx_streaming import OnnxHybridStream

        registry["amir_hybrid_onnx_int8"] = {
            "label": "v2 ONNX INT8 (CPU)",
            "params": "63.7M INT8",
            "backend": "amir_hybrid_onnx_int8",
            "arch_summary": "16L Stateful ONNX INT8 (RNN-T) • Browser/CPU Ready",
            "device": "CPU INT8 (ONNX)",
            "license": "Apache-2.0",
            "loader": lambda p=amir_onnx: OnnxHybridStream(p, use_int8=True),
        }

    k_v4 = ROOT / "checkpoints" / "v4_koochik_hybrid_fa_en" / "latest"
    if (k_v4 / "model.safetensors").exists():
        registry["koochik_v4"] = {
            "label": "Koochik v4 Fine-Tuned (Apache-2.0)",
            "params": "114.8M",
            "backend": "koochik_v4",
            "arch_summary": "17L FastConformer-Hybrid (RNN-T+CTC) • d=512 h=8 • 1280 BPE",
            "device": dev_label,
            "license": "Apache-2.0",
            "loader": lambda p=k_v4: RizehHybridFastConformer.from_pretrained(p, device=hw_device).eval(),
        }

    k_base = ROOT / "checkpoints" / "koochik-0.9-base" / "shenava-koochik-0.9.nemo"
    if k_base.exists():
        registry["koochik_base"] = {
            "label": "Shenava Koochik 0.9 Base (Apache-2.0)",
            "params": "114.8M",
            "backend": "koochik_base",
            "arch_summary": "17L FastConformer-Hybrid (RNN-T+CTC) • d=512 h=8 • 1024 BPE",
            "device": dev_label,
            "license": "Apache-2.0",
            "loader": lambda p=k_base: RizehHybridFastConformer.from_nemo(
                p, extract_dir=p.parent / "extracted", device=hw_device
            ).eval(),
        }

    zip_dir = zipformer or (ROOT / "checkpoints" / "rizeh-v1.6")
    if zip_dir.exists():
        registry["zipformer_v1_6"] = {
            "label": "Rizeh v1.6 Zipformer INT4 (CPU)",
            "params": "45 MB",
            "backend": "zipformer",
            "arch_summary": "Multi-scale Zipformer2 Transducer • ONNX INT4 • ~2k tokens",
            "device": "CPU INT4 (ONNX)",
            "license": "CC-BY-4.0 / Research",
            "loader": lambda p=zip_dir: ZipformerStream(p),
        }

    r_cv17 = ROOT / "checkpoints" / "v3_rizeh_cv17" / "best"
    if (r_cv17 / "model.safetensors").exists():
        registry["rizeh_cv17"] = {
            "label": "Rizeh 0.9 CV17 Persian",
            "params": "31.6M",
            "backend": "rizeh_cv17",
            "arch_summary": "17L FastConformer-Hybrid (RNN-T+CTC) • d=256 h=4 • 1024 BPE",
            "device": dev_label,
            "license": "Apache-2.0",
            "loader": lambda p=r_cv17: RizehHybridFastConformer.from_pretrained(p, device=hw_device).eval(),
        }

    r_v3 = ROOT / "checkpoints" / "v3_rizeh_hybrid_fa_en" / "latest"
    if (r_v3 / "model.safetensors").exists():
        registry["rizeh_v3_fa_en"] = {
            "label": "Rizeh v3 FA+EN Pilot",
            "params": "32.8M",
            "backend": "rizeh_v3",
            "arch_summary": "17L FastConformer-Hybrid (RNN-T+CTC) • d=256 h=4 • 1280 BPE",
            "device": dev_label,
            "license": "Apache-2.0",
            "loader": lambda p=r_v3: RizehHybridFastConformer.from_pretrained(p, device=hw_device).eval(),
        }

    r_base = ROOT / "checkpoints" / "rizeh-0.9-base" / "shenava-rizeh-0.9.nemo"
    if r_base.exists():
        registry["rizeh_base"] = {
            "label": "Shenava Rizeh 0.9 Base",
            "params": "31.6M",
            "backend": "rizeh_base",
            "arch_summary": "17L FastConformer-Hybrid (RNN-T+CTC) • d=256 h=4 • 1024 BPE",
            "device": dev_label,
            "license": "Apache-2.0",
            "loader": lambda p=r_base: RizehHybridFastConformer.from_nemo(
                p, extract_dir=p.parent / "extracted", device=hw_device
            ).eval(),
        }

    if checkpoint:
        default_id = "custom_checkpoint"
    elif zipformer:
        default_id = "zipformer_v1_6"
    elif "amir_hybrid" in registry:
        default_id = "amir_hybrid"
    elif "koochik_v4" in registry and _koochik_v4_healthy():
        default_id = "koochik_v4"
    elif "koochik_base" in registry:
        default_id = "koochik_base"
    elif "zipformer_v1_6" in registry:
        default_id = "zipformer_v1_6"
    else:
        default_id = next(iter(registry), "stub")
    return registry, default_id


def build_speaker_registry(
    tuned: dict[str, Any],
    *,
    speaker_model_arg: str | None = None,
    threshold_arg: float | None = None,
) -> tuple[dict[str, dict[str, Any]], str]:
    registry: dict[str, dict[str, Any]] = {}
    if speaker_model_arg:
        p = Path(speaker_model_arg)
        spk_info = SPEAKER_LABELS.get(p.name, (p.stem, 0.36, "ONNX Speaker Embedder"))
        registry[p.name] = {
            "label": spk_info[0],
            "arch_summary": spk_info[2],
            "threshold": threshold_arg if threshold_arg is not None else float(tuned["threshold"]),
            "new_speaker_margin": float(tuned["new_speaker_margin"]),
            "speaker_window_sec": float(tuned["speaker_window_sec"]),
            "min_speaker_sec": float(tuned["min_speaker_sec"]),
            "confirm_chunks": int(tuned["confirm_chunks"]),
            "new_speaker_confirm_chunks": int(tuned["new_speaker_confirm_chunks"]),
            "speaker_frontend": str(tuned["frontend"]),
            "loader": lambda mp=str(p): SherpaSpeakerEmbedder(mp),
        }

    ordered_files = [
        fn for fn in SPEAKER_LABELS if (SPEAKER_DIR / fn).exists() and fn not in registry
    ]
    for fn in sorted(SPEAKER_DIR.glob("*.onnx")) if SPEAKER_DIR.exists() else []:
        if fn.name != "silero_vad.onnx" and fn.name not in ordered_files and fn.name not in registry:
            ordered_files.append(fn.name)

    for fn in ordered_files:
        p = SPEAKER_DIR / fn
        label, default_thr, arch_desc = SPEAKER_LABELS.get(fn, (fn, 0.36, "ONNX Speaker Embedder"))
        is_tuned = fn == tuned.get("model")
        registry[fn] = {
            "label": label,
            "arch_summary": arch_desc,
            "threshold": (
                threshold_arg
                if (threshold_arg is not None and is_tuned)
                else (float(tuned["threshold"]) if is_tuned else default_thr)
            ),
            "new_speaker_margin": float(tuned["new_speaker_margin"]),
            "speaker_window_sec": float(tuned["speaker_window_sec"]),
            "min_speaker_sec": float(tuned["min_speaker_sec"]),
            "confirm_chunks": int(tuned["confirm_chunks"]),
            "new_speaker_confirm_chunks": int(tuned["new_speaker_confirm_chunks"]),
            "speaker_frontend": str(tuned["frontend"]) if is_tuned else "hpf",
            "loader": lambda mp=str(p): SherpaSpeakerEmbedder(mp),
        }

    default_spk = Path(speaker_model_arg).name if speaker_model_arg else str(tuned.get("model"))
    if default_spk not in registry:
        default_spk = next(iter(registry), "default")
    return registry, default_spk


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
