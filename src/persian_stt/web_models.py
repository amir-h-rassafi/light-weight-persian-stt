"""Discover local speech and speaker models without loading their weights."""

import json
from functools import partial
from pathlib import Path
from typing import Any

from persian_stt.models import FastConformerCTC
from persian_stt.speaker import SherpaSpeakerEmbedder

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = ROOT / "checkpoints"
SPEAKER_DIR = CHECKPOINTS / "speaker"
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

    device_label = "CUDA BF16" if str(hw_device).startswith("cuda") else "CPU FP32"
    registry: dict[str, dict[str, Any]] = {}

    def add_hybrid(
        model_id: str, path: Path, label: str, params: str, architecture: str,
        *, backend: str | None = None,
    ) -> None:
        is_nemo = path.suffix == ".nemo"
        weights = path if is_nemo else path / "model.safetensors"
        if not weights.exists():
            return

        def load():
            if is_nemo:
                return RizehHybridFastConformer.from_nemo(
                    path, extract_dir=path.parent / "extracted", device=hw_device
                ).eval()
            model = FastConformerCTC if model_id == "amir_hybrid" else RizehHybridFastConformer
            return model.from_pretrained(path, device=hw_device).eval()

        registry[model_id] = {
            "label": label,
            "params": params,
            "backend": backend or model_id,
            "arch_summary": architecture,
            "device": device_label,
            "license": "Apache-2.0",
            "loader": load,
        }

    if checkpoint:
        path = Path(checkpoint)
        registry["custom_checkpoint"] = {
            "label": f"Checkpoint ({path.parent.name}/{path.name})",
            "params": "custom",
            "backend": "fastconformer_ctc",
            "arch_summary": "FastConformer-CTC • PyTorch",
            "device": str(hw_device).upper(),
            "license": "MIT",
            "loader": lambda: FastConformerCTC.from_pretrained(path, device=hw_device).eval(),
        }

    amir = CHECKPOINTS / "v2"
    if not (amir / "model.safetensors").exists():
        amir = CHECKPOINTS / "amir_hybrid" / "best"
    add_hybrid(
        "amir_hybrid", amir, "v2 (Apache-2.0)", "63.7M",
        "16L FastConformer-Hybrid (RNN-T+CTC) • d=384 h=6 • 1024 BPE",
    )

    amir_onnx = CHECKPOINTS / "amir_hybrid_onnx"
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

    add_hybrid(
        "koochik_v4", CHECKPOINTS / "v4_koochik_hybrid_fa_en" / "latest",
        "Koochik v4 Fine-Tuned (Apache-2.0)", "114.8M",
        "17L FastConformer-Hybrid (RNN-T+CTC) • d=512 h=8 • 1280 BPE",
    )
    add_hybrid(
        "koochik_base", CHECKPOINTS / "koochik-0.9-base" / "shenava-koochik-0.9.nemo",
        "Shenava Koochik 0.9 Base (Apache-2.0)", "114.8M",
        "17L FastConformer-Hybrid (RNN-T+CTC) • d=512 h=8 • 1024 BPE",
    )

    zip_dir = zipformer or (CHECKPOINTS / "rizeh-v1.6")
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

    add_hybrid(
        "rizeh_cv17", CHECKPOINTS / "v3_rizeh_cv17" / "best",
        "Rizeh 0.9 CV17 Persian", "31.6M",
        "17L FastConformer-Hybrid (RNN-T+CTC) • d=256 h=4 • 1024 BPE",
    )
    add_hybrid(
        "rizeh_v3_fa_en", CHECKPOINTS / "v3_rizeh_hybrid_fa_en" / "latest",
        "Rizeh v3 FA+EN Pilot", "32.8M",
        "17L FastConformer-Hybrid (RNN-T+CTC) • d=256 h=4 • 1280 BPE", backend="rizeh_v3",
    )
    add_hybrid(
        "rizeh_base", CHECKPOINTS / "rizeh-0.9-base" / "shenava-rizeh-0.9.nemo",
        "Shenava Rizeh 0.9 Base", "31.6M",
        "17L FastConformer-Hybrid (RNN-T+CTC) • d=256 h=4 • 1024 BPE",
    )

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
    explicit = Path(speaker_model_arg) if speaker_model_arg else None
    # Keep the explicit path first, then known models, then other ONNX files by name.
    paths = {explicit.name: explicit} if explicit else {}
    for name in SPEAKER_LABELS:
        path = SPEAKER_DIR / name
        if path.exists():
            paths.setdefault(name, path)
    for path in sorted(SPEAKER_DIR.glob("*.onnx")):
        if path.name != "silero_vad.onnx":
            paths.setdefault(path.name, path)

    for name, path in paths.items():
        fallback_label = path.stem if path == explicit else name
        label, threshold, description = SPEAKER_LABELS.get(
            name, (fallback_label, 0.36, "ONNX Speaker Embedder")
        )
        use_tuned = path == explicit or name == tuned.get("model")
        if use_tuned:
            threshold = threshold_arg if threshold_arg is not None else float(tuned["threshold"])
        registry[name] = {
            "label": label,
            "arch_summary": description,
            "threshold": threshold,
            "new_speaker_margin": float(tuned["new_speaker_margin"]),
            "speaker_window_sec": float(tuned["speaker_window_sec"]),
            "min_speaker_sec": float(tuned["min_speaker_sec"]),
            "confirm_chunks": int(tuned["confirm_chunks"]),
            "new_speaker_confirm_chunks": int(tuned["new_speaker_confirm_chunks"]),
            "speaker_frontend": str(tuned["frontend"]) if use_tuned else "hpf",
            "loader": partial(SherpaSpeakerEmbedder, str(path)),
        }

    default = explicit.name if explicit else str(tuned.get("model"))
    return registry, default if default in registry else next(iter(registry), "default")
