"""Real-time Starlette WebSocket prototype: DSP denoiser -> streaming STT || 20-speaker tracker."""

import asyncio
import gc
import json
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

from persian_stt.arch import ARCH_REGISTRY, BaseSTT
from persian_stt.dsp import StreamingSpeechEnhancer
from persian_stt.speaker import (
    CamPlusOnnxEmbedder,
    MelStatsEmbedder,
    SherpaSpeakerEmbedder,
    SpeakerDecision,
    SpeakerEmbedder,
    StreamingSpeakerDiarizer,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_INDEX = STATIC_DIR / "index.html"
DEMO_DIR = Path(__file__).resolve().parents[2] / "docs" / "demo"
SAMPLE_RATE = 16000
CHUNK_MS = 160
PREROLL_MAX_SAMPLES = int(SAMPLE_RATE * 0.32)  # 320 ms onset preroll held in samples
MIN_SPEAKER_SAMPLES = int(SAMPLE_RATE * 0.64)
SPEAKER_WINDOW_SAMPLES = int(SAMPLE_RATE * 1.44)
SILENCE_CHUNKS_TO_FINAL = 3

PACE_PRESETS: dict[str, dict[str, Any]] = {
    "fast_160ms": {
        "label": "Fast (160 ms [70,1] • 1.3s pause)",
        "chunk_frames": 2,
        "chunk_ms": 160,
        "silence_end_sec": 1.28,
        "speaker_window_sec": 2.88,
    },
    "slow_240ms": {
        "label": "Slow / Balanced (240 ms [70,2] • 1.9s pause)",
        "chunk_frames": 3,
        "chunk_ms": 240,
        "silence_end_sec": 1.92,
        "speaker_window_sec": 3.52,
    },
    "accurate_560ms": {
        "label": "Slow & Accurate (560 ms [70,6] • 2.4s pause)",
        "chunk_frames": 7,
        "chunk_ms": 560,
        "silence_end_sec": 2.40,
        "speaker_window_sec": 4.00,
    },
}


class LiveSTT(Protocol):
    def stream_step(self, chunk_16k: torch.Tensor, state: Any = None) -> tuple[str, Any]: ...


class DemoStubSTT(BaseSTT):
    """Placeholder BaseSTT used when no trained ASR checkpoint is loaded."""

    spec = ARCH_REGISTRY["v1_fastconformer_ctc"]

    def compute_loss(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        raise NotImplementedError("Training loss is implemented in Phase 3.")

    def decode_greedy(self, wav_16k: torch.Tensor, lengths: torch.Tensor) -> list[str]:
        return [
            f"[listening {length.item() / SAMPLE_RATE:.1f}s — awaiting ASR weights]"
            for length in lengths
        ]

    def stream_step(
        self, chunk_16k: torch.Tensor, state: Any | None = None
    ) -> tuple[str, Any]:
        total_samples = int(state or 0) + int(chunk_16k.numel())
        sec = total_samples / SAMPLE_RATE
        return f"[prototype mic active {sec:.1f}s — awaiting ASR weights]", total_samples

    def finish_stream(self, state: Any) -> tuple[str, Any]:
        sec = int(state or 0) / SAMPLE_RATE
        return f"[prototype mic active {sec:.1f}s — awaiting ASR weights]", None


def _step_stt_stream(
    stt: LiveSTT, chunk_16k: torch.Tensor, state: Any, chunk_frames: int
) -> tuple[str, Any]:
    if getattr(stt, "supports_chunk_frames", False):
        return stt.stream_step(chunk_16k, state, chunk_frames=chunk_frames)  # type: ignore[call-arg]
    return stt.stream_step(chunk_16k, state)


def _finish_stt_stream(
    stt: LiveSTT, state: Any, fallback_text: str, chunk_frames: int = 2
) -> str:
    finish_fn = getattr(stt, "finish_stream", None)
    if callable(finish_fn) and state is not None:
        if getattr(stt, "supports_chunk_frames", False):
            text, _ = finish_fn(state, chunk_frames=chunk_frames)
        else:
            text, _ = finish_fn(state)
        return str(text)
    return fallback_text


def create_app(
    stt_model: LiveSTT | None = None,
    embedder: SpeakerEmbedder | None = None,
    speaker_threshold: float = 0.44,
    vad_rms_threshold: float = 0.012,
    max_speakers: int = 20,
    confirm_chunks: int = 2,
    enable_dsp: bool = True,
    vad_factory: Callable[[], Callable[[torch.Tensor], bool]] | None = None,
    min_speaker_sec: float | None = None,
    speaker_window_sec: float | None = None,
    silence_end_sec: float | None = None,
    stt_frontend: str = "hpf",
    speaker_frontend: str = "hpf",
    new_speaker_margin: float | None = None,
    new_speaker_confirm_chunks: int | None = None,
    stt_backend: str = "custom",
    speaker_model_name: str = "melstats",
    stt_models: dict[str, dict[str, Any]] | None = None,
    default_stt_model_id: str | None = None,
    speaker_models: dict[str, dict[str, Any]] | None = None,
    default_speaker_model_id: str | None = None,
    default_pace_preset: str = "fast_160ms",
) -> Starlette:
    """Create Starlette app: decoupled DSP frontends -> VAD -> parallel STT + diarizer."""
    stt_registry: dict[str, dict[str, Any]] = dict(stt_models) if stt_models else {}
    if not stt_registry:
        init_id = default_stt_model_id or ("default" if stt_model is not None else "stub")
        stt_registry[init_id] = {
            "label": stt_backend if stt_model is not None else "Demo Stub",
            "params": "",
            "backend": stt_backend if stt_model is not None else "stub",
            "loader": (lambda m=stt_model: m) if stt_model is not None else DemoStubSTT,
            "instance": stt_model if stt_model is not None else DemoStubSTT(),
        }
    current_stt_id = default_stt_model_id if default_stt_model_id in stt_registry else next(iter(stt_registry))

    spk_registry: dict[str, dict[str, Any]] = dict(speaker_models) if speaker_models else {}
    if not spk_registry:
        init_spk_id = default_speaker_model_id or "default"
        spk_registry[init_spk_id] = {
            "label": speaker_model_name,
            "threshold": speaker_threshold,
            "loader": (lambda e=embedder: e) if embedder is not None else MelStatsEmbedder,
            "instance": embedder if embedder is not None else MelStatsEmbedder(),
        }
    current_spk_id = (
        default_speaker_model_id if default_speaker_model_id in spk_registry else next(iter(spk_registry))
    )

    model_lock = threading.Lock()
    non_torch_stt_cache: dict[str, LiveSTT] = {}
    spk_cache: dict[str, SpeakerEmbedder] = {}
    current_torch_id: str | None = None
    current_torch_model: LiveSTT | None = None
    active_stt: LiveSTT
    if stt_model is not None:
        active_stt = stt_model
        init_backend = str(stt_registry[current_stt_id].get("backend", stt_backend))
        if init_backend in ("zipformer", "stub"):
            non_torch_stt_cache[current_stt_id] = active_stt
        else:
            current_torch_id = current_stt_id
            current_torch_model = active_stt
        model_loaded = True
    elif stt_registry[current_stt_id].get("instance") is not None:
        active_stt = stt_registry[current_stt_id]["instance"]
        model_loaded = stt_registry[current_stt_id].get("backend") != "stub"
    else:
        active_stt = stt_registry[current_stt_id]["loader"]()
        init_backend = str(stt_registry[current_stt_id].get("backend", stt_backend))
        if init_backend in ("zipformer", "stub"):
            non_torch_stt_cache[current_stt_id] = active_stt
        else:
            current_torch_id = current_stt_id
            current_torch_model = active_stt
        model_loaded = init_backend != "stub"

    current_stt_backend = str(stt_registry[current_stt_id].get("backend", stt_backend))
    if embedder is not None:
        active_embedder: SpeakerEmbedder = embedder
        spk_cache[current_spk_id] = active_embedder
    elif spk_registry[current_spk_id].get("instance") is not None:
        active_embedder = spk_registry[current_spk_id]["instance"]
        spk_cache[current_spk_id] = active_embedder
    else:
        active_embedder = spk_registry[current_spk_id]["loader"]()
        spk_cache[current_spk_id] = active_embedder

    default_stt_mode = stt_frontend if enable_dsp else "raw"
    default_pace = (
        default_pace_preset if default_pace_preset in PACE_PRESETS else "fast_160ms"
    )

    def _spk_params(
        meta: dict[str, Any], emb: SpeakerEmbedder, pace_key: str | None = None
    ) -> dict[str, Any]:
        is_onnx = isinstance(emb, (CamPlusOnnxEmbedder, SherpaSpeakerEmbedder))
        pace = PACE_PRESETS[pace_key or default_pace]
        thr = float(meta.get("threshold", speaker_threshold))
        min_s = float(meta.get("min_speaker_sec", min_speaker_sec if min_speaker_sec is not None else (1.60 if is_onnx else 0.64)))
        if speaker_window_sec is not None and pace_key is None:
            default_win = speaker_window_sec
        elif "speaker_window_sec" in meta and (pace_key or default_pace) == "fast_160ms":
            default_win = float(meta["speaker_window_sec"])
        else:
            default_win = float(pace["speaker_window_sec"]) if is_onnx else 1.44
        if silence_end_sec is not None and pace_key is None:
            default_sil = silence_end_sec
        elif "silence_end_sec" in meta and (pace_key or default_pace) == "fast_160ms":
            default_sil = float(meta["silence_end_sec"])
        else:
            default_sil = float(pace["silence_end_sec"]) if is_onnx else 0.48
        win_s = float(meta.get("speaker_window_sec", default_win) if (pace_key is None and default_pace == "fast_160ms") else default_win)
        sil_s = float(meta.get("silence_end_sec", default_sil) if (pace_key is None and default_pace == "fast_160ms") else default_sil)
        mgn = float(meta.get("new_speaker_margin", new_speaker_margin if new_speaker_margin is not None else (0.08 if is_onnx else 0.04)))
        conf = int(meta.get("confirm_chunks", confirm_chunks))
        nconf = int(meta.get("new_speaker_confirm_chunks", new_speaker_confirm_chunks if new_speaker_confirm_chunks is not None else (3 if is_onnx else confirm_chunks)))
        spk_fe = str(meta.get("speaker_frontend", speaker_frontend)) if enable_dsp else "raw"
        return {
            "label": str(meta.get("label", speaker_model_name)),
            "is_onnx": is_onnx,
            "threshold": thr,
            "min_speaker_sec": min_s,
            "speaker_window_sec": win_s,
            "silence_end_sec": sil_s,
            "new_speaker_margin": mgn,
            "confirm_chunks": conf,
            "new_speaker_confirm_chunks": nconf,
            "speaker_frontend": spk_fe,
        }

    def _make_diarizer(emb: SpeakerEmbedder, params: dict[str, Any]) -> StreamingSpeakerDiarizer:
        return StreamingSpeakerDiarizer(
            emb,
            threshold=params["threshold"],
            new_speaker_margin=params["new_speaker_margin"],
            max_speakers=max_speakers,
            confirm_chunks=params["confirm_chunks"],
            new_speaker_confirm_chunks=params["new_speaker_confirm_chunks"],
            enforce_confirm_on_turn_start=params["is_onnx"],
            min_speaker_sec=params["min_speaker_sec"],
            speaker_window_sec=params["speaker_window_sec"],
            silence_end_sec=params["silence_end_sec"],
            speaker_hop_sec=0.32 if params["is_onnx"] else 0.16,
            sample_rate=SAMPLE_RATE,
        )

    def _select_stt(model_id: str) -> tuple[str, LiveSTT, str]:
        nonlocal active_stt, current_stt_id, current_stt_backend, current_torch_id, current_torch_model, model_loaded
        with model_lock:
            if model_id not in stt_registry:
                raise KeyError(f"Unknown STT model {model_id!r}")
            meta = stt_registry[model_id]
            backend = str(meta.get("backend", "custom"))
            if meta.get("instance") is not None:
                loaded = meta["instance"]
            elif backend in ("zipformer", "stub"):
                if model_id not in non_torch_stt_cache:
                    non_torch_stt_cache[model_id] = meta["loader"]()
                loaded = non_torch_stt_cache[model_id]
            else:
                if current_torch_id == model_id and current_torch_model is not None:
                    loaded = current_torch_model
                else:
                    # Free previous GPU PyTorch model before allocating next so 6 GB VRAM never OOMs
                    if current_stt_id == current_torch_id:
                        active_stt = DemoStubSTT()
                    current_torch_model = None
                    current_torch_id = None
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    loaded = meta["loader"]()
                    current_torch_model = loaded
                    current_torch_id = model_id
            active_stt = loaded
            current_stt_id = model_id
            current_stt_backend = backend
            model_loaded = backend != "stub"
            return current_stt_id, active_stt, current_stt_backend

    def _select_speaker(spk_id: str) -> tuple[str, SpeakerEmbedder, dict[str, Any]]:
        nonlocal active_embedder, current_spk_id
        with model_lock:
            if spk_id not in spk_registry:
                raise KeyError(f"Unknown speaker model {spk_id!r}")
            meta = spk_registry[spk_id]
            if spk_id not in spk_cache:
                spk_cache[spk_id] = meta["instance"] if meta.get("instance") is not None else meta["loader"]()
            active_embedder = spk_cache[spk_id]
            current_spk_id = spk_id
            return current_spk_id, active_embedder, _spk_params(meta, active_embedder)

    def _status_snapshot() -> dict[str, Any]:
        with model_lock:
            spk_meta = spk_registry[current_spk_id]
            sp = _spk_params(spk_meta, active_embedder, default_pace)
            pace = PACE_PRESETS[default_pace]
            return {
                "status": "ok",
                "sample_rate": SAMPLE_RATE,
                "chunk_ms": CHUNK_MS,
                "pace_preset": default_pace,
                "stt_chunk_frames": pace["chunk_frames"],
                "stt_chunk_ms": pace["chunk_ms"],
                "model_loaded": model_loaded,
                "stt_model_id": current_stt_id,
                "stt_backend": current_stt_backend if model_loaded else "stub",
                "speaker_model_id": current_spk_id,
                "speaker_model": sp["label"],
                "dsp_enabled": enable_dsp,
                "stt_frontend": default_stt_mode,
                "speaker_frontend": sp["speaker_frontend"],
                "speech_filter": vad_factory is not None,
                "speaker_threshold": sp["threshold"],
                "max_speakers": max_speakers,
                "speaker_window_ms": round(1000.0 * sp["speaker_window_sec"]),
                "silence_end_ms": round(1000.0 * sp["silence_end_sec"]),
                "available_models": [
                    {
                        "id": mid,
                        "label": str(m.get("label", mid)),
                        "params": str(m.get("params", "")),
                        "backend": str(m.get("backend", "custom")),
                        "arch_summary": str(m.get("arch_summary", m.get("backend", "custom"))),
                        "device": str(m.get("device", "auto")),
                        "license": str(m.get("license", "Apache-2.0")),
                    }
                    for mid, m in stt_registry.items()
                ],
                "available_speaker_models": [
                    {
                        "id": sid,
                        "label": str(s.get("label", sid)),
                        "threshold": float(s.get("threshold", speaker_threshold)),
                        "arch_summary": str(s.get("arch_summary", "ONNX Speaker Embedder")),
                    }
                    for sid, s in spk_registry.items()
                ],
                "available_paces": [
                    {"id": pid, "label": p["label"], "chunk_ms": p["chunk_ms"]}
                    for pid, p in PACE_PRESETS.items()
                ],
            }

    async def index(_: Any) -> HTMLResponse:
        return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))

    async def browser_worker(_: Any) -> Response:
        return Response(
            (STATIC_DIR / "browser_stt_worker.js").read_text(encoding="utf-8"),
            media_type="application/javascript",
        )

    async def health(_: Any) -> JSONResponse:
        return JSONResponse(_status_snapshot())

    async def api_config(request: Request) -> JSONResponse:
        nonlocal default_stt_mode, default_pace
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": "Invalid JSON"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "Expected JSON object"}, status_code=400)

        loop = asyncio.get_running_loop()
        if "stt_frontend" in body:
            mode = str(body["stt_frontend"])
            if mode not in ("raw", "hpf", "full"):
                return JSONResponse({"error": f"Invalid stt_frontend {mode!r}"}, status_code=400)
            default_stt_mode = mode if enable_dsp else "raw"
        if "pace_preset" in body and body["pace_preset"] is not None:
            p_key = str(body["pace_preset"])
            if p_key not in PACE_PRESETS:
                return JSONResponse({"error": f"Invalid pace_preset {p_key!r}"}, status_code=400)
            default_pace = p_key

        try:
            if "stt_model" in body and body["stt_model"] is not None:
                await loop.run_in_executor(None, _select_stt, str(body["stt_model"]))
            if "speaker_model" in body and body["speaker_model"] is not None:
                await loop.run_in_executor(None, _select_speaker, str(body["speaker_model"]))
        except KeyError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

        return JSONResponse(_status_snapshot())

    async def ws_live(websocket: WebSocket) -> None:
        await websocket.accept()
        full_enh = StreamingSpeechEnhancer(sample_rate=SAMPLE_RATE, mode="full") if enable_dsp else None
        hpf_enh = StreamingSpeechEnhancer(sample_rate=SAMPLE_RATE, mode="hpf") if enable_dsp else None
        with model_lock:
            sess_stt_id = current_stt_id
            sess_stt = active_stt
            sess_stt_backend = current_stt_backend
            sess_spk_id = current_spk_id
            sess_embedder = active_embedder
            sess_pace_id = default_pace
            sess_chunk_frames = int(PACE_PRESETS[sess_pace_id]["chunk_frames"])
            sess_spk_params = _spk_params(spk_registry[current_spk_id], active_embedder, sess_pace_id)
            active_stt_frontend = default_stt_mode
        diarizer = _make_diarizer(sess_embedder, sess_spk_params)
        voice_activity = vad_factory() if vad_factory else None
        preroll: list[torch.Tensor] = []
        preroll_samples = 0
        stt_state: Any = None
        last_text = ""
        pool = ThreadPoolExecutor(max_workers=2)
        loop = asyncio.get_running_loop()

        def _push_preroll(chunk: torch.Tensor) -> None:
            nonlocal preroll_samples
            preroll.append(chunk)
            preroll_samples += chunk.numel()
            while len(preroll) > 1 and preroll_samples - preroll[0].numel() >= PREROLL_MAX_SAMPLES:
                preroll_samples -= preroll.pop(0).numel()

        def _base_payload(
            msg_type: str,
            rms: float,
            snr_db: float,
            viz: dict[str, Any] | None = None,
            proc_ms: float | None = None,
        ) -> dict[str, Any]:
            payload: dict[str, Any] = {
                "type": msg_type,
                "num_speakers": diarizer.num_speakers,
                "max_speakers": max_speakers,
                "speaker_threshold": sess_spk_params["threshold"],
                "speaker_model_id": sess_spk_id,
                "stt_model_id": sess_stt_id,
                "stt_frontend": active_stt_frontend,
                "pace_preset": sess_pace_id,
                "stt_chunk_ms": int(PACE_PRESETS[sess_pace_id]["chunk_ms"]),
                "rms": round(rms, 4),
                "snr_db": round(snr_db, 1),
            }
            if proc_ms is not None:
                payload["chunk_proc_ms"] = round(proc_ms, 1)
            if viz is not None:
                payload["viz"] = viz
            return payload

        def _spk_fields(dec: SpeakerDecision) -> dict[str, Any]:
            return {
                "speaker_id": dec.speaker_id,
                "is_same_speaker": dec.is_same_speaker,
                "is_new_speaker": dec.is_new_speaker,
                "similarity": dec.similarity,
            }

        async def _finish_turn(
            rms: float, snr_db: float, proc_ms: float, viz: dict[str, Any] | None = None
        ) -> None:
            nonlocal stt_state, last_text
            final_text = _finish_stt_stream(sess_stt, stt_state, last_text, sess_chunk_frames)
            dec = diarizer.flush_turn()
            payload = _base_payload("final", rms, snr_db, viz, proc_ms)
            payload.update(_spk_fields(dec))
            payload["text"] = final_text
            await websocket.send_json(payload)
            stt_state = None
            last_text = ""

        try:
            while True:
                msg = await websocket.receive()
                if msg["type"] == "websocket.disconnect":
                    break

                if msg.get("text") is not None:
                    cmd = json.loads(msg["text"])
                    action = cmd.get("action")
                    if action == "reset":
                        if full_enh is not None:
                            full_enh.reset()
                        if hpf_enh is not None:
                            hpf_enh.reset()
                        diarizer.reset()
                        preroll.clear()
                        preroll_samples = 0
                        voice_activity = vad_factory() if vad_factory else None
                        stt_state = None
                        last_text = ""
                        await websocket.send_json({"type": "reset", "status": "ok"})
                    elif action == "finish":
                        if diarizer.voiced_total:
                            await _finish_turn(0.0, 0.0, 0.0)
                        await websocket.send_json({"type": "stopped"})
                    elif action == "config":
                        mode = str(cmd.get("stt_frontend", active_stt_frontend))
                        if mode in ("raw", "hpf", "full"):
                            active_stt_frontend = mode if enable_dsp else "raw"
                        if cmd.get("stt_model") is not None:
                            req_stt = str(cmd["stt_model"])
                            if req_stt in stt_registry:
                                if diarizer.voiced_total > 0 and stt_state is not None:
                                    await _finish_turn(0.0, 0.0, 0.0)
                                sess_stt_id, sess_stt, sess_stt_backend = await loop.run_in_executor(
                                    pool, _select_stt, req_stt
                                )
                                stt_state = None
                                last_text = ""
                            else:
                                await websocket.send_json({"type": "error", "error": f"Unknown stt_model {req_stt!r}"})
                                continue
                        if cmd.get("speaker_model") is not None:
                            req_spk = str(cmd["speaker_model"])
                            if req_spk in spk_registry:
                                sess_spk_id, sess_embedder, sess_spk_params = await loop.run_in_executor(
                                    pool, _select_speaker, req_spk
                                )
                                with model_lock:
                                    sess_spk_params = _spk_params(
                                        spk_registry[sess_spk_id], sess_embedder, sess_pace_id
                                    )
                                diarizer = _make_diarizer(sess_embedder, sess_spk_params)
                            else:
                                await websocket.send_json({"type": "error", "error": f"Unknown speaker_model {req_spk!r}"})
                                continue
                        if cmd.get("pace_preset") is not None:
                            req_pace = str(cmd["pace_preset"])
                            if req_pace in PACE_PRESETS:
                                if diarizer.voiced_total > 0 and stt_state is not None:
                                    await _finish_turn(0.0, 0.0, 0.0)
                                sess_pace_id = req_pace
                                sess_chunk_frames = int(PACE_PRESETS[req_pace]["chunk_frames"])
                                with model_lock:
                                    sess_spk_params = _spk_params(
                                        spk_registry[sess_spk_id], sess_embedder, sess_pace_id
                                    )
                                diarizer.silence_end_samples = max(
                                    1, int(SAMPLE_RATE * sess_spk_params["silence_end_sec"])
                                )
                                diarizer.win_samples = max(
                                    diarizer.min_samples,
                                    int(SAMPLE_RATE * sess_spk_params["speaker_window_sec"]),
                                )
                            else:
                                await websocket.send_json({"type": "error", "error": f"Invalid pace_preset {req_pace!r}"})
                                continue
                        sess_meta = stt_registry[sess_stt_id]
                        spk_meta_s = spk_registry[sess_spk_id]
                        await websocket.send_json(
                            {
                                "type": "config",
                                "stt_frontend": active_stt_frontend,
                                "stt_model_id": sess_stt_id,
                                "stt_backend": sess_stt_backend,
                                "arch_summary": str(sess_meta.get("arch_summary", sess_stt_backend)),
                                "device": str(sess_meta.get("device", "auto")),
                                "speaker_model_id": sess_spk_id,
                                "speaker_model": sess_spk_params["label"],
                                "speaker_arch_summary": str(
                                    spk_meta_s.get("arch_summary", sess_spk_params["label"])
                                ),
                                "speaker_threshold": sess_spk_params["threshold"],
                                "speaker_frontend": sess_spk_params["speaker_frontend"],
                                "pace_preset": sess_pace_id,
                                "stt_chunk_ms": int(PACE_PRESETS[sess_pace_id]["chunk_ms"]),
                            }
                        )
                    continue

                raw = msg.get("bytes")
                if not raw:
                    continue
                if len(raw) % 2 or len(raw) > SAMPLE_RATE * 2:
                    await websocket.close(code=1003, reason="Expected at most 1 s of mono PCM16")
                    return

                t0 = time.perf_counter()
                pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                raw_wav = torch.from_numpy(pcm)
                if raw_wav.numel() == 0:
                    continue

                spk_fe = sess_spk_params["speaker_frontend"]
                # Stage 1: Decoupled DSP frontends (full -> VAD + viz; hpf/raw/full -> STT & speaker)
                if full_enh is not None and hpf_enh is not None:
                    den_full = full_enh.process_chunk(raw_wav, include_viz=True)
                    hpf_wav = hpf_enh.process_chunk(raw_wav, include_viz=False).clean_wav
                    vad_wav = den_full.clean_wav
                    rms, snr_db, den_viz = den_full.clean_rms, den_full.est_snr_db, den_full.viz
                    stt_wav = (
                        raw_wav
                        if active_stt_frontend == "raw"
                        else (hpf_wav if active_stt_frontend == "hpf" else vad_wav)
                    )
                    spk_wav = (
                        raw_wav
                        if spk_fe == "raw"
                        else (vad_wav if spk_fe == "full" else hpf_wav)
                    )
                else:
                    vad_wav = stt_wav = spk_wav = raw_wav
                    rms = float(raw_wav.pow(2).mean().sqrt())
                    snr_db = 20.0
                    den_viz = None

                # Stage 2: Speech gating on full denoised signal
                is_speech = voice_activity(vad_wav) if voice_activity is not None else rms >= vad_rms_threshold

                if is_speech:
                    speech = torch.cat((*preroll, stt_wav)) if preroll else stt_wav
                    preroll.clear()
                    preroll_samples = 0

                    # Stage 3: Parallel Streaming STT + Per-Chunk Diarizer
                    stt_fut = loop.run_in_executor(
                        pool, _step_stt_stream, sess_stt, speech, stt_state, sess_chunk_frames
                    )
                    diar_fut = loop.run_in_executor(pool, diarizer.process, spk_wav, True)
                    (next_text, next_state), spk_step = await asyncio.gather(stt_fut, diar_fut)

                    if spk_step.switched_from is not None:
                        proc_ms = (time.perf_counter() - t0) * 1000.0
                        fin_payload = _base_payload("final", rms, snr_db, den_viz, proc_ms)
                        fin_payload.update(
                            {
                                "speaker_id": spk_step.switched_from,
                                "is_same_speaker": True,
                                "is_new_speaker": False,
                                "similarity": spk_step.decision.similarity if spk_step.decision else 0.0,
                                "text": _finish_stt_stream(
                                    sess_stt, stt_state, last_text, sess_chunk_frames
                                ),
                            }
                        )
                        await websocket.send_json(fin_payload)
                        next_text, next_state = await loop.run_in_executor(
                            pool, _step_stt_stream, sess_stt, stt_wav, None, sess_chunk_frames
                        )

                    last_text, stt_state = next_text, next_state
                    proc_ms = (time.perf_counter() - t0) * 1000.0
                    part_payload = _base_payload("partial", rms, snr_db, den_viz, proc_ms)
                    dec = spk_step.decision or SpeakerDecision("Speaker …", True, False, 0.0)
                    part_payload.update(_spk_fields(dec))
                    part_payload["text"] = last_text
                    await websocket.send_json(part_payload)
                else:
                    if diarizer.voiced_total > 0:
                        stt_fut = loop.run_in_executor(
                            pool, _step_stt_stream, sess_stt, stt_wav, stt_state, sess_chunk_frames
                        )
                        diar_fut = loop.run_in_executor(pool, diarizer.process, spk_wav, False)
                        (last_text, stt_state), spk_step = await asyncio.gather(stt_fut, diar_fut)
                        if spk_step.turn_ended:
                            proc_ms = (time.perf_counter() - t0) * 1000.0
                            fin_text = _finish_stt_stream(
                                sess_stt, stt_state, last_text, sess_chunk_frames
                            )
                            fin_payload = _base_payload("final", rms, snr_db, den_viz, proc_ms)
                            dec = spk_step.decision or SpeakerDecision("Speaker …", True, False, 0.0)
                            fin_payload.update(_spk_fields(dec))
                            fin_payload["text"] = fin_text
                            await websocket.send_json(fin_payload)
                            stt_state = None
                            last_text = ""
                            continue
                    elif voice_activity is not None:
                        _push_preroll(stt_wav)

                    await websocket.send_json(_base_payload("silence", rms, snr_db, den_viz))
        except WebSocketDisconnect:
            return
        finally:
            pool.shutdown(wait=False)

    routes: list[Any] = [
        Route("/", index),
        Route("/browser_stt_worker.js", browser_worker),
        Route("/health", health),
        Route("/api/config", api_config, methods=["POST"]),
        WebSocketRoute("/ws/live", ws_live),
    ]
    if (DEMO_DIR / "models").is_dir():
        routes.append(Mount("/models", app=StaticFiles(directory=str(DEMO_DIR / "models")), name="models"))
    if (DEMO_DIR / "ort").is_dir():
        routes.append(Mount("/ort", app=StaticFiles(directory=str(DEMO_DIR / "ort")), name="ort"))

    return Starlette(
        middleware=[
            Middleware(
                CORSMiddleware,
                allow_origins=["*"],
                allow_methods=["GET", "POST", "OPTIONS"],
                allow_headers=["*"],
            )
        ],
        routes=routes,
    )
