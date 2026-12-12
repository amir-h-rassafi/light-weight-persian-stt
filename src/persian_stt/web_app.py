"""Real-time Starlette WebSocket prototype: DSP denoiser -> streaming STT || 20-speaker tracker."""

import asyncio
import json
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from persian_stt.arch import ARCH_REGISTRY, BaseSTT
from persian_stt.dsp import StreamingSpeechEnhancer
from persian_stt.speaker import (
    CamPlusOnnxEmbedder,
    MelStatsEmbedder,
    OnlineSpeakerTracker,
    SpeakerDecision,
    SpeakerEmbedder,
)

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
SAMPLE_RATE = 16000
CHUNK_MS = 320
MIN_SPEAKER_SAMPLES = int(SAMPLE_RATE * 0.64)
SPEAKER_WINDOW_SAMPLES = int(SAMPLE_RATE * 1.44)
SILENCE_CHUNKS_TO_FINAL = 3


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


def _finish_stt_stream(stt: LiveSTT, state: Any, fallback_text: str) -> str:
    finish_fn = getattr(stt, "finish_stream", None)
    if callable(finish_fn) and state is not None:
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
) -> Starlette:
    """Create Starlette app: DSP filter -> VAD -> parallel STT + per-chunk speaker tracking."""
    active_stt: LiveSTT = stt_model if stt_model is not None else DemoStubSTT()
    active_embedder: SpeakerEmbedder = embedder if embedder is not None else MelStatsEmbedder()
    model_loaded = stt_model is not None
    is_camplus = isinstance(active_embedder, CamPlusOnnxEmbedder)
    min_spk_samples = int(
        SAMPLE_RATE * (min_speaker_sec if min_speaker_sec is not None else (1.60 if is_camplus else 0.64))
    )
    win_spk_samples = int(
        SAMPLE_RATE * (speaker_window_sec if speaker_window_sec is not None else (2.88 if is_camplus else 1.44))
    )
    silence_end_samples = int(
        SAMPLE_RATE * (silence_end_sec if silence_end_sec is not None else (1.28 if is_camplus else 0.48))
    )

    async def index(_: Any) -> HTMLResponse:
        return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))

    async def health(_: Any) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "sample_rate": SAMPLE_RATE,
                "chunk_ms": CHUNK_MS,
                "model_loaded": model_loaded,
                "dsp_enabled": enable_dsp,
                "speech_filter": vad_factory is not None,
                "speaker_threshold": speaker_threshold,
                "max_speakers": max_speakers,
                "speaker_window_ms": round(1000.0 * win_spk_samples / SAMPLE_RATE),
            }
        )

    async def ws_live(websocket: WebSocket) -> None:
        await websocket.accept()
        enhancer = StreamingSpeechEnhancer(sample_rate=SAMPLE_RATE) if enable_dsp else None
        tracker = OnlineSpeakerTracker(
            threshold=speaker_threshold,
            new_speaker_margin=0.10 if is_camplus else 0.04,
            max_speakers=max_speakers,
            confirm_chunks=confirm_chunks,
            new_speaker_confirm_chunks=3 if is_camplus else confirm_chunks,
            enforce_confirm_on_turn_start=is_camplus,
        )
        voice_activity = vad_factory() if vad_factory else None
        preroll: deque[torch.Tensor] = deque(maxlen=2)
        voiced_chunks: list[torch.Tensor] = []
        voiced_total = 0
        silent_samples = 0
        stt_state: Any = None
        last_text = ""
        last_decision = SpeakerDecision("Speaker 1", True, True, 1.0)
        turn_has_decision = False
        pool = ThreadPoolExecutor(max_workers=2)
        loop = asyncio.get_running_loop()

        def _rolling_speaker_window() -> torch.Tensor:
            return torch.cat(voiced_chunks, dim=0)[-win_spk_samples:]

        def _active_speaker_label() -> str:
            if turn_has_decision or tracker.num_speakers > 0:
                return last_decision.speaker_id
            return "Speaker …"

        def _with_viz(payload: dict[str, Any], viz: dict[str, list[float]] | None) -> dict[str, Any]:
            if viz is not None:
                payload["viz"] = viz
            return payload

        async def _finish_turn(
            rms: float, snr_db: float, proc_ms: float, viz: dict[str, list[float]] | None = None
        ) -> None:
            nonlocal stt_state, last_text, last_decision, turn_has_decision
            nonlocal voiced_total, silent_samples
            final_text = _finish_stt_stream(active_stt, stt_state, last_text)
            short_floor = 4000 if tracker.num_speakers == 0 else min(min_spk_samples, int(SAMPLE_RATE * 1.28))
            if not turn_has_decision and voiced_total >= short_floor:
                emb = await loop.run_in_executor(pool, active_embedder, _rolling_speaker_window())
                last_decision = tracker.update(emb, is_turn_start=True)
                turn_has_decision = True
            await websocket.send_json(
                _with_viz(
                    {
                        "type": "final",
                        "speaker_id": _active_speaker_label(),
                        "is_same_speaker": last_decision.is_same_speaker,
                        "is_new_speaker": last_decision.is_new_speaker,
                        "similarity": last_decision.similarity,
                        "num_speakers": tracker.num_speakers,
                        "max_speakers": max_speakers,
                        "rms": round(rms, 4),
                        "snr_db": round(snr_db, 1),
                        "chunk_proc_ms": round(proc_ms, 1),
                        "text": final_text,
                    },
                    viz,
                )
            )
            voiced_chunks.clear()
            voiced_total = silent_samples = 0
            stt_state = None
            last_text = ""
            turn_has_decision = False

        try:
            while True:
                msg = await websocket.receive()
                if msg["type"] == "websocket.disconnect":
                    break

                if msg.get("text") is not None:
                    payload = json.loads(msg["text"])
                    if payload.get("action") == "reset":
                        if enhancer is not None:
                            enhancer.reset()
                        tracker.reset()
                        preroll.clear()
                        voice_activity = vad_factory() if vad_factory else None
                        voiced_chunks.clear()
                        voiced_total = silent_samples = 0
                        stt_state = None
                        last_text = ""
                        turn_has_decision = False
                        await websocket.send_json({"type": "reset", "status": "ok"})
                    elif payload.get("action") == "finish":
                        if voiced_total:
                            await _finish_turn(0.0, 0.0, 0.0)
                        await websocket.send_json({"type": "stopped"})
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

                # Stage 1: Stateful DSP pre-processing & spectral denoising
                if enhancer is not None:
                    den = enhancer.process_chunk(raw_wav, include_viz=True)
                    clean_wav, rms, snr_db, den_viz = (
                        den.clean_wav,
                        den.clean_rms,
                        den.est_snr_db,
                        den.viz,
                    )
                else:
                    clean_wav = raw_wav
                    rms = float(raw_wav.pow(2).mean().sqrt())
                    snr_db = 20.0
                    den_viz = None

                # Stage 2: Speech gating
                is_speech = (
                    voice_activity(clean_wav) if voice_activity is not None else rms >= vad_rms_threshold
                )

                if is_speech:
                    speech = torch.cat((*preroll, clean_wav)) if preroll else clean_wav
                    preroll.clear()
                    silent_samples = 0
                    voiced_chunks.append(clean_wav)
                    while (
                        len(voiced_chunks) > 1
                        and sum(c.numel() for c in voiced_chunks[1:]) >= win_spk_samples
                    ):
                        voiced_chunks.pop(0)
                    voiced_total += clean_wav.numel()

                    # Stage 3: Run Streaming STT and Per-Chunk Feature Speaker Detection in parallel
                    stt_fut = loop.run_in_executor(pool, active_stt.stream_step, speech, stt_state)
                    if voiced_total >= min_spk_samples:
                        spk_win = _rolling_speaker_window()
                        emb_fut = loop.run_in_executor(pool, active_embedder, spk_win)
                        (next_text, next_state), emb = await asyncio.gather(stt_fut, emb_fut)
                        prev_speaker = last_decision.speaker_id
                        was_decided = turn_has_decision
                        last_decision = tracker.update(emb, is_turn_start=(not was_decided))
                        turn_has_decision = True

                        # If speaker switched mid-turn without a pause, finalize previous speaker card
                        if was_decided and last_decision.speaker_id != prev_speaker:
                            proc_ms = (time.perf_counter() - t0) * 1000.0
                            await websocket.send_json(
                                _with_viz(
                                    {
                                        "type": "final",
                                        "speaker_id": prev_speaker,
                                        "is_same_speaker": True,
                                        "is_new_speaker": False,
                                        "similarity": last_decision.similarity,
                                        "num_speakers": tracker.num_speakers,
                                        "max_speakers": max_speakers,
                                        "rms": round(rms, 4),
                                        "snr_db": round(snr_db, 1),
                                        "chunk_proc_ms": round(proc_ms, 1),
                                        "text": _finish_stt_stream(active_stt, stt_state, last_text),
                                    },
                                    den_viz,
                                )
                            )
                            voiced_chunks = voiced_chunks[-4:]
                            voiced_total = sum(c.numel() for c in voiced_chunks)
                            next_text, next_state = await loop.run_in_executor(
                                pool, active_stt.stream_step, clean_wav, None
                            )
                    else:
                        next_text, next_state = await stt_fut

                    last_text, stt_state = next_text, next_state
                    proc_ms = (time.perf_counter() - t0) * 1000.0
                    await websocket.send_json(
                        _with_viz(
                            {
                                "type": "partial",
                                "speaker_id": _active_speaker_label(),
                                "is_same_speaker": last_decision.is_same_speaker,
                                "is_new_speaker": last_decision.is_new_speaker,
                                "similarity": last_decision.similarity,
                                "num_speakers": tracker.num_speakers,
                                "max_speakers": max_speakers,
                                "rms": round(rms, 4),
                                "snr_db": round(snr_db, 1),
                                "chunk_proc_ms": round(proc_ms, 1),
                                "text": last_text,
                            },
                            den_viz,
                        )
                    )
                else:
                    if voiced_total > 0:
                        last_text, stt_state = await loop.run_in_executor(
                            pool, active_stt.stream_step, clean_wav, stt_state
                        )
                        silent_samples += clean_wav.numel()
                        if silent_samples >= silence_end_samples:
                            proc_ms = (time.perf_counter() - t0) * 1000.0
                            await _finish_turn(rms, snr_db, proc_ms, den_viz)
                            continue
                    elif voice_activity is not None:
                        preroll.append(clean_wav)
                    await websocket.send_json(
                        _with_viz(
                            {
                                "type": "silence",
                                "rms": round(rms, 4),
                                "snr_db": round(snr_db, 1),
                                "num_speakers": tracker.num_speakers,
                                "max_speakers": max_speakers,
                            },
                            den_viz,
                        )
                    )
        except WebSocketDisconnect:
            return
        finally:
            pool.shutdown(wait=False)

    return Starlette(
        routes=[
            Route("/", index),
            Route("/health", health),
            WebSocketRoute("/ws/live", ws_live),
        ]
    )
