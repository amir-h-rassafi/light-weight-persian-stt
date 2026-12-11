"""Real-time Starlette WebSocket microphone prototype with online speaker tracking."""

import json
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from persian_stt.arch import ARCH_REGISTRY, BaseSTT
from persian_stt.speaker import (
    MelStatsEmbedder,
    OnlineSpeakerTracker,
    SpeakerDecision,
    SpeakerEmbedder,
)

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
SAMPLE_RATE = 16000
CHUNK_MS = 160
MIN_SPEAKER_SAMPLES = int(SAMPLE_RATE * 0.64)  # 0.64s voiced audio before first embedding
SILENCE_CHUNKS_TO_FINAL = 3


class LiveSTT(Protocol):
    def stream_step(self, chunk_16k: torch.Tensor, state: Any = None) -> tuple[str, Any]: ...

    def finish_stream(self, state: Any) -> tuple[str, Any]: ...


class DemoStubSTT(BaseSTT):
    """Placeholder BaseSTT used until Phase 3 FastConformer-CTC weights are trained."""

    spec = ARCH_REGISTRY["v1_fastconformer_ctc"]

    def compute_loss(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        raise NotImplementedError("Training loss is implemented in Phase 3.")

    def decode_greedy(self, wav_16k: torch.Tensor, lengths: torch.Tensor) -> list[str]:
        return [
            f"[listening {length.item() / SAMPLE_RATE:.1f}s — awaiting Phase 3 fa-IR+en weights]"
            for length in lengths
        ]

    def stream_step(
        self, chunk_16k: torch.Tensor, state: Any | None = None
    ) -> tuple[str, Any]:
        total_samples = int(state or 0) + int(chunk_16k.numel())
        sec = total_samples / SAMPLE_RATE
        return f"[prototype mic active {sec:.1f}s — awaiting Phase 3 fa-IR+en weights]", total_samples


def create_app(
    stt_model: LiveSTT | None = None,
    embedder: SpeakerEmbedder | None = None,
    speaker_threshold: float = 0.72,
    vad_rms_threshold: float = 0.012,
    max_speakers: int = 3,
    vad_factory: Callable[[], Callable[[torch.Tensor], bool]] | None = None,
) -> Starlette:
    """Create the real-time WebSocket STT + speaker-tracking Starlette application."""
    active_stt: LiveSTT = stt_model if stt_model is not None else DemoStubSTT()
    active_embedder: SpeakerEmbedder = embedder if embedder is not None else MelStatsEmbedder()
    model_loaded = stt_model is not None

    async def index(_: Any) -> HTMLResponse:
        return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))

    async def health(_: Any) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "sample_rate": SAMPLE_RATE,
                "chunk_ms": CHUNK_MS,
                "model_loaded": model_loaded,
                "speech_filter": vad_factory is not None,
                "speaker_threshold": speaker_threshold,
            }
        )

    async def ws_live(websocket: WebSocket) -> None:
        await websocket.accept()
        tracker = OnlineSpeakerTracker(threshold=speaker_threshold, max_speakers=max_speakers)
        voice_activity = vad_factory() if vad_factory else None
        preroll: deque[torch.Tensor] = deque(maxlen=2)
        voiced_chunks: list[torch.Tensor] = []
        voiced_total = 0
        silent_chunks = 0
        stt_state: Any = None
        last_text = ""
        last_decision = SpeakerDecision(
            speaker_id="Speaker 1",
            is_same_speaker=True,
            is_new_speaker=True,
            similarity=1.0,
        )
        turn_has_decision = False

        def _update_speaker() -> SpeakerDecision:
            window = torch.cat(voiced_chunks, dim=0)[-SAMPLE_RATE * 2 :]
            emb = active_embedder(window)
            return tracker.update(emb)

        async def _finish_turn(rms: float) -> None:
            nonlocal stt_state, last_text, last_decision, turn_has_decision
            nonlocal voiced_total, silent_chunks
            if stt_state is not None:
                last_text, stt_state = active_stt.finish_stream(stt_state)
            if not turn_has_decision and voiced_total >= 4000:
                last_decision = _update_speaker()
                turn_has_decision = True
            await websocket.send_json({
                "type": "final", "speaker_id": last_decision.speaker_id if turn_has_decision else "Speaker …",
                "is_same_speaker": last_decision.is_same_speaker,
                "is_new_speaker": last_decision.is_new_speaker,
                "similarity": last_decision.similarity, "rms": round(rms, 4), "text": last_text,
            })
            voiced_chunks.clear()
            voiced_total = silent_chunks = 0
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
                        tracker.reset()
                        preroll.clear()
                        voice_activity = vad_factory() if vad_factory else None
                        voiced_chunks.clear()
                        voiced_total = silent_chunks = 0
                        stt_state = None
                        last_text = ""
                        turn_has_decision = False
                        await websocket.send_json({"type": "reset", "status": "ok"})
                    elif payload.get("action") == "finish":
                        if voiced_total:
                            await _finish_turn(0.0)
                        await websocket.send_json({"type": "stopped"})
                    continue

                raw = msg.get("bytes")
                if not raw:
                    continue

                if len(raw) % 2 or len(raw) > SAMPLE_RATE * 2:
                    await websocket.close(code=1003, reason="Expected at most 1 s of mono PCM16")
                    return
                pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                wav = torch.from_numpy(pcm)
                if wav.numel() == 0:
                    continue

                rms = float(wav.pow(2).mean().sqrt())
                is_speech = voice_activity(wav) if voice_activity is not None else rms >= vad_rms_threshold
                if is_speech:
                    speech = torch.cat((*preroll, wav)) if preroll else wav
                    preroll.clear()
                    silent_chunks = 0
                    voiced_chunks.append(wav)
                    while len(voiced_chunks) > 1 and sum(c.numel() for c in voiced_chunks[1:]) >= SAMPLE_RATE * 2:
                        voiced_chunks.pop(0)
                    voiced_total += wav.numel()

                    if voiced_total >= MIN_SPEAKER_SAMPLES and not turn_has_decision:
                        last_decision = _update_speaker()
                        turn_has_decision = True

                    last_text, stt_state = active_stt.stream_step(speech, stt_state)
                    await websocket.send_json(
                        {
                            "type": "partial",
                            "speaker_id": last_decision.speaker_id if turn_has_decision else "Speaker …",
                            "is_same_speaker": last_decision.is_same_speaker,
                            "is_new_speaker": last_decision.is_new_speaker,
                            "similarity": last_decision.similarity,
                            "rms": round(rms, 4),
                            "text": last_text,
                        }
                    )
                else:
                    if voiced_total > 0:
                        # Preserve pauses so chunk timing and lookahead remain continuous.
                        last_text, stt_state = active_stt.stream_step(wav, stt_state)
                        silent_chunks += 1
                        if silent_chunks >= SILENCE_CHUNKS_TO_FINAL:
                            await _finish_turn(rms)
                            continue
                    elif voice_activity is not None:
                        preroll.append(wav)
                    await websocket.send_json({"type": "silence", "rms": round(rms, 4)})
        except WebSocketDisconnect:
            return

    return Starlette(
        routes=[
            Route("/", index),
            Route("/health", health),
            WebSocketRoute("/ws/live", ws_live),
        ]
    )
