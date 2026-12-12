"""Tests for 20-speaker feature tracking, parallel DSP WebSocket pipeline, and DeepMine."""

import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from starlette.testclient import TestClient

from persian_stt.dsp import StreamingSpeechEnhancer
from persian_stt.speaker import (
    CamPlusOnnxEmbedder,
    OnlineSpeakerTracker,
    SileroVoiceActivity,
    extract_speaker_features,
)
from persian_stt.web_app import DemoStubSTT, create_app


def _tone_pcm16(freq_hz: float, duration_s: float = 0.16, sr: int = 16000) -> bytes:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / sr
    wav = 0.25 * np.sin(2 * np.pi * freq_hz * t) + 0.12 * np.sin(2 * np.pi * (2 * freq_hz) * t)
    return (np.clip(wav, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


def test_online_speaker_tracker_detects_same_switch_and_return() -> None:
    tracker = OnlineSpeakerTracker(threshold=0.72)
    spk1_a = torch.tensor([1.0, 0.0, 0.0, 0.0])
    spk1_b = torch.tensor([0.98, 0.1, 0.0, 0.0])
    spk2 = torch.tensor([0.0, 0.0, 1.0, 0.0])

    d1 = tracker.update(spk1_a)
    assert d1.speaker_id == "Speaker 1"
    assert d1.is_same_speaker is True
    assert d1.is_new_speaker is True

    d2 = tracker.update(spk1_b)
    assert d2.speaker_id == "Speaker 1"
    assert d2.is_same_speaker is True
    assert d2.is_new_speaker is False

    d3 = tracker.update(spk2)
    assert d3.speaker_id == "Speaker 2"
    assert d3.is_same_speaker is False
    assert d3.is_new_speaker is True

    d4 = tracker.update(spk1_a)
    assert d4.speaker_id == "Speaker 1"
    assert d4.is_same_speaker is False
    assert d4.is_new_speaker is False


def test_tracker_supports_20_speakers_and_reidentification() -> None:
    tracker = OnlineSpeakerTracker(threshold=0.65, max_speakers=20, confirm_chunks=1)
    basis = torch.eye(24)
    for idx in range(20):
        dec = tracker.update(basis[idx], is_turn_start=True)
        assert dec.speaker_id == f"Speaker {idx + 1}"
        assert dec.is_new_speaker is True
    assert tracker.num_speakers == 20

    # 21st distinct speaker is rejected as unknown while all 20 registered voices still match
    unk = tracker.update(basis[21], is_turn_start=True)
    assert unk.speaker_id == "Speaker unknown"

    torch.manual_seed(42)
    for idx in reversed(range(20)):
        noisy = basis[idx] + 0.06 * torch.randn(24)
        dec = tracker.update(noisy, is_turn_start=True)
        assert dec.speaker_id == f"Speaker {idx + 1}"


def test_tracker_2_chunk_confirmation_rejects_1_chunk_outlier() -> None:
    tracker = OnlineSpeakerTracker(threshold=0.65, max_speakers=20, confirm_chunks=2)
    spk1, spk2, outlier = torch.eye(4)[:3]

    assert tracker.update(spk1, is_turn_start=True).speaker_id == "Speaker 1"
    # Single noisy frame mid-turn must NOT immediately switch away from Speaker 1
    mid_outlier = tracker.update(outlier, is_turn_start=False)
    assert mid_outlier.speaker_id == "Speaker 1"
    assert mid_outlier.is_same_speaker is True
    assert tracker.num_speakers == 1

    # Two consistent chunks of Speaker 2 confirm new speaker registration
    assert tracker.update(spk2, is_turn_start=False).speaker_id == "Speaker 1"
    confirmed = tracker.update(spk2, is_turn_start=False)
    assert confirmed.speaker_id == "Speaker 2"
    assert confirmed.is_same_speaker is False
    assert confirmed.is_new_speaker is True


def test_extract_speaker_features_returns_cmn_fbank_and_pitch() -> None:
    sr = 16000
    t = torch.arange(sr, dtype=torch.float32) / sr
    wav = 0.2 * torch.sin(2.0 * torch.pi * 160.0 * t)
    feats = extract_speaker_features(wav, sample_rate=sr)
    assert feats.fbank_cmn.dim() == 2
    assert feats.fbank_cmn.shape[1] == 80
    assert abs(float(feats.fbank_cmn.mean(dim=0).abs().max())) < 1e-4
    assert 150.0 <= feats.pitch_hz <= 170.0


def test_web_app_health_and_websocket_speaker_turn_switch() -> None:
    app = create_app(speaker_threshold=0.80, max_speakers=20)
    client = TestClient(app)

    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["sample_rate"] == 16000
    assert body["dsp_enabled"] is True
    assert body["max_speakers"] == 20
    assert client.get("/").status_code == 200

    silence = np.zeros(2560, dtype=np.int16).tobytes()
    voice_a = _tone_pcm16(130.0)
    voice_b = _tone_pcm16(900.0)

    with client.websocket_connect("/ws/live") as ws:
        events_a = []
        for _ in range(5):
            ws.send_bytes(voice_a)
            events_a.append(ws.receive_json())
        # 4 silent chunks allow the 22 ms Wiener lookahead tail to settle + 3 silent VAD frames
        for _ in range(4):
            ws.send_bytes(silence)
            events_a.append(ws.receive_json())

        finals_a = [e for e in events_a if e["type"] == "final"]
        assert len(finals_a) == 1
        assert finals_a[0]["speaker_id"] == "Speaker 1"
        assert finals_a[0]["is_same_speaker"] is True
        assert finals_a[0]["num_speakers"] == 1
        assert "snr_db" in finals_a[0]
        assert finals_a[0]["chunk_proc_ms"] < 1000.0

        events_b = []
        for _ in range(5):
            ws.send_bytes(voice_b)
            events_b.append(ws.receive_json())
        partials_b = [e for e in events_b if e["type"] == "partial"]
        assert partials_b[-1]["speaker_id"] == "Speaker 2"
        assert any(not p["is_same_speaker"] and p["is_new_speaker"] for p in partials_b)
        assert partials_b[-1]["is_same_speaker"] is True
        assert partials_b[-1]["num_speakers"] == 2

        ws.send_json({"action": "reset"})
        assert ws.receive_json() == {"type": "reset", "status": "ok"}


def test_web_preserves_pause_and_flushes_before_stop() -> None:
    class RecordingSTT(DemoStubSTT):
        def __init__(self) -> None:
            super().__init__()
            self.samples = 0
            self.flushed = False

        def stream_step(self, chunk_16k: torch.Tensor, state=None):
            self.samples += chunk_16k.numel()
            return "partial", self.samples

        def finish_stream(self, state):
            self.flushed = True
            return "tail included", state

    model = RecordingSTT()
    with TestClient(create_app(stt_model=model, enable_dsp=False)).websocket_connect("/ws/live") as ws:
        ws.send_bytes(_tone_pcm16(130))
        assert ws.receive_json()["type"] == "partial"
        ws.send_bytes(np.zeros(2560, dtype=np.int16).tobytes())
        assert ws.receive_json()["type"] == "silence"
        ws.send_json({"action": "finish"})
        assert ws.receive_json()["text"] == "tail included"
        assert ws.receive_json() == {"type": "stopped"}
    assert model.samples == 5120
    assert model.flushed


def test_speech_gate_skips_background_keeps_onset_and_embeds_voiced_audio() -> None:
    frames = iter([False, False, False, True, True, True, True])
    windows = []

    def embedder(wav: torch.Tensor) -> torch.Tensor:
        windows.append(wav)
        return torch.ones(4)

    app = create_app(
        stt_model=DemoStubSTT(),
        embedder=embedder,
        enable_dsp=False,
        vad_factory=lambda: lambda _: next(frames),
    )
    background = _tone_pcm16(220)
    speech = _tone_pcm16(130)
    with TestClient(app).websocket_connect("/ws/live") as ws:
        for _ in range(3):
            ws.send_bytes(background)
            assert ws.receive_json()["type"] == "silence"
        for _ in range(4):
            ws.send_bytes(speech)
            event = ws.receive_json()
        assert event["speaker_id"] == "Speaker 1"
        assert "1.0s" in event["text"]
    expected = torch.from_numpy(np.frombuffer(speech * 4, dtype=np.int16).astype(np.float32)) / 32768
    torch.testing.assert_close(windows[0], expected)


@pytest.mark.skipif(
    not Path("checkpoints/speaker/campplus.onnx").exists()
    or not Path("/home/amir/Downloads/SampleDeepMine/wav").exists(),
    reason="Local CAM++ ONNX or SampleDeepMine audio not available",
)
def test_real_deepmine_8_speakers_denoised_reidentification() -> None:
    embedder = CamPlusOnnxEmbedder("checkpoints/speaker/campplus.onnx")
    spk_dirs = sorted(
        d for d in Path("/home/amir/Downloads/SampleDeepMine/wav").iterdir() if d.is_dir()
    )
    assert len(spk_dirs) == 8

    clips_by_spk: dict[str, list[torch.Tensor]] = {}
    for spk in spk_dirs:
        enh = StreamingSpeechEnhancer()
        selected: list[torch.Tensor] = []
        for wav_path in sorted(spk.glob("**/*.wav")):
            data, _ = sf.read(wav_path, dtype="float32")
            w = torch.from_numpy(data).float().flatten()
            # Simulate 50 Hz hum + background room noise, then extract clean voiced speech
            t = torch.arange(w.numel(), dtype=torch.float32) / 16000.0
            noisy = w + 0.05 * torch.sin(2.0 * torch.pi * 50.0 * t)
            enh.reset()
            voiced = [
                res.clean_wav
                for i in range(0, noisy.numel(), 2560)
                if (res := enh.process_chunk(noisy[i : i + 2560])).clean_rms >= 0.015
            ]
            if voiced:
                cat = torch.cat(voiced)
                if cat.numel() >= int(1.3 * 16000):
                    selected.append(cat[: 16000 * 2])
            if len(selected) == 2:
                break
        clips_by_spk[spk.name] = selected

    tracker = OnlineSpeakerTracker(threshold=0.46, new_speaker_margin=0.04, max_speakers=20, confirm_chunks=1)
    assigned_ids: dict[str, str] = {}
    t0 = time.perf_counter()

    # Pass 1: register all 8 distinct Iranian Persian speakers
    for spk_name, clips in clips_by_spk.items():
        dec = tracker.update(embedder(clips[0]), is_turn_start=True)
        assigned_ids[spk_name] = dec.speaker_id
        assert dec.is_new_speaker is True
    assert tracker.num_speakers == 8

    # Pass 2: re-identify all 8 speakers on completely separate recordings
    correct = 0
    for spk_name, clips in clips_by_spk.items():
        dec = tracker.update(embedder(clips[1]), is_turn_start=True)
        correct += int(dec.speaker_id == assigned_ids[spk_name])

    per_call_ms = 1000.0 * (time.perf_counter() - t0) / 16.0
    assert correct >= 7, f"Expected >= 7/8 re-identified speakers, got {correct}/8"
    assert per_call_ms < 100.0


@pytest.mark.skipif(
    not Path("checkpoints/speaker/campplus.onnx").exists()
    or not Path("checkpoints/speaker/silero_vad.onnx").exists()
    or not Path("/home/amir/Downloads/SampleDeepMine/wav").exists(),
    reason="Local ONNX models or SampleDeepMine audio not available",
)
def test_single_speaker_multi_pause_never_increments_speaker() -> None:
    embedder = CamPlusOnnxEmbedder("checkpoints/speaker/campplus.onnx")
    app = create_app(
        stt_model=DemoStubSTT(),
        embedder=embedder,
        speaker_threshold=0.44,
        max_speakers=20,
        enable_dsp=True,
        vad_factory=lambda: SileroVoiceActivity("checkpoints/speaker/silero_vad.onnx"),
    )

    spk_dir = Path("/home/amir/Downloads/SampleDeepMine/wav/R000237")
    wav_paths = [p for p in sorted(spk_dir.rglob("*.wav")) if sf.info(p).duration >= 3.0][:5]
    assert len(wav_paths) == 5

    chunk_samples = 5120  # 320 ms
    pause = np.zeros(chunk_samples * 5, dtype=np.int16).tobytes()

    with TestClient(app) as client, client.websocket_connect("/ws/live") as ws:
        finals = []
        for p in wav_paths:
            data, _ = sf.read(p, dtype="float32")
            pcm = (np.clip(data, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
            payload = pcm + pause
            for i in range(0, len(payload), chunk_samples * 2):
                chunk = payload[i : i + chunk_samples * 2]
                if len(chunk) < chunk_samples * 2:
                    chunk = chunk + b"\x00" * (chunk_samples * 2 - len(chunk))
                ws.send_bytes(chunk)
                ev = ws.receive_json()
                assert "viz" in ev
                if ev["type"] == "final":
                    finals.append(ev)

        assert len(finals) == 5
        assert all(f["speaker_id"] == "Speaker 1" for f in finals)
        assert finals[-1]["num_speakers"] == 1
