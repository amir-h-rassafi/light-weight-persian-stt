"""Tests for OnlineSpeakerTracker and the real-time WebSocket mic prototype."""

import numpy as np
import torch
from starlette.testclient import TestClient

from persian_stt.speaker import OnlineSpeakerTracker
from persian_stt.web_app import create_app


def _tone_pcm16(freq_hz: float, duration_s: float = 0.16, sr: int = 16000) -> bytes:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / sr
    # Mix harmonic overtones so different fundamental pitches create distinct mel profiles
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


def test_tracker_rejects_unmatched_voices_when_all_slots_are_used():
    tracker = OnlineSpeakerTracker(max_speakers=3)
    first, second, third, unmatched = torch.eye(4)
    labels = [tracker.update(voice).speaker_id for voice in (first, second, third, unmatched, first)]
    assert labels == ["Speaker 1", "Speaker 2", "Speaker 3", "Speaker unknown", "Speaker 1"]


def test_web_app_health_and_websocket_speaker_turn_switch() -> None:
    app = create_app(speaker_threshold=0.80)
    client = TestClient(app)

    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"
    assert res.json()["sample_rate"] == 16000

    assert client.get("/").status_code == 200

    silence = np.zeros(2560, dtype=np.int16).tobytes()
    voice_a = _tone_pcm16(130.0)
    voice_b = _tone_pcm16(900.0)

    with client.websocket_connect("/ws/live") as ws:
        # Speaker 1 speaks for 0.8s (5 chunks) then pauses for 0.48s (3 silent chunks)
        events_a = []
        for _ in range(5):
            ws.send_bytes(voice_a)
            events_a.append(ws.receive_json())
        for _ in range(3):
            ws.send_bytes(silence)
            events_a.append(ws.receive_json())

        finals_a = [e for e in events_a if e["type"] == "final"]
        assert len(finals_a) == 1
        assert finals_a[0]["speaker_id"] == "Speaker 1"
        assert finals_a[0]["is_same_speaker"] is True

        # Speaker 2 (very different pitch/spectral profile) speaks for 0.8s
        events_b = []
        for _ in range(5):
            ws.send_bytes(voice_b)
            events_b.append(ws.receive_json())
        partials_b = [e for e in events_b if e["type"] == "partial"]
        assert partials_b[-1]["speaker_id"] == "Speaker 2"
        assert partials_b[-1]["is_same_speaker"] is False
        assert partials_b[-1]["is_new_speaker"] is True

        ws.send_json({"action": "reset"})
        assert ws.receive_json() == {"type": "reset", "status": "ok"}


def test_web_preserves_pause_and_flushes_before_stop():
    from persian_stt.web_app import DemoStubSTT

    class RecordingSTT(DemoStubSTT):
        def __init__(self):
            super().__init__()
            self.samples = 0
            self.flushed = False

        def stream_step(self, chunk_16k, state=None):
            self.samples += chunk_16k.numel()
            return 'partial', self.samples

        def finish_stream(self, state):
            self.flushed = True
            return 'tail included', state

    model = RecordingSTT()
    with TestClient(create_app(stt_model=model)).websocket_connect('/ws/live') as ws:
        ws.send_bytes(_tone_pcm16(130))
        assert ws.receive_json()['type'] == 'partial'
        ws.send_bytes(np.zeros(2560, dtype=np.int16).tobytes())
        assert ws.receive_json()['type'] == 'silence'
        ws.send_json({'action': 'finish'})
        assert ws.receive_json()['text'] == 'tail included'
        assert ws.receive_json() == {'type': 'stopped'}
    assert model.samples == 5120
    assert model.flushed


def test_speech_gate_skips_background_keeps_onset_and_embeds_voiced_audio():
    from persian_stt.web_app import DemoStubSTT

    frames = iter([False, False, False, True, True, True, True])
    windows = []

    def embedder(wav):
        windows.append(wav)
        return torch.ones(4)

    app = create_app(stt_model=DemoStubSTT(), embedder=embedder,
                     vad_factory=lambda: lambda _: next(frames))
    background = _tone_pcm16(220)
    speech = _tone_pcm16(130)
    with TestClient(app).websocket_connect('/ws/live') as ws:
        for _ in range(3):
            ws.send_bytes(background)
            assert ws.receive_json()['type'] == 'silence'
        for _ in range(4):
            ws.send_bytes(speech)
            event = ws.receive_json()
        assert event['speaker_id'] == 'Speaker 1'
        assert '1.0s' in event['text']
    expected = torch.from_numpy(np.frombuffer(speech * 4, dtype=np.int16).astype(np.float32)) / 32768
    torch.testing.assert_close(windows[0], expected)
