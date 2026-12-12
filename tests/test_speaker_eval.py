"""Unit tests for speaker diarization evaluation helpers and metric computations."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("eval_speaker", ROOT / "scripts" / "eval_speaker.py")
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MOD
_SPEC.loader.exec_module(_MOD)

TurnSegment = _MOD.TurnSegment
compute_conversation_metrics = _MOD.compute_conversation_metrics
greedy_max_overlap_mapping = _MOD.greedy_max_overlap_mapping


def test_greedy_max_overlap_mapping_1_to_1() -> None:
    counts = {
        ("spkA", "Speaker 2"): 40000,
        ("spkA", "Speaker 1"): 2000,
        ("spkB", "Speaker 1"): 35000,
        ("spkB", "Speaker 2"): 1000,
    }
    p2t, t2p = greedy_max_overlap_mapping(counts)
    assert p2t == {"Speaker 2": "spkA", "Speaker 1": "spkB"}
    assert t2p == {"spkA": "Speaker 2", "spkB": "Speaker 1"}


def test_metrics_single_speaker_no_false_splits() -> None:
    turns = [
        TurnSegment("A", 0, 16000),
        TurnSegment("A", 24000, 40000),
    ]
    preds = [
        (0, 8000, "Speaker 1"),
        (8000, 16000, "Speaker 1"),
        (24000, 32000, "Speaker 1"),
        (32000, 40000, "Speaker 1"),
    ]
    m = compute_conversation_metrics(turns, preds, num_pred_speakers=1)
    assert m["speaker_accuracy"] == 1.0
    assert m["false_new_speakers"] == 0.0
    assert m["missed_speakers"] == 0.0
    assert m["turn_accuracy"] == 1.0
    assert m["return_recall"] == 1.0


def test_metrics_detects_false_new_missed_return_and_switch_latency() -> None:
    turns = [
        TurnSegment("A", 0, 16000),
        TurnSegment("B", 16000, 32000),
        TurnSegment("A", 40000, 56000),
        TurnSegment("C", 56000, 72000),  # Speaker C falsely split into Speaker 4 or missed
    ]
    preds = [
        (0, 16000, "Speaker 1"),
        # 320 ms lag before switching to Speaker 2
        (16000, 21120, "Speaker 1"),
        (21120, 32000, "Speaker 2"),
        # Return of A misclassified as brand-new Speaker 3 instead of Speaker 1
        (40000, 56000, "Speaker 3"),
        # C misclassified as Speaker 2
        (56000, 72000, "Speaker 2"),
    ]
    m = compute_conversation_metrics(turns, preds, num_pred_speakers=3)
    assert m["missed_speakers"] == 1.0
    assert m["return_recall"] == 0.0
    # Wait: Speaker 2 started at chunk end 24000? No chunk (21120..32000) -> 1000 ms latency
    assert abs(m["switch_latency_ms"] - 1000.0) < 1e-3
    assert m["false_new_speakers"] == 0.0  # 3 predicted vs 3 true speakers

    # Extra spurious 4th speaker increments false_new_speakers
    m2 = compute_conversation_metrics(turns, preds, num_pred_speakers=4)
    assert m2["false_new_speakers"] == 1.0
