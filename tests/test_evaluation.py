"""Phase 4 tests: WER/CER normalization, code-switch recall, noise SNR, latency, run ledger."""

from pathlib import Path

import torch

from persian_stt.evaluation import (
    add_gaussian_noise_snr,
    compute_code_switch_metrics,
    compute_wer_cer,
    measure_streaming_latency_and_rtf,
)
from persian_stt.models import build_model
from persian_stt.tracker import RunRecord, load_runs, upsert_run


def test_wer_cer_zwnj_normalization_and_word_errors() -> None:
    scores = compute_wer_cer(["می‌روم خانه"], ["می روم خانه"])
    assert scores["wer_norm"] == 0.0
    assert scores["wer_strict_zwnj"] > 0.0

    one_of_four = compute_wer_cer(["این سند آماده است"], ["این سند آماده نیست"])
    assert one_of_four["wer_norm"] == 25.0


def test_code_switch_english_term_recall() -> None:
    scores = compute_code_switch_metrics(
        ["باید قبل از deadline این bug را فیکس کنیم"],
        ["باید قبل از deadline این باگ را فیکس کنیم"],
    )
    assert scores["en_term_recall"] == 50.0
    assert scores["cs_wer"] > 0.0


def test_gaussian_noise_hits_target_snr() -> None:
    t = torch.arange(16000, dtype=torch.float32) / 16000
    clean = 0.3 * torch.sin(2 * torch.pi * 220 * t)
    noisy = add_gaussian_noise_snr(clean, snr_db=10.0, seed=1)
    noise = noisy - clean
    snr = 10 * torch.log10(clean.pow(2).mean() / noise.pow(2).mean())
    assert abs(float(snr) - 10.0) < 0.25


def test_streaming_latency_and_run_ledger_roundtrip(tmp_path: Path) -> None:
    model = build_model("v1_fastconformer_ctc").eval()
    wav = torch.randn(16000) * 0.05
    stats = measure_streaming_latency_and_rtf(model, wav)
    assert stats["chunk_latency_ms"] > 0
    assert stats["rtf"] > 0

    ledger = tmp_path / "runs.jsonl"
    rec = RunRecord("r1", "v1_fastconformer_ctc", 20.0, "1024", "v10-small", "—", "—", "—", "—", "~20 MB", "planned")
    upsert_run(ledger, rec)
    upsert_run(ledger, RunRecord(**{**rec.__dict__, "wer_fa": "12.0%", "status": "evaluated"}))
    runs = load_runs(ledger)
    assert len(runs) == 1
    assert runs[0].wer_fa == "12.0%"
