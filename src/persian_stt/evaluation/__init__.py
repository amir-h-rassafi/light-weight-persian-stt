"""Phase 4: Automated evaluation metrics (WER/CER, code-switching, noise, latency, speakers)."""

from persian_stt.evaluation.metrics import (
    FLEURS100_WER_LIMIT,
    add_gaussian_noise_snr,
    compute_code_switch_metrics,
    compute_wer_cer,
    evaluate_speaker_switch_accuracy,
    fleurs100_gate,
    measure_streaming_latency_and_rtf,
)

__all__ = [
    "FLEURS100_WER_LIMIT",
    "add_gaussian_noise_snr",
    "compute_code_switch_metrics",
    "compute_wer_cer",
    "evaluate_speaker_switch_accuracy",
    "fleurs100_gate",
    "measure_streaming_latency_and_rtf",
]
