"""WER/CER, Persian-English code-switching, noise robustness, streaming latency, speakers."""

import re
import time

import jiwer
import torch

from persian_stt.arch import BaseSTT
from persian_stt.data.normalizer import normalize_fa_en, normalize_for_wer
from persian_stt.speaker import OnlineSpeakerTracker, SpeakerEmbedder

_EN_TERM_RE = re.compile(r"[a-z]{2,}")


def _paired_non_empty(
    references: list[str], hypotheses: list[str], normalizer
) -> tuple[list[str], list[str]]:
    refs, hyps = [], []
    for ref, hyp in zip(references, hypotheses, strict=True):
        r = normalizer(ref)
        if r:
            refs.append(r)
            hyps.append(normalizer(hyp) or "")
    return refs, hyps


# Pass line for amir_hybrid. Same 100-clip FLEURS fa-IR test watch as the 7.36% reference.
FLEURS100_WER_LIMIT = 7.0


def fleurs100_gate(wer_norm: float, *, n: int = 100) -> dict[str, float | int | bool | str]:
    """Pass only when normalized WER on the locked 100-clip FLEURS test is under 7%.

    The clip list is ``iter_utterances('fleurs_fa_ir', split='test', limit=100)``
    and the text is ``normalize_for_wer``. A score on any other set is not this gate.
    """
    wer = round(float(wer_norm), 2)
    locked = int(n) == 100
    return {
        "split": "fleurs_fa_ir test",
        "n": int(n),
        "normalizer": "normalize_for_wer",
        "wer_limit": FLEURS100_WER_LIMIT,
        "wer_norm": wer,
        "pass": locked and wer < FLEURS100_WER_LIMIT,
    }


def compute_wer_cer(references: list[str], hypotheses: list[str]) -> dict[str, float]:
    """Return normalized (ZWNJ-agnostic) and strict (ZWNJ-aware) WER/CER in percent."""
    refs_n, hyps_n = _paired_non_empty(references, hypotheses, normalize_for_wer)
    refs_s, hyps_s = _paired_non_empty(references, hypotheses, normalize_fa_en)
    if not refs_n:
        return {"wer_norm": 0.0, "cer_norm": 0.0, "wer_strict_zwnj": 0.0, "cer_strict_zwnj": 0.0}
    return {
        "wer_norm": round(100.0 * jiwer.wer(refs_n, hyps_n), 2),
        "cer_norm": round(100.0 * jiwer.cer(refs_n, hyps_n), 2),
        "wer_strict_zwnj": round(100.0 * jiwer.wer(refs_s, hyps_s), 2),
        "cer_strict_zwnj": round(100.0 * jiwer.cer(refs_s, hyps_s), 2),
    }


def compute_code_switch_metrics(references: list[str], hypotheses: list[str]) -> dict[str, float]:
    """Return fa+en CS-WER and micro-averaged English technical-term recall in percent."""
    cs_wer = compute_wer_cer(references, hypotheses)["wer_norm"]
    total_terms, hit_terms = 0, 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        hyp_tokens = set(normalize_for_wer(hyp).split())
        for term in _EN_TERM_RE.findall(normalize_for_wer(ref)):
            total_terms += 1
            hit_terms += int(term in hyp_tokens)
    recall = 100.0 * hit_terms / total_terms if total_terms else 0.0
    return {"cs_wer": cs_wer, "en_term_recall": round(recall, 2)}


def add_gaussian_noise_snr(wav_16k: torch.Tensor, snr_db: float = 10.0, seed: int = 0) -> torch.Tensor:
    """Add deterministic Gaussian noise to reach the requested signal-to-noise ratio."""
    wav = wav_16k.detach().float().flatten()
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(wav.shape, generator=gen)
    sig_power = wav.pow(2).mean().clamp_min(1e-10)
    noise_power = noise.pow(2).mean().clamp_min(1e-10)
    scale = torch.sqrt(sig_power / (noise_power * (10.0 ** (snr_db / 10.0))))
    return wav + scale * noise


def measure_streaming_latency_and_rtf(
    model: BaseSTT,
    wav_16k: torch.Tensor,
    sample_rate: int = 16000,
    chunk_ms: int = 160,
) -> dict[str, float]:
    """Time per-chunk stream_step compute and overall real-time factor."""
    chunk_samples = int(sample_rate * chunk_ms / 1000)
    wav = wav_16k.detach().float().flatten()
    chunks = [wav[i : i + chunk_samples] for i in range(0, wav.numel(), chunk_samples)]
    chunks = [c for c in chunks if c.numel() > 0]
    if not chunks:
        raise ValueError("Latency measurement needs nonempty audio")
    on_cuda = next(model.parameters()).device.type == "cuda"

    def _sync() -> None:
        if on_cuda:
            torch.cuda.synchronize()

    state = None
    for warm in chunks[:2]:
        _, state = model.stream_step(warm, state)
    _sync()

    state = None
    per_chunk_ms: list[float] = []
    for chunk in chunks:
        _sync()
        start = time.perf_counter()
        _, state = model.stream_step(chunk, state)
        _sync()
        per_chunk_ms.append(1000.0 * (time.perf_counter() - start))

    _sync()
    start = time.perf_counter()
    model.finish_stream(state)
    _sync()
    flush_ms = 1000.0 * (time.perf_counter() - start)
    total_s = (sum(per_chunk_ms) + flush_ms) / 1000.0
    audio_s = wav.numel() / sample_rate
    ordered = sorted(per_chunk_ms)
    p95_idx = min(len(ordered) - 1, int(0.95 * len(ordered)))
    return {
        "chunk_latency_ms": round(sum(per_chunk_ms) / len(per_chunk_ms), 2),
        "p95_chunk_latency_ms": round(ordered[p95_idx], 2),
        "rtf": round(total_s / max(audio_s, 1e-6), 4),
        "flush_compute_ms": round(flush_ms, 2),
        "buffering_ms": model.spec.streaming_chunk_ms + model.spec.right_context_ms,
        "buffering_plus_p95_compute_ms": round(
            model.spec.streaming_chunk_ms + model.spec.right_context_ms + ordered[p95_idx], 2
        ),
    }


def evaluate_speaker_switch_accuracy(
    embedder: SpeakerEmbedder, clips: list[torch.Tensor], threshold: float = 0.72
) -> float:
    """Percent of correct same/different speaker decisions on halves vs. different clips."""
    usable = [c for c in clips if c.numel() >= int(1.3 * 16000)]
    correct, total = 0, 0
    for i, clip in enumerate(usable):
        half = clip.numel() // 2
        tracker = OnlineSpeakerTracker(threshold=threshold)
        tracker.update(embedder(clip[:half]))
        same = tracker.update(embedder(clip[half:]))
        correct += int(same.is_same_speaker)
        total += 1
        if len(usable) > 1:
            other = usable[(i + 1) % len(usable)]
            diff = tracker.update(embedder(other))
            correct += int(not diff.is_same_speaker)
            total += 1
    return round(100.0 * correct / total, 2) if total else 0.0
