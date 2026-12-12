"""A/B evaluation of DSP frontends (raw, hpf, full Wiener) on Persian speech benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from persian_stt.dsp import StreamingSpeechEnhancer
from persian_stt.evaluation.metrics import compute_wer_cer
from persian_stt.models.zipformer import ZipformerStream

ROOT = Path(__file__).resolve().parents[1]
FLEURS_PT = ROOT / "checkpoints" / "public-benchmark" / "fleurs_test_100.pt"
CV_PT = ROOT / "checkpoints" / "public-benchmark" / "cv_fa_test.pt"
ZIP_DIR = ROOT / "checkpoints" / "rizeh-v1.6"
OUT_JSON = ROOT / "experiments" / "frontend_ab.json"


def apply_frontend(wav_16k: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "raw":
        return wav_16k.float()
    enh = StreamingSpeechEnhancer(sample_rate=16000, mode=mode)
    out = [enh.process_chunk(ch, include_viz=False).clean_wav for ch in wav_16k.float().split(2560)]
    return torch.cat(out, dim=0)


def add_white_noise_snr(wav: torch.Tensor, snr_db: float, seed: int = 42) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    rms = float(wav.pow(2).mean().sqrt())
    if rms <= 1e-6:
        return wav
    noise_rms = rms * (10.0 ** (-snr_db / 20.0))
    noise = torch.randn(wav.shape, generator=g, dtype=wav.dtype)
    return (wav + noise * noise_rms).clamp(-1.0, 1.0)


def eval_zipformer(clips: list[dict[str, Any]], mode: str, *, snr_db: float | None = None) -> dict[str, Any]:
    zipf = ZipformerStream(ZIP_DIR)
    refs, hyps = [], []
    for idx, c in enumerate(clips):
        w = c["wav_16k"].float()
        if snr_db is not None:
            w = add_white_noise_snr(w, snr_db, seed=100 + idx)
        proc = apply_frontend(w, mode)
        st = None
        for ch in proc.split(5120):
            _, st = zipf.stream_step(ch, st)
        txt, _ = zipf.finish_stream(st)
        refs.append(c["text"])
        hyps.append(txt)
    res = compute_wer_cer(refs, hyps)
    res["n"] = len(clips)
    return res


def main() -> None:
    torch.set_num_threads(4)
    fleurs = torch.load(FLEURS_PT, weights_only=True)[:50]
    cv_fa = torch.load(CV_PT, weights_only=True)[:50]

    results: dict[str, Any] = {"model": "rizeh_v1_6_zipformer", "fleurs_50_clean": {}, "fleurs_50_10db": {}, "cv_fa_50_clean": {}}
    for mode in ("raw", "hpf", "full"):
        results["fleurs_50_clean"][mode] = eval_zipformer(fleurs, mode)
        results["fleurs_50_10db"][mode] = eval_zipformer(fleurs, mode, snr_db=10.0)
        results["cv_fa_50_clean"][mode] = eval_zipformer(cv_fa, mode)
        print(f"Frontend={mode}:", {k: results[k][mode] for k in ("fleurs_50_clean", "fleurs_50_10db", "cv_fa_50_clean")}, flush=True)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved frontend A/B report -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
