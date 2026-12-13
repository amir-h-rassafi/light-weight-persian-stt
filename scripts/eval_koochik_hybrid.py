"""Evaluate 114.7M Koochik Hybrid (Step 0 vs fine-tuned) vs Rizeh v1.6 Zipformer."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from persian_stt.evaluation.metrics import (
    add_gaussian_noise_snr,
    compute_code_switch_metrics,
    compute_wer_cer,
    measure_streaming_latency_and_rtf,
)
from persian_stt.models.rizeh_hybrid import RizehHybridFastConformer
from persian_stt.models.zipformer import ZipformerStream

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "checkpoints" / "public-benchmark"
KOOCHIK_NEMO = ROOT / "checkpoints" / "koochik-0.9-base" / "shenava-koochik-0.9.nemo"
KOOCHIK_FT = ROOT / "checkpoints" / "v4_koochik_hybrid_fa_en" / "latest"
ZIP_DIR = ROOT / "checkpoints" / "rizeh-v1.6"
OUT_JSON = ROOT / "experiments" / "v4_koochik_eval.json"


def _evaluate_split(
    clips: list[dict[str, Any]],
    decode: Callable[[torch.Tensor], str],
    *,
    code_switch: bool,
    snr_db: float | None,
) -> dict[str, Any]:
    refs, predictions = [], []
    started = time.perf_counter()
    for index, clip in enumerate(clips):
        waveform = clip["wav_16k"].float()
        if snr_db is not None:
            waveform = add_gaussian_noise_snr(waveform, snr_db=snr_db, seed=100 + index)
        predictions.append(decode(waveform))
        refs.append(clip["text"])

    results = compute_wer_cer(refs, predictions)
    results["n"] = len(clips)
    results["eval_seconds"] = round(time.perf_counter() - started, 2)
    if code_switch:
        results.update(compute_code_switch_metrics(refs, predictions))
    return results


@torch.inference_mode()
def eval_hybrid_split(
    model: RizehHybridFastConformer,
    clips: list[dict[str, Any]],
    *,
    att_context_size: list[int],
    beam_size: int = 1,
    code_switch: bool = False,
    snr_db: float | None = None,
) -> dict[str, Any]:
    device = next(model.parameters()).device

    def decode(waveform: torch.Tensor) -> str:
        lengths = torch.tensor([waveform.numel()], device=device, dtype=torch.long)
        batch = waveform.unsqueeze(0).to(device)
        if beam_size > 1:
            return model.decode_beam(
                batch, lengths, att_context_size=att_context_size, beam_size=beam_size
            )[0]
        return model.decode_greedy(batch, lengths, att_context_size=att_context_size)[0]

    return _evaluate_split(clips, decode, code_switch=code_switch, snr_db=snr_db)


def eval_zipformer_split(
    zipf: ZipformerStream,
    clips: list[dict[str, Any]],
    *,
    code_switch: bool = False,
    snr_db: float | None = None,
) -> dict[str, Any]:
    def decode(waveform: torch.Tensor) -> str:
        return zipf.transcribe(waveform, packet_samples=2560)

    return _evaluate_split(clips, decode, code_switch=code_switch, snr_db=snr_db)


def main() -> None:
    torch.set_num_threads(4)
    fleurs = torch.load(BENCH / "fleurs_test_100.pt", weights_only=True)
    cv_fa = torch.load(BENCH / "cv_fa_test.pt", weights_only=True)
    perle = torch.load(BENCH / "perle_100.pt", weights_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    results: dict[str, Any] = {"device": device}

    def evaluate_contexts(model: RizehHybridFastConformer, name: str) -> None:
        for right_context in (1, 6):
            context = [70, right_context]
            scores = {"fleurs_clean": eval_hybrid_split(model, fleurs, att_context_size=context)}
            if right_context == 1:
                scores["fleurs_10db"] = eval_hybrid_split(
                    model, fleurs, att_context_size=context, snr_db=10.0
                )
            scores["cv_fa_test"] = eval_hybrid_split(model, cv_fa, att_context_size=context)
            scores["perle_100"] = eval_hybrid_split(
                model, perle, att_context_size=context, code_switch=True
            )
            results[f"{name}_ctx_70_{right_context}"] = scores

    # 1. Step-0 Koochik 0.9
    if KOOCHIK_NEMO.exists():
        base = RizehHybridFastConformer.from_nemo(
            KOOCHIK_NEMO, extract_dir=KOOCHIK_NEMO.parent / "extracted", device=device
        )
        evaluate_contexts(base, "koochik_step0")
        del base
        if device == "cuda":
            torch.cuda.empty_cache()

    # 2. Fine-tuned Koochik v4
    if (KOOCHIK_FT / "model.safetensors").exists():
        ft = RizehHybridFastConformer.from_pretrained(KOOCHIK_FT, device=device)
        evaluate_contexts(ft, "koochik_v4")
        results["koochik_v4_beam4_ctx_70_6"] = {
            "fleurs_30_clean": eval_hybrid_split(
                ft, fleurs[:30], att_context_size=[70, 6], beam_size=4
            ),
            "perle_30": eval_hybrid_split(
                ft, perle[:30], att_context_size=[70, 6], beam_size=4, code_switch=True
            ),
        }
        sample_wav = fleurs[0]["wav_16k"]
        results["koochik_v4_latency_cuda"] = (
            measure_streaming_latency_and_rtf(ft, sample_wav, chunk_ms=160)
            if device == "cuda"
            else {}
        )
        ft_cpu = ft.to("cpu")
        results["koochik_v4_latency_cpu"] = measure_streaming_latency_and_rtf(
            ft_cpu, sample_wav, chunk_ms=160
        )
        del ft, ft_cpu
        if device == "cuda":
            torch.cuda.empty_cache()

    # 3. Rizeh v1.6 Zipformer baseline
    if ZIP_DIR.exists():
        zipf = ZipformerStream(ZIP_DIR)
        results["zipformer_v1_6"] = {
            "fleurs_clean": eval_zipformer_split(zipf, fleurs),
            "fleurs_10db": eval_zipformer_split(zipf, fleurs, snr_db=10.0),
            "cv_fa_test": eval_zipformer_split(zipf, cv_fa),
            "perle_100": eval_zipformer_split(zipf, perle, code_switch=True),
        }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Koochik evaluation -> {OUT_JSON}", flush=True)
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
