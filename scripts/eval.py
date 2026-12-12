"""Evaluate a FastConformerCTC checkpoint: WER/CER, CS-WER, noisy SNR, latency/RTF, speakers."""

import argparse
import json
from pathlib import Path

import torch

from persian_stt.arch import ARCH_REGISTRY
from persian_stt.data import format_bidi_rtl, iter_utterances
from persian_stt.evaluation import (
    add_gaussian_noise_snr,
    compute_code_switch_metrics,
    compute_wer_cer,
    evaluate_speaker_switch_accuracy,
    fleurs100_gate,
    measure_streaming_latency_and_rtf,
)
from persian_stt.hardware import detect_hardware
from persian_stt.models import FastConformerCTC
from persian_stt.speaker import MelStatsEmbedder
from persian_stt.tracker import RunRecord, sync_readme_table, upsert_run

ROOT = Path(__file__).resolve().parents[1]


def _decode_batch(model: FastConformerCTC, clips: list[torch.Tensor], device: str) -> list[str]:
    from persian_stt.models.rizeh_hybrid import RizehHybridFastConformer

    hyps: list[str] = []
    hybrid = isinstance(model, RizehHybridFastConformer)
    for wav in clips:
        w = wav.unsqueeze(0).to(device)
        length = torch.tensor([wav.numel()], device=device)
        if hybrid:
            hyps.append(model.decode_greedy(w, length, att_context_size=[70, 1])[0])
        else:
            hyps.append(model.decode_greedy(w, length, chunk_frames=model.stream_chunk_frames)[0])
    return hyps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--fa-limit", type=int, default=100)
    parser.add_argument("--cs-limit", type=int, default=100)
    parser.add_argument("--snr-db", type=float, default=10.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-json", default=str(ROOT / "results" / "eval_report.json"))
    parser.add_argument("--log-run-id", default=None, help="Upsert into experiments/runs.jsonl")
    parser.add_argument("--approach-anchor", default="v10-small")
    parser.add_argument("--status", default="evaluated")
    args = parser.parse_args()

    device = detect_hardware().device if args.device == "auto" else args.device
    model = FastConformerCTC.from_pretrained(args.checkpoint, device=device).eval()
    spec = model.spec

    fa = list(iter_utterances("fleurs_fa_ir", split="test", limit=args.fa_limit))
    cs = list(iter_utterances("perle_fa_en_cs", split="train", limit=args.cs_limit))
    fa_wavs = [x["wav_16k"] for x in fa]
    cs_wavs = [x["wav_16k"] for x in cs]
    fa_refs = [x["text"] for x in fa]
    cs_refs = [x["text"] for x in cs]

    fa_hyps = _decode_batch(model, fa_wavs, device)
    noisy_hyps = _decode_batch(
        model, [add_gaussian_noise_snr(w, args.snr_db, seed=i) for i, w in enumerate(fa_wavs)], device
    )
    cs_hyps = _decode_batch(model, cs_wavs, device)

    fa_scores = compute_wer_cer(fa_refs, fa_hyps)
    fleurs_gate = fleurs100_gate(fa_scores["wer_norm"], n=len(fa)) if args.fa_limit == 100 else None
    noisy_scores = compute_wer_cer(fa_refs, noisy_hyps)
    cs_scores = compute_code_switch_metrics(cs_refs, cs_hyps)
    latency = measure_streaming_latency_and_rtf(model, (fa_wavs or cs_wavs)[0])
    speaker_acc = evaluate_speaker_switch_accuracy(MelStatsEmbedder(), fa_wavs + cs_wavs)

    report = {
        "checkpoint": str(args.checkpoint),
        "arch_id": spec.arch_id,
        "params_m": spec.estimate_params_m(),
        "device": device,
        "n_fa": len(fa),
        "n_cs": len(cs),
        "fa_ir": fa_scores,
        "fleurs100_gate": fleurs_gate,
        f"fa_ir_snr_{args.snr_db:g}db": noisy_scores,
        "fa_en_code_switch": cs_scores,
        "latency": latency,
        "speaker_switch_acc": speaker_acc,
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"fa-IR   WER/CER (norm): {fa_scores['wer_norm']}% / {fa_scores['cer_norm']}%  (n={len(fa)})")
    if fleurs_gate is not None:
        print(
            f"FLEURS-100 gate: wer={fleurs_gate['wer_norm']}% limit<{fleurs_gate['wer_limit']}% "
            f"pass={fleurs_gate['pass']}"
        )
    print(f"fa-IR   WER (strict ZWNJ): {fa_scores['wer_strict_zwnj']}%")
    print(f"fa-IR @{args.snr_db:g}dB WER: {noisy_scores['wer_norm']}%")
    print(f"fa+en   CS-WER: {cs_scores['cs_wer']}% | EN-term recall: {cs_scores['en_term_recall']}%")
    print(
        f"Latency: {latency['chunk_latency_ms']} ms/chunk (p95 {latency['p95_chunk_latency_ms']}) "
        f"| RTF={latency['rtf']} | speaker same/diff acc={speaker_acc}%"
    )
    for label, refs, hyps in [("fa-IR", fa_refs, fa_hyps), ("fa+en", cs_refs, cs_hyps)]:
        if refs:
            print(f"[{label}] REF: {format_bidi_rtl(refs[0][:70])}")
            print(f"[{label}] HYP: {format_bidi_rtl(hyps[0][:70])}")
    print(f"Saved report to {out}")

    if args.log_run_id:
        record = RunRecord(
            run_id=args.log_run_id,
            arch_id=spec.arch_id,
            params_m=spec.estimate_params_m(),
            vocab=f"{spec.vocab_size} (fa+en)",
            approach_anchor=args.approach_anchor,
            wer_fa=f"{fa_scores['wer_norm']}%",
            cer_fa=f"{fa_scores['cer_norm']}%",
            cs_wer=f"{cs_scores['cs_wer']}%",
            latency_rtf=f"{latency['chunk_latency_ms']}ms / {latency['rtf']}",
            int8_mb=f"~{round(spec.estimate_params_m())} MB",
            status=args.status,
        )
        upsert_run(ROOT / "experiments" / "runs.jsonl", record)
        sync_readme_table(ROOT / "README.md", ROOT / "experiments" / "runs.jsonl")
        print(f"Logged run '{args.log_run_id}' to experiments/runs.jsonl and README.md")


if __name__ == "__main__":
    assert set(ARCH_REGISTRY)
    main()
