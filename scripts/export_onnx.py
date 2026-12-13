"""Export AmirHybrid / FastConformer-Hybrid to stateful ONNX + INT8 and benchmark FLEURS-100."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persian_stt.evaluation.metrics import compute_wer_cer
from persian_stt.models.fastconformer import FastConformerCTC
from persian_stt.models.onnx_streaming import (
    OnnxHybridStream,
    compute_log_mel_numpy,
    export_hybrid_to_onnx,
)


def _stream_eval_onnx(
    engine: OnnxHybridStream, clips: list[dict[str, Any]], *, chunk_samples: int = 2560
) -> dict[str, Any]:
    hyps: list[str] = []
    refs: list[str] = []
    chunk_ms: list[float] = []
    audio_s = 0.0
    compute_s = 0.0

    for item in clips:
        wav = item["wav_16k"].float().flatten().numpy()
        audio_s += float(wav.shape[0]) / 16000.0
        state = None
        for i in range(0, wav.shape[0], chunk_samples):
            t0 = time.perf_counter()
            _, state = engine.stream_step(wav[i : i + chunk_samples], state, chunk_frames=2)
            dt = time.perf_counter() - t0
            compute_s += dt
            if wav[i : i + chunk_samples].shape[0] == chunk_samples:
                chunk_ms.append(dt * 1000.0)
        t0 = time.perf_counter()
        text, _ = engine.finish_stream(state, chunk_frames=2)
        compute_s += time.perf_counter() - t0
        hyps.append(text)
        refs.append(item["text"])

    metrics = compute_wer_cer(refs, hyps)
    empty = sum(1 for h in hyps if not h.strip())
    return {
        **metrics,
        "empty": empty,
        "n": len(clips),
        "mean_chunk_ms": round(float(np.mean(chunk_ms)), 2) if chunk_ms else 0.0,
        "p95_chunk_ms": round(float(np.percentile(chunk_ms, 95)), 2) if chunk_ms else 0.0,
        "rtf": round(compute_s / max(1e-6, audio_s), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "amir_hybrid" / "best")
    parser.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "amir_hybrid_onnx")
    parser.add_argument("--no-int8", action="store_true", help="Skip dynamic INT8 quantization")
    parser.add_argument("--verify-fleurs", type=int, default=100, help="Number of FLEURS test clips to score (0 to skip)")
    parser.add_argument("--threads", type=int, default=4, help="ORT intra-op CPU threads")
    parser.add_argument("--report", type=Path, default=ROOT / "experiments" / "amir_hybrid_onnx_eval.json")
    args = parser.parse_args()

    model = FastConformerCTC.from_pretrained(args.checkpoint, device="cpu").eval()
    cfg = export_hybrid_to_onnx(model, args.out, quantize_int8=not args.no_int8)
    print(f"Exported ONNX bundle -> {args.out}")
    print(f"  Sizes (MB): FP32={cfg['fp32_bundle_mb']} MB | INT8={cfg['int8_bundle_mb']} MB")

    fleurs_path = ROOT / "checkpoints" / "public-benchmark" / "fleurs_test_100.pt"
    report: dict[str, Any] = {"checkpoint": str(args.checkpoint), "bundle": cfg}

    if args.verify_fleurs > 0 and fleurs_path.exists():
        clips = torch.load(fleurs_path, weights_only=True)[: args.verify_fleurs]
        fp32_eng = OnnxHybridStream(args.out, use_int8=False, threads=args.threads)

        # 1. Exact parity check vs PyTorch on first 3 clips
        max_mel_diff = 0.0
        exact_stream_matches = 0
        for item in clips[:3]:
            wav_t = item["wav_16k"].float().flatten()
            with torch.no_grad():
                pt_mel, _ = model.preprocessor.featurizer(
                    wav_t.unsqueeze(0), torch.tensor([wav_t.numel()]), augment=False
                )
            np_mel, _ = compute_log_mel_numpy(wav_t.numpy(), fp32_eng.mel_fb, fp32_eng.mel_window)
            diff = float(np.max(np.abs(pt_mel.numpy() - np_mel)))
            max_mel_diff = max(max_mel_diff, diff)

            pt_st = onx_st = None
            for i in range(0, wav_t.numel(), 2560):
                _, pt_st = model.stream_step(wav_t[i : i + 2560], pt_st, chunk_frames=2)
                _, onx_st = fp32_eng.stream_step(wav_t[i : i + 2560], onx_st, chunk_frames=2)
            pt_fin, pt_st = model.finish_stream(pt_st, chunk_frames=2)
            onx_fin, onx_st = fp32_eng.finish_stream(onx_st, chunk_frames=2)
            if pt_st["tokens"] == onx_st["tokens"] and pt_fin == onx_fin:
                exact_stream_matches += 1

        report["parity_3clips"] = {
            "max_log_mel_abs_diff": round(max_mel_diff, 7),
            "exact_token_matches": exact_stream_matches,
            "total": min(3, len(clips)),
        }
        print(f"  Parity (3 clips): mel_diff={max_mel_diff:.2e}, exact_token_match={exact_stream_matches}/3")

        fp32_sub = _stream_eval_onnx(fp32_eng, clips[:20])
        report["fleurs_20_fp32_onnx"] = fp32_sub
        print(f"  FP32 ONNX (20 clips): WER={fp32_sub['wer_norm']}% RTF={fp32_sub['rtf']}")

        if not args.no_int8:
            int8_eng = OnnxHybridStream(args.out, use_int8=True, threads=args.threads)
            int8_sub20 = _stream_eval_onnx(int8_eng, clips[:20])
            report["fleurs_20_int8_onnx"] = int8_sub20
            int8_full = _stream_eval_onnx(int8_eng, clips)
            report[f"fleurs_{len(clips)}_int8_onnx"] = int8_full
            print(
                f"  INT8 ONNX ({len(clips)} clips): WER={int8_full['wer_norm']}% "
                f"CER={int8_full['cer_norm']}% mean={int8_full['mean_chunk_ms']}ms "
                f"p95={int8_full['p95_chunk_ms']}ms RTF={int8_full['rtf']}"
            )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved report -> {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
