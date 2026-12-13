"""Rescore saved v2 on the locked FLEURS-100 watch. No training and no weight writes.

Greedy is the 12.50% decode. Beam 4 is acoustic only. Beam 4 plus a token
trigram uses FLEURS fa-IR train text with every FLEURS test sentence removed.
The language-model weight is not tuned on a held-out set: each weight is reported.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
APP_NAME = "persian-stt-amir-rescore"
VOL_NAME = "persian-stt-rizeh-v3"
VOL_MOUNT = "/vol"
CKPT = "checkpoints/amir_hybrid/best"

GPU_USD_PER_S = 0.000553 + 8 * 0.0000131 + 32 * 0.00000222
GPU_TIMEOUT_S = 7200

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libsndfile1")
    .pip_install(
        "torch>=2.4.0",
        "torchaudio>=2.4.0",
        "safetensors>=0.4.0",
        "huggingface-hub>=0.25.0",
        "datasets>=3.0.0",
        "pyyaml>=6.0",
        "numpy>=1.26.0,<2.3.0",
        "soundfile>=0.12.0",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "jiwer>=3.0.0",
    )
    .env({"PYTHONPATH": "/app/src", "HF_XET_HIGH_PERFORMANCE": "1", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ROOT / "src", remote_path="/app/src")
    .add_local_dir(ROOT / "configs", remote_path="/app/configs")
)

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=False)
hf_secret = modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])


def _fleurs_text(split: str) -> list[str]:
    from datasets import Audio, load_dataset

    from persian_stt.data.normalizer import normalize_fa_en

    url = f"hf://datasets/google/fleurs/parquet-data/fa_ir/{split}-00000-of-00001.parquet"
    ds = load_dataset("parquet", data_files={split: url}, split=split, streaming=True)
    # Text only. Decoding the audio column pulls in torchcodec, which this image does not have.
    ds = ds.cast_column("audio", Audio(decode=False))
    texts: list[str] = []
    for row in ds:
        text = normalize_fa_en(str(row.get("transcription") or ""))
        if text:
            texts.append(text)
    return texts


def _score(model, clips: list[dict], tag: str, decode) -> dict:
    import torch

    from persian_stt.evaluation.metrics import compute_wer_cer

    dev = next(model.parameters()).device
    refs: list[str] = []
    preds: list[str] = []
    samples: list[dict[str, str]] = []
    for i, clip in enumerate(clips, start=1):
        wav = clip["wav_16k"]
        hyp = decode(
            wav.unsqueeze(0).to(dev),
            torch.tensor([wav.numel()], device=dev, dtype=torch.long),
        )[0]
        refs.append(clip["text"])
        preds.append(hyp)
        if len(samples) < 4:
            samples.append({"ref": clip["text"][:180], "hyp": hyp[:180]})
        if i == 1 or i % 25 == 0 or i == len(clips):
            print(f"{tag} decoded {i}/{len(clips)}", flush=True)
    metrics = compute_wer_cer(refs, preds)
    metrics["n"] = len(clips)
    metrics["empty"] = sum(1 for pred in preds if not pred.strip())
    metrics["samples"] = samples
    print(
        f"{tag} wer={metrics['wer_norm']:.2f} cer={metrics['cer_norm']:.2f} "
        f"n={metrics['n']} empty={metrics['empty']}",
        flush=True,
    )
    return {
        "wer_norm": metrics["wer_norm"],
        "cer_norm": metrics["cer_norm"],
        "n": metrics["n"],
        "empty": metrics["empty"],
        "samples": samples,
    }


@app.function(
    gpu="L40S",
    cpu=8,
    memory=32768,
    timeout=GPU_TIMEOUT_S,
    retries=0,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def rescore() -> dict:
    """Score greedy, acoustic beam, and beam plus a train-only token trigram."""
    from persian_stt.data.sources import iter_utterances, transcript_hash
    from persian_stt.evaluation.metrics import fleurs100_gate
    from persian_stt.evaluation.ngram import TokenNgram
    from persian_stt.models.rizeh_hybrid import AmirHybrid

    t0 = time.monotonic()
    vol.reload()
    ckpt = Path(VOL_MOUNT) / CKPT
    if not (ckpt / "model.safetensors").exists():
        raise FileNotFoundError(f"Missing v2 weights at {ckpt}")
    model = AmirHybrid.from_pretrained(ckpt, device="cuda").eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    if not 60.0 <= n_params <= 64.0:
        raise RuntimeError(f"Checkpoint size {n_params:.2f}M is not v2")
    print(f"loaded {n_params:.2f}M from {CKPT}", flush=True)

    print("fetch fleurs test text", flush=True)
    banned = {transcript_hash(text) for text in _fleurs_text("test")}
    print(f"banned_test_sentences={len(banned)}", flush=True)
    print("fetch fleurs train text", flush=True)
    sequences: list[list[int]] = []
    dropped = 0
    tok = model.tokenizer
    if tok is None:
        raise RuntimeError("v2 checkpoint has no tokenizer")
    for text in _fleurs_text("train"):
        if transcript_hash(text) in banned:
            dropped += 1
            continue
        ids = tok.encode(text, normalize=False)
        if ids:
            sequences.append(ids)
    lm = TokenNgram(sequences, order=3)
    print(
        f"lm_sentences={len(sequences)} dropped_test_overlap={dropped} "
        f"lm_tokens={sum(len(seq) for seq in sequences)}",
        flush=True,
    )
    if len(sequences) < 500:
        raise RuntimeError(f"Language-model text is only {len(sequences)} sentences")

    print("fetch fleurs-100 audio", flush=True)
    watch = list(iter_utterances("fleurs_fa_ir", split="test", limit=100))
    if len(watch) != 100:
        raise RuntimeError(f"Watch is {len(watch)} clips, expected 100")

    ctx = [70, 1]

    def greedy(wav, length):
        return model.decode_greedy(wav, length, att_context_size=ctx)

    def beam(wav, length):
        return model.decode_beam(wav, length, att_context_size=ctx, beam_size=4)

    def beam_lm(weight: float):
        def decode(wav, length):
            return model.decode_beam(
                wav,
                length,
                att_context_size=ctx,
                beam_size=4,
                lm_weight=weight,
                lm_logprob=lm.logprob,
                token_candidates=16,
            )

        return decode

    runs = {
        "greedy": _score(model, watch, "greedy", greedy),
        "beam4": _score(model, watch, "beam4", beam),
        "beam4_lm0.2": _score(model, watch, "beam4_lm0.2", beam_lm(0.2)),
        "beam4_lm0.4": _score(model, watch, "beam4_lm0.4", beam_lm(0.4)),
    }
    gate = fleurs100_gate(runs["greedy"]["wer_norm"], n=runs["greedy"]["n"])
    gpu_seconds = round(time.monotonic() - t0, 1)
    report = {
        "checkpoint": CKPT,
        "product": "v2",
        "arch_id": "amir_hybrid",
        "params_m": round(n_params, 2),
        "att_context_size": ctx,
        "split": "fleurs_fa_ir test",
        "limit": 100,
        "normalizer": "normalize_for_wer",
        "lm": {
            "order": 3,
            "source": "fleurs_fa_ir train text",
            "held_out": "every fleurs fa_ir test sentence",
            "sentences": len(sequences),
            "dropped_test_overlap": dropped,
            "note": "Weights 0.2 and 0.4 were fixed in advance. They were not tuned on this watch.",
        },
        "fleurs100_gate_on_greedy": gate,
        "runs": runs,
        "gpu_seconds": gpu_seconds,
        "estimated_cost_usd": round(gpu_seconds * GPU_USD_PER_S, 2),
        "weights_written": False,
    }
    print("RESCORE " + json.dumps(report, ensure_ascii=False), flush=True)
    return report


@app.local_entrypoint()
def main() -> None:
    report = rescore.remote()
    path = ROOT / "experiments" / "v2_rescore_fleurs100.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, row in report["runs"].items():
        print(
            f"{name} wer={row['wer_norm']} cer={row['cer_norm']} n={row['n']} empty={row['empty']}",
            flush=True,
        )
    print(f"cost=${report['estimated_cost_usd']} gpu_s={report['gpu_seconds']}", flush=True)
    print(f"wrote {path}", flush=True)
