"""Train Streaming FastConformer-CTC locally (100-step smoke) or full multi-dataset runs."""

import argparse
import json
import random
from collections.abc import Iterator
from pathlib import Path

import torch
from huggingface_hub import HfFileSystem

from persian_stt.arch import ARCH_REGISTRY
from persian_stt.data import (
    BilingualCTCTokenizer,
    format_bidi_rtl,
    iter_utterances,
    train_bilingual_tokenizer,
    transcript_hash,
)
from persian_stt.hardware import detect_hardware
from persian_stt.models import build_model
from persian_stt.training import TrainConfig, collate_ctc_batch, train_loop
from persian_stt.training.trainer import shuffled_batches

ROOT = Path(__file__).resolve().parents[1]


def _load_or_cache_smoke_data(cache_dir: Path, vocab_size: int = 512) -> tuple[list[dict], BilingualCTCTokenizer]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok_model = cache_dir / f"bilingual_{vocab_size}.model"
    clips_pt = cache_dir / "intact_train_clips.pt"

    if tok_model.exists() and clips_pt.exists():
        tok = BilingualCTCTokenizer(tok_model)
        clips = torch.load(clips_pt, map_location="cpu", weights_only=False)
        return clips, tok

    fs = HfFileSystem()
    texts: list[str] = []
    with fs.open(
        "datasets/Perle-ai/ASR_Code_Switch/data/persian_english/metadata.jsonl",
        "r",
        encoding="utf-8",
    ) as f:
        for line in f:
            texts.append(json.loads(line)["transcript"])
    with fs.open("datasets/google/fleurs/data/fa_ir/train.tsv", "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= 600:
                break
            cols = line.rstrip("\n").split("\t")
            if len(cols) >= 3:
                texts.append(cols[2])

    tok = train_bilingual_tokenizer(texts, cache_dir / f"bilingual_{vocab_size}", vocab_size=vocab_size)
    clips: list[dict] = []
    for ds_key, split, lim in [("perle_fa_en_cs", "train", 6), ("fleurs_fa_ir", "train", 6)]:
        count = 0
        for item in iter_utterances(ds_key, split=split):
            # Keep whole clips: cropping audio without aligned text corrupts supervision.
            if item["wav_16k"].numel() > 16000 * 6:
                continue
            clips.append(item)
            count += 1
            if count == lim:
                break

    torch.save(clips, clips_pt)
    return clips, tok


def _cycle_batches(
    samples: list[dict], tokenizer: BilingualCTCTokenizer, batch_size: int, seed: int = 42
) -> Iterator[dict[str, torch.Tensor]]:
    rng = random.Random(seed)
    while True:
        batch_items = [rng.choice(samples) for _ in range(batch_size)]
        yield collate_ctc_batch(batch_items, tokenizer)


def _stream_full_batches(
    dataset_keys: list[str],
    tokenizer: BilingualCTCTokenizer,
    batch_size: int,
    excluded_hashes: set[str],
    allow_non_commercial: bool,
) -> Iterator[dict[str, torch.Tensor]]:
    if not dataset_keys:
        raise ValueError("Select at least one training dataset")
    def samples():
        rng = random.Random(42)
        streams = {}
        while True:
            # Equal probability per source; do not exhaust an entire corpus before switching.
            key = rng.choice(dataset_keys)
            if key not in streams:
                streams[key] = iter_utterances(
                    key, split="train", excluded_hashes=excluded_hashes,
                    allow_non_commercial=allow_non_commercial,
                )
            try:
                yield next(streams[key])
            except StopIteration:
                streams[key] = iter_utterances(
                    key, split="train", excluded_hashes=excluded_hashes,
                    allow_non_commercial=allow_non_commercial,
                )
                first = next(streams[key], None)
                if first is None:
                    raise ValueError(f"No usable training clips in {key}")
                yield first
    yield from shuffled_batches(samples(), tokenizer, batch_size)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--arch", default="v2_streaming_ctc", choices=list(ARCH_REGISTRY))
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--datasets", default="yodalingua_fa,perle_fa_en_cs,fleurs_fa_ir")
    parser.add_argument("--allow-non-commercial", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(42)
    hw = detect_hardware()
    print(f"Hardware: {hw.device} ({hw.gpu_name}, precision={hw.precision})")

    if args.mode == "smoke":
        clips, tok = _load_or_cache_smoke_data(ROOT / "data" / "cache" / "smoke_v2", ARCH_REGISTRY[args.arch].vocab_size)
        model = build_model(args.arch, tokenizer=tok)
        out_dir = args.out_dir or str(ROOT / "checkpoints" / f"smoke_{args.arch}")
        cfg = TrainConfig(
            steps=args.steps,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum,
            lr=args.lr,
            warmup_steps=max(5, args.steps // 10),
            augment=False,
            dynamic_chunk_prob=0.5,
            log_every=max(1, args.steps // 10),
            save_every=args.steps,
            out_dir=out_dir,
            resume_dir=args.resume,
            use_wandb=args.wandb,
        )
        probe_clip = clips[0]
        summary = train_loop(
            model,
            _cycle_batches(clips, tok, cfg.batch_size),
            cfg,
            device=hw.device,
            precision=hw.precision,
            eval_sample=probe_clip,
        )
        print(
            f"Smoke summary: initial_loss={summary['initial_loss']:.4f} -> "
            f"final_loss={summary['final_loss']:.4f}"
        )
        assert summary["final_loss"] < summary["initial_loss"] * 0.5, (
            f"Smoke CTC loss did not drop enough: {summary}"
        )
        # Verify streaming chunk_step inference matches saved checkpoint
        _, stream_state = model.stream_step(probe_clip["wav_16k"])
        text_stream, _ = model.finish_stream(stream_state)
        print("Target   :", format_bidi_rtl(probe_clip["text"]))
        print("Streamed :", format_bidi_rtl(text_stream))
        from persian_stt.evaluation import compute_wer_cer

        predictions = []
        for clip in clips:
            _, state = model.stream_step(clip["wav_16k"])
            prediction, _ = model.finish_stream(state)
            predictions.append(prediction)
        wer = compute_wer_cer([c["text"] for c in clips], predictions)["wer_norm"]
        print(f"Training-set streaming WER: {wer:.2f}% (memorization check only)")
        assert wer < 5.0, "Overfit gate failed; do not launch a long training run"
        print(f"Saved clean HF-compatible checkpoint to {Path(out_dir) / 'latest'}")
        return

    if not args.tokenizer:
        raise ValueError("--tokenizer path is required for --mode full")
    tok = BilingualCTCTokenizer(args.tokenizer)
    model = build_model(args.arch, tokenizer=tok)
    out_dir = args.out_dir or str(ROOT / "checkpoints" / args.arch)
    ds_keys = [k.strip() for k in args.datasets.split(",") if k.strip()]
    excluded: set[str] = {
        transcript_hash(item["text"])
        for item in iter_utterances("fleurs_fa_ir", split="test", limit=500)
    }
    cfg = TrainConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        warmup_steps=min(5000, max(100, args.steps // 10)),
        augment=True,
        dynamic_chunk_prob=0.5,
        log_every=50,
        save_every=args.save_every,
        out_dir=out_dir,
        resume_dir=args.resume,
        use_wandb=args.wandb,
    )
    train_loop(
        model,
        _stream_full_batches(ds_keys, tok, cfg.batch_size, excluded, args.allow_non_commercial),
        cfg,
        device=hw.device,
        precision=hw.precision,
    )


if __name__ == "__main__":
    main()
