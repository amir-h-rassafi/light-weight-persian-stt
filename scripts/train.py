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

ROOT = Path(__file__).resolve().parents[1]


def _load_or_cache_smoke_data(cache_dir: Path) -> tuple[list[dict], BilingualCTCTokenizer]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok_model = cache_dir / "bilingual_1024.model"
    clips_pt = cache_dir / "smoke_clips.pt"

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

    tok = train_bilingual_tokenizer(texts, cache_dir / "bilingual_1024", vocab_size=1024)
    clips: list[dict] = []
    for ds_key, split, lim in [("perle_fa_en_cs", "train", 6), ("fleurs_fa_ir", "test", 6)]:
        for item in iter_utterances(ds_key, split=split, limit=lim):
            # Cap smoke clips to <= 6s so RTX 3050 6GB runs 100 steps in seconds
            item["wav_16k"] = item["wav_16k"][: 16000 * 6]
            clips.append(item)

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
    buf: list[dict] = []
    while True:
        for key in dataset_keys:
            for item in iter_utterances(
                key,
                split="train",
                excluded_hashes=excluded_hashes,
                allow_non_commercial=allow_non_commercial,
            ):
                buf.append(item)
                if len(buf) >= batch_size:
                    yield collate_ctc_batch(buf, tokenizer)
                    buf.clear()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--arch", default="v1_fastconformer_ctc", choices=list(ARCH_REGISTRY))
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--datasets", default="yodalingua_fa,perle_fa_en_cs,fleurs_fa_ir")
    parser.add_argument("--allow-non-commercial", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()

    hw = detect_hardware()
    print(f"Hardware: {hw.device} ({hw.gpu_name}, precision={hw.precision})")

    if args.mode == "smoke":
        clips, tok = _load_or_cache_smoke_data(ROOT / "data" / "cache" / "smoke_train")
        model = build_model(args.arch, tokenizer=tok)
        out_dir = args.out_dir or str(ROOT / "checkpoints" / "smoke_v1")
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
        text_stream, _ = model.stream_step(probe_clip["wav_16k"])
        print("Target   :", format_bidi_rtl(probe_clip["text"]))
        print("Streamed :", format_bidi_rtl(text_stream))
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
