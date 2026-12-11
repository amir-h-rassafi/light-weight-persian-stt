"""Reproducible pure-PyTorch FastConformer-CTC training loop with BF16, TB/W&B, and resume."""

import json
import math
import random
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.tensorboard import SummaryWriter

from persian_stt.data.tokenizer import BilingualCTCTokenizer
from persian_stt.models.fastconformer import FastConformerCTC


@dataclass
class TrainConfig:
    steps: int = 100
    batch_size: int = 4
    grad_accum_steps: int = 1
    lr: float = 1e-3
    warmup_steps: int = 10
    weight_decay: float = 1e-3
    augment: bool = True
    dynamic_chunk_prob: float = 0.5
    log_every: int = 10
    save_every: int = 50
    out_dir: str = "checkpoints/run"
    resume_dir: str | None = None
    use_wandb: bool = False
    seed: int = 42


def collate_ctc_batch(
    samples: list[dict[str, Any]],
    tokenizer: BilingualCTCTokenizer,
) -> dict[str, torch.Tensor]:
    """Pad variable-length 16 kHz waveforms and encode normalized text into CTC targets."""
    max_wav = max(int(s["wav_16k"].numel()) for s in samples)
    wav_batch = torch.zeros(len(samples), max_wav, dtype=torch.float32)
    wav_lengths = torch.zeros(len(samples), dtype=torch.long)

    encoded: list[list[int]] = []
    for i, s in enumerate(samples):
        w = s["wav_16k"].detach().float().flatten()
        wav_batch[i, : w.numel()] = w
        wav_lengths[i] = w.numel()
        ids = tokenizer.encode(s["text"])
        encoded.append(ids if ids else [tokenizer.unk_id])

    max_tgt = max(len(ids) for ids in encoded)
    targets = torch.zeros(len(samples), max_tgt, dtype=torch.long)
    target_lengths = torch.zeros(len(samples), dtype=torch.long)
    for i, ids in enumerate(encoded):
        targets[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        target_lengths[i] = len(ids)

    return {
        "wav_16k": wav_batch,
        "wav_lengths": wav_lengths,
        "targets": targets,
        "target_lengths": target_lengths,
    }


def _lr_lambda(step: int, total_steps: int, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
    return 0.05 + 0.95 * cosine


def _save_checkpoint(
    model: FastConformerCTC,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    step: int,
    out_dir: Path,
    tag: str,
) -> Path:
    ckpt_dir = out_dir / tag
    model.save_pretrained(ckpt_dir)
    torch.save(
        {"step": step, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()},
        ckpt_dir / "trainer_state.pt",
    )
    return ckpt_dir


def train_loop(
    model: FastConformerCTC,
    batch_iter: Iterator[dict[str, torch.Tensor]],
    cfg: TrainConfig,
    device: str | torch.device,
    precision: str = "bf16",
    eval_sample: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Run reproducible PyTorch CTC training with dynamic chunk masks and resume support."""
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    dev = torch.device(device)
    model.to(dev)
    model.train()

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(out_dir / "tb"))
    metrics_file = (out_dir / "metrics.jsonl").open("a", encoding="utf-8")

    wandb_run = None
    if cfg.use_wandb:
        import wandb

        wandb_run = wandb.init(project="light-weight-persian-stt", config=cfg.__dict__)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: _lr_lambda(s, cfg.steps, cfg.warmup_steps)
    )
    use_fp16 = dev.type == "cuda" and precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    start_step = 0
    if cfg.resume_dir:
        resume_path = Path(cfg.resume_dir)
        state_path = resume_path / "trainer_state.pt"
        if state_path.exists():
            from safetensors.torch import load_file

            model.load_state_dict(load_file(resume_path / "model.safetensors", device=str(dev)))
            state = torch.load(state_path, map_location=dev, weights_only=True)
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            start_step = int(state["step"])

    def _autocast_ctx() -> Any:
        if dev.type == "cuda" and precision in ("bf16", "fp16"):
            dtype = torch.bfloat16 if precision == "bf16" else torch.float16
            return torch.amp.autocast("cuda", dtype=dtype)
        return nullcontext()

    losses: list[float] = []
    for step in range(start_step + 1, cfg.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(cfg.grad_accum_steps):
            raw_batch = next(batch_iter)
            batch = {k: v.to(dev, non_blocking=True) for k, v in raw_batch.items()}
            # None: attention sees the whole clip. Otherwise 160 ms or 320 ms chunks.
            chunk_frames = (
                rng.choice([model.stream_chunk_frames, model.stream_chunk_frames * 2])
                if rng.random() < cfg.dynamic_chunk_prob
                else None
            )
            with _autocast_ctx():
                loss_dict = model.compute_loss(
                    batch, augment=cfg.augment, chunk_frames=chunk_frames
                )
                loss = loss_dict["loss"] / cfg.grad_accum_steps
            scaler.scale(loss).backward()
            step_loss += float(loss_dict["ctc_loss"].item()) / cfg.grad_accum_steps

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        losses.append(step_loss)

        if step % cfg.log_every == 0 or step == start_step + 1 or step == cfg.steps:
            lr_now = float(scheduler.get_last_lr()[0])
            writer.add_scalar("train/loss", step_loss, step)
            writer.add_scalar("train/lr", lr_now, step)
            metrics_file.write(json.dumps({"step": step, "loss": step_loss, "lr": lr_now}) + "\n")
            metrics_file.flush()
            if wandb_run is not None:
                wandb_run.log({"train/loss": step_loss, "train/lr": lr_now}, step=step)
            msg = f"step {step:5d}/{cfg.steps} | loss={step_loss:.4f} | lr={lr_now:.2e}"
            if eval_sample is not None:
                w = eval_sample["wav_16k"].unsqueeze(0).to(dev)
                w_len = torch.tensor([eval_sample["wav_16k"].numel()], device=dev)
                pred = model.decode_greedy(w, w_len, chunk_frames=model.stream_chunk_frames)[0]
                msg += f" | sample='{pred[:48]}'"
            print(msg, flush=True)

        if cfg.save_every > 0 and (step % cfg.save_every == 0 or step == cfg.steps):
            _save_checkpoint(model, optimizer, scheduler, step, out_dir, "latest")
            if step == cfg.steps:
                _save_checkpoint(model, optimizer, scheduler, step, out_dir, f"step_{step:07d}")

    metrics_file.close()
    writer.close()
    if wandb_run is not None:
        wandb_run.finish()

    final_window = losses[-min(10, len(losses)) :] if losses else [0.0]
    return {
        "initial_loss": losses[0] if losses else 0.0,
        "final_loss": sum(final_window) / len(final_window),
        "steps": float(cfg.steps),
    }
