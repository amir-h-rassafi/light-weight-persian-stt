"""Two-stage BF16 hybrid RNN-T + CTC trainer for Rizeh 0.9 bilingual adaptation."""

import json
import math
import random
import time
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from persian_stt.data.rizeh_tokenizer import RizehBilingualTokenizer
from persian_stt.evaluation.metrics import compute_code_switch_metrics, compute_wer_cer
from persian_stt.models.rizeh_hybrid import RizehHybridFastConformer

LATENCY_CHOICES: tuple[list[int], ...] = ([70, 0], [70, 1], [70, 6], [70, 13])


@dataclass
class RizehTrainConfig:
    steps: int = 400
    batch_size: int = 8
    grad_accum_steps: int = 2
    encoder_lr: float = 0.0
    head_lr: float = 3e-4
    warmup_steps: int = 40
    weight_decay: float = 1e-3
    freeze_encoder: bool = True
    anchor_weight: float = 5.0
    ctc_weight: float = 0.3
    augment: bool = True
    noise_prob: float = 0.2
    log_every: int = 25
    eval_every: int = 200
    out_dir: str = "checkpoints/v3_rizeh_hybrid_fa_en"
    seed: int = 42
    max_seconds: float | None = None
    clip_grad_norm: float = 1.0


def collate_rizeh_batch(
    samples: list[dict[str, Any]],
    tokenizer: RizehBilingualTokenizer,
) -> dict[str, torch.Tensor]:
    """Pad 16 kHz audio and encode normalized text into Rizeh non-blank IDs (< blank_id)."""
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    max_wav = max(int(s["wav_16k"].numel()) for s in samples)
    wav_batch = torch.zeros(len(samples), max_wav, dtype=torch.float32)
    wav_lengths = torch.zeros(len(samples), dtype=torch.long)

    encoded: list[list[int]] = []
    for i, s in enumerate(samples):
        w = s["wav_16k"].detach().float().flatten()
        if w.numel() == 0 or not torch.isfinite(w).all():
            raise ValueError("Audio must be nonempty and finite")
        wav_batch[i, : w.numel()] = w
        wav_lengths[i] = w.numel()
        encoded.append(tokenizer.encode(s["text"]))

    max_tgt = max(1, max(len(ids) for ids in encoded))
    targets = torch.full((len(samples), max_tgt), tokenizer.blank_id, dtype=torch.long)
    target_lengths = torch.zeros(len(samples), dtype=torch.long)
    for i, ids in enumerate(encoded):
        if ids:
            targets[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            target_lengths[i] = len(ids)

    return {
        "wav_16k": wav_batch,
        "wav_lengths": wav_lengths,
        "targets": targets,
        "target_lengths": target_lengths,
    }


@torch.inference_mode()
def evaluate_rizeh_split(
    model: RizehHybridFastConformer,
    clips: list[dict[str, Any]],
    *,
    att_context_size: list[int] | None = None,
    code_switch: bool = False,
) -> dict[str, Any]:
    """Evaluate greedy RNN-T decoding on labeled clips under the requested chunk context."""
    dev = next(model.parameters()).device
    refs, preds = [], []
    for c in clips:
        w = c["wav_16k"].unsqueeze(0).to(dev)
        wl = torch.tensor([c["wav_16k"].numel()], device=dev, dtype=torch.long)
        preds.append(model.decode_greedy(w, wl, att_context_size=att_context_size or [70, 1])[0])
        refs.append(c["text"])
    res = compute_wer_cer(refs, preds)
    res["empty"] = sum(1 for p in preds if not p.strip())
    res["n"] = len(clips)
    if code_switch:
        res.update(compute_code_switch_metrics(refs, preds))
    return res


def _lr_scale(step: int, total_steps: int, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))


def train_rizeh_stage(
    model: RizehHybridFastConformer,
    batch_iter: Iterator[dict[str, torch.Tensor]],
    cfg: RizehTrainConfig,
    *,
    dev_fa: list[dict[str, Any]] | None = None,
    dev_cs: list[dict[str, Any]] | None = None,
    device: str | torch.device = "cuda",
    precision: str = "bf16",
    stage_name: str = "stage",
) -> dict[str, Any]:
    """Run one Rizeh hybrid adaptation stage with encoder L2 anchoring and best dev tracking."""
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    dev = torch.device(device)
    model.to(dev)

    for p in model.encoder.parameters():
        p.requires_grad_(not cfg.freeze_encoder)
    for mod in (model.decoder, model.joint, model.ctc_decoder):
        for p in mod.parameters():
            p.requires_grad_(True)

    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = [
        p
        for mod in (model.decoder, model.joint, model.ctc_decoder)
        for p in mod.parameters()
        if p.requires_grad
    ]
    param_groups: list[dict[str, Any]] = []
    if enc_params and cfg.encoder_lr > 0.0:
        param_groups.append({"params": enc_params, "lr": cfg.encoder_lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": cfg.head_lr})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: _lr_scale(s, cfg.steps, cfg.warmup_steps)
    )

    anchor_ref: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
    anchor_denom = 1
    if not cfg.freeze_encoder and cfg.anchor_weight > 0.0:
        anchor_ref = [(p, p.detach().clone()) for p in enc_params]
        anchor_denom = max(1, sum(p.numel() for p, _ in anchor_ref))

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = (out_dir / f"metrics_{stage_name}.jsonl").open("a", encoding="utf-8")

    def _autocast():
        if dev.type == "cuda" and precision in ("bf16", "fp16"):
            dtype = torch.bfloat16 if precision == "bf16" else torch.float16
            return torch.amp.autocast("cuda", dtype=dtype)
        return nullcontext()

    best_score = float("inf")
    best_eval: dict[str, Any] = {}
    losses: list[float] = []
    started = time.monotonic()

    model.train()
    for step in range(1, cfg.steps + 1):
        if cfg.max_seconds is not None and time.monotonic() - started >= cfg.max_seconds:
            break
        optimizer.zero_grad(set_to_none=True)
        step_rnnt = 0.0
        step_ctc = 0.0
        for _ in range(cfg.grad_accum_steps):
            raw = next(batch_iter)
            batch = {k: v.to(dev, non_blocking=True) for k, v in raw.items()}
            if cfg.augment and rng.random() < cfg.noise_prob:
                wav = batch["wav_16k"]
                valid = torch.arange(wav.shape[1], device=dev)[None] < batch["wav_lengths"][:, None]
                rms = ((wav.square() * valid).sum(1) / batch["wav_lengths"].clamp_min(1)).sqrt()
                scale = rms * (10.0 ** (-rng.uniform(10.0, 22.0) / 20.0))
                batch["wav_16k"] = wav + torch.randn_like(wav) * scale[:, None] * valid

            ctx = rng.choice(LATENCY_CHOICES)
            with _autocast():
                out = model.compute_loss(
                    batch,
                    augment=cfg.augment,
                    att_context_size=ctx,
                    ctc_weight=cfg.ctc_weight,
                )
                loss = out["loss"]
                if anchor_ref:
                    l2_sum = sum((p - p0).float().pow(2).sum() for p, p0 in anchor_ref)
                    loss = loss + cfg.anchor_weight * (l2_sum / float(anchor_denom))
                scaled_loss = loss / float(cfg.grad_accum_steps)
            if not torch.isfinite(scaled_loss):
                raise FloatingPointError(f"Nonfinite hybrid loss at step {step}")
            scaled_loss.backward()
            step_rnnt += float(out["rnnt_loss"].item()) / cfg.grad_accum_steps
            step_ctc += float(out["ctc_loss"].item()) / cfg.grad_accum_steps

        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_norm=cfg.clip_grad_norm
        )
        optimizer.step()
        scheduler.step()
        losses.append(step_rnnt + cfg.ctc_weight * step_ctc)

        if step % cfg.log_every == 0 or step == 1 or step == cfg.steps:
            rec: dict[str, Any] = {
                "stage": stage_name,
                "step": step,
                "rnnt_loss": round(step_rnnt, 4),
                "ctc_loss": round(step_ctc, 4),
                "grad_norm": round(float(grad_norm), 3),
                "lr_head": float(optimizer.param_groups[-1]["lr"]),
            }
            metrics_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
            metrics_file.flush()
            print(
                f"[{stage_name}] step {step:4d}/{cfg.steps} | rnnt={step_rnnt:.3f} "
                f"| ctc={step_ctc:.3f} | grad={float(grad_norm):.2f}",
                flush=True,
            )

        if (dev_fa or dev_cs) and (step % cfg.eval_every == 0 or step == cfg.steps):
            model.eval()
            ev_record: dict[str, Any] = {"stage": stage_name, "step": step}
            fa_wer = 0.0
            cs_wer = 0.0
            if dev_fa:
                fa_m = evaluate_rizeh_split(model, dev_fa, att_context_size=[70, 1])
                fa_wer = float(fa_m["wer_norm"])
                ev_record["fa_dev"] = fa_m
            if dev_cs:
                cs_m = evaluate_rizeh_split(
                    model, dev_cs, att_context_size=[70, 1], code_switch=True
                )
                cs_wer = float(cs_m["cs_wer"])
                ev_record["cs_dev"] = cs_m
            combined = fa_wer + 0.30 * cs_wer
            ev_record["combined_score"] = round(combined, 3)
            metrics_file.write(json.dumps(ev_record, ensure_ascii=False) + "\n")
            metrics_file.flush()
            print(f"[{stage_name} eval @ {step}] {json.dumps(ev_record, ensure_ascii=False)}", flush=True)
            if combined < best_score:
                best_score = combined
                best_eval = ev_record
                model.save_pretrained(out_dir / "best")
            model.train()

    model.save_pretrained(out_dir / "latest")
    if not (out_dir / "best" / "model.safetensors").exists():
        model.save_pretrained(out_dir / "best")
    metrics_file.close()
    return {
        "stage": stage_name,
        "steps": len(losses),
        "initial_loss": round(losses[0], 4) if losses else 0.0,
        "final_loss": round(sum(losses[-min(10, len(losses)) :]) / max(1, min(10, len(losses))), 4),
        "best_eval": best_eval,
    }
