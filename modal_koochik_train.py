"""Modal L40S multi-dataset fine-tuning for 114.7M Apache-2.0 Shenava-Koochik-0.9 (fa-IR + en)."""

import json
import tarfile
from pathlib import Path

import modal
import torch

ROOT = Path(__file__).resolve().parent
APP_NAME = "persian-stt-koochik-v4"
VOL_NAME = "persian-stt-rizeh-v3"
VOL_MOUNT = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libsndfile1")
    .pip_install(
        "torch>=2.4.0",
        "torchaudio>=2.4.0",
        "safetensors>=0.4.0",
        "huggingface-hub>=0.25.0",
        "hf_transfer>=0.1.8",
        "PyYAML>=6.0",
        "numpy>=1.26.0,<2.3.0",
        "soundfile>=0.12.0",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "jiwer>=3.0.0",
    )
    .env({"PYTHONPATH": "/app/src", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ROOT / "src", remote_path="/app/src")
    .add_local_dir(ROOT / "configs", remote_path="/app/configs")
)

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])


def _extract_nemo_tokenizer(nemo_path: Path, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(nemo_path, "r:*") as tf:
        for m in tf.getmembers():
            name = Path(m.name).name
            if m.isfile() and (name.endswith("_tokenizer.model") or name == "tokenizer.model"):
                with tf.extractfile(m) as src, dest.open("wb") as dst:
                    dst.write(src.read())
                return dest
    raise FileNotFoundError(f"Tokenizer model not found inside {nemo_path}")


@app.function(
    cpu=4,
    memory=16384,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
    timeout=1200,
    retries=0,
    max_containers=1,
)
def prepare_koochik_extras() -> dict[str, int]:
    """Reuse cached Persian shards and prepare 114M Koochik 1,280 bilingual tokenizer + splice."""
    import random

    from persian_stt.data import (
        expand_rizeh_tokenizer_with_english,
        splice_code_switch,
    )

    vol.reload()
    vroot = Path(VOL_MOUNT)
    out_dir = vroot / "prepared_v4_koochik"
    if (out_dir / "manifest.json").exists() and (vroot / "tokenizer_koochik_1280.model").exists():
        summary = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        print("Reusing cached Koochik extras:", summary, flush=True)
        return summary

    out_dir.mkdir(parents=True, exist_ok=True)
    nemo_path = vroot / "shenava-koochik-0.9.nemo"
    if not nemo_path.exists():
        from huggingface_hub import hf_hub_download

        dl = hf_hub_download("Reza2kn/Shenava-Koochik-0.9", "shenava-koochik-0.9.nemo")
        nemo_path.write_bytes(Path(dl).read_bytes())

    cached = torch.load(vroot / "prepared_v3" / "dataset_v3.pt", weights_only=True)
    fa_rows = cached["fa_train"]
    perle_rows = [r for r in cached["cs_train"] if r.get("source") == "perle_fa_en_cs"]
    en_rows = list(cached.get("en_train", []))

    def _to_int16(wav: torch.Tensor) -> torch.Tensor:
        return torch.clamp(wav.detach().float() * 32767.0, -32768.0, 32767.0).to(torch.int16)

    # Build up to 900 intra-sentence code-switch clips pairing clean Persian + English audio
    rng = random.Random(42)
    fa_short = [r for r in fa_rows if r["wav_i16"].numel() <= 7 * 16000]
    rng.shuffle(fa_short)
    splice_rows: list[dict] = []
    if en_rows and fa_short:
        n_splice = min(900, len(fa_short))
        for i in range(n_splice):
            fa_r = fa_short[i]
            en_r = en_rows[i % len(en_rows)]
            fa_w = fa_r["wav_i16"].float() / 32767.0
            en_w = en_r["wav_i16"].float() / 32767.0
            if i % 3 == 0:
                wav, txt = splice_code_switch(en_w, en_r["text"], fa_w, fa_r["text"])
            else:
                wav, txt = splice_code_switch(fa_w, fa_r["text"], en_w, en_r["text"])
            if wav.numel() <= 14 * 16000:
                splice_rows.append(
                    {"id": f"ksplice_{i}", "wav_i16": _to_int16(wav), "text": txt, "source": "splice_fa_en"}
                )

    base_tok = _extract_nemo_tokenizer(nemo_path, out_dir / "base_1024.model")
    en_texts = [r["text"] for r in perle_rows] + [r["text"] for r in en_rows]
    expand_rizeh_tokenizer_with_english(
        base_tok,
        vroot / "tokenizer_koochik_1280.model",
        english_texts=en_texts,
        num_new_tokens=256,
    )

    torch.save({"en_train": en_rows[:500], "splice_train": splice_rows}, out_dir / "extra_bilingual.pt")
    summary = {
        "fa_train": len(fa_rows),
        "perle_train_weighted": len(perle_rows),
        "splice_train": len(splice_rows),
        "en_train": min(500, len(en_rows)),
        "fa_dev": len(cached["fa_dev"]),
        "cs_dev": len(cached["cs_dev"]),
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()
    print("Koochik prep summary:", summary, flush=True)
    return summary


@app.function(
    gpu="L40S",
    cpu=4,
    memory=24576,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
    timeout=3600,
    retries=0,
    max_containers=1,
)
def train_modal_koochik(stage1_steps: int = 600, stage2_steps: int = 1800) -> dict:
    """Two-stage L40S BF16 fine-tuning of 114.7M Koochik 0.9 with -2.0 bilingual head init."""
    import random
    import shutil
    import time

    from safetensors.torch import load_file

    from persian_stt.data import RizehBilingualTokenizer
    from persian_stt.models.rizeh_hybrid import RizehHybridFastConformer
    from persian_stt.training.rizeh_trainer import (
        RizehTrainConfig,
        collate_rizeh_batch,
        evaluate_rizeh_split,
        train_rizeh_stage,
    )

    t0 = time.monotonic()
    vol.reload()
    vroot = Path(VOL_MOUNT)
    out_dir = vroot / "checkpoints" / "v4_koochik_hybrid_fa_en"
    report_path = vroot / "koochik_train_report.json"

    cached = torch.load(vroot / "prepared_v3" / "dataset_v3.pt", weights_only=True)
    extras = torch.load(vroot / "prepared_v4_koochik" / "extra_bilingual.pt", weights_only=True)

    def _unpack(items: list[dict]) -> list[dict]:
        return [
            {
                "id": it["id"],
                "wav_16k": it["wav_i16"].float() / 32767.0,
                "text": it["text"],
                "source": it["source"],
            }
            for it in items
        ]

    fa_train = _unpack(cached["fa_train"])
    perle_train = [r for r in _unpack(cached["cs_train"]) if r["source"] == "perle_fa_en_cs"]
    splice_train = _unpack(extras["splice_train"])
    cs_train = perle_train + splice_train
    en_train = _unpack(extras["en_train"])
    fa_dev = _unpack(cached["fa_dev"])
    cs_dev = _unpack(cached["cs_dev"])

    tok = RizehBilingualTokenizer(vroot / "tokenizer_koochik_1280.model")
    model = RizehHybridFastConformer.from_nemo(
        vroot / "shenava-koochik-0.9.nemo",
        extract_dir=vroot / "extracted_koochik_base",
        device="cuda",
    )
    model.expand_vocabulary(tok, new_token_bias=-2.0)

    before_fa = evaluate_rizeh_split(model, fa_dev, att_context_size=[70, 1])
    before_cs = evaluate_rizeh_split(model, cs_dev, att_context_size=[70, 1], code_switch=True)
    print("BEFORE KOOCHIK:", {"fa_dev": before_fa, "cs_dev": before_cs}, flush=True)

    rng = random.Random(42)

    def _mix_stream(batch_size: int, fa_prob: float, cs_prob: float):
        while True:
            batch = []
            for _ in range(batch_size):
                p = rng.random()
                if p < fa_prob:
                    item = dict(rng.choice(fa_train))
                elif p < fa_prob + cs_prob or not en_train:
                    if perle_train and splice_train:
                        item = dict(rng.choice(perle_train) if rng.random() < 0.5 else rng.choice(splice_train))
                    else:
                        item = dict(rng.choice(cs_train))
                else:
                    item = dict(rng.choice(en_train))
                # Light spectral-tilt EQ perturbation (p=0.25) to match laptop mic responses
                if rng.random() < 0.25 and item["wav_16k"].numel() > 16:
                    w = item["wav_16k"]
                    alpha = rng.uniform(-0.18, 0.18)
                    tilted = torch.cat([w[:1], w[1:] - alpha * w[:-1]])
                    scale = w.pow(2).mean().sqrt() / tilted.pow(2).mean().sqrt().clamp_min(1e-6)
                    item["wav_16k"] = (tilted * scale).clamp(-1.0, 1.0)
                batch.append(item)
            yield collate_rizeh_batch(batch, tok)

    stage1_dir = out_dir / "stage1"
    stage2_dir = out_dir / "stage2"

    # Stage 1: Freeze encoder, align the +256 Latin English BPE rows
    s1 = train_rizeh_stage(
        model,
        _mix_stream(12, fa_prob=0.45, cs_prob=0.40),
        RizehTrainConfig(
            steps=stage1_steps,
            batch_size=12,
            grad_accum_steps=2,
            encoder_lr=0.0,
            head_lr=5e-4,
            warmup_steps=min(60, max(10, stage1_steps // 10)),
            freeze_encoder=True,
            anchor_weight=0.0,
            ctc_weight=0.3,
            augment=True,
            noise_prob=0.15,
            log_every=50,
            eval_every=200,
            out_dir=str(stage1_dir),
            seed=42,
            max_seconds=900.0,
        ),
        dev_fa=fa_dev,
        dev_cs=cs_dev,
        device="cuda",
        precision="bf16",
        stage_name="stage1_heads",
    )
    vol.commit()

    # Reload Stage 1 best before Stage 2 so Stage 2 starts from the best aligned heads
    s1_best_weights = stage1_dir / "best" / "model.safetensors"
    if s1_best_weights.exists():
        model.load_state_dict(load_file(s1_best_weights, device="cuda"), strict=True)

    rem_seconds = max(60.0, 2200.0 - (time.monotonic() - t0))

    # Stage 2: Joint differential adaptation with encoder L2 anchor
    s2 = train_rizeh_stage(
        model,
        _mix_stream(8, fa_prob=0.70, cs_prob=0.25),
        RizehTrainConfig(
            steps=stage2_steps,
            batch_size=8,
            grad_accum_steps=3,
            encoder_lr=2.0e-5,
            head_lr=8.0e-5,
            warmup_steps=min(150, max(20, stage2_steps // 10)),
            freeze_encoder=False,
            anchor_weight=5.0,
            ctc_weight=0.3,
            augment=True,
            noise_prob=0.25,
            log_every=60,
            eval_every=300,
            out_dir=str(stage2_dir),
            seed=43,
            max_seconds=rem_seconds,
        ),
        dev_fa=fa_dev,
        dev_cs=cs_dev,
        device="cuda",
        precision="bf16",
        stage_name="stage2_joint",
    )

    def _score_dir(ckpt_dir: Path) -> tuple[float, dict, dict]:
        m = RizehHybridFastConformer.from_pretrained(ckpt_dir, device="cuda")
        fa_m = evaluate_rizeh_split(m, fa_dev, att_context_size=[70, 1])
        cs_m = evaluate_rizeh_split(m, cs_dev, att_context_size=[70, 1], code_switch=True)
        return float(fa_m["wer_norm"]) + 0.30 * float(cs_m["cs_wer"]), fa_m, cs_m

    s1_score, s1_fa, s1_cs = _score_dir(stage1_dir / "best")
    s2_score, s2_fa, s2_cs = _score_dir(stage2_dir / "best")
    if s1_score <= s2_score:
        winner_dir, after_fa, after_cs = stage1_dir / "best", s1_fa, s1_cs
    else:
        winner_dir, after_fa, after_cs = stage2_dir / "best", s2_fa, s2_cs

    best_out = out_dir / "best"
    best_out.mkdir(parents=True, exist_ok=True)
    for fname in ("model.safetensors", "arch_spec.yaml", "tokenizer.model"):
        shutil.copy2(winner_dir / fname, best_out / fname)
    for src_m, name_m in (
        (stage1_dir / "metrics_stage1_heads.jsonl", "metrics_stage1_heads.jsonl"),
        (stage2_dir / "metrics_stage2_joint.jsonl", "metrics_stage2_joint.jsonl"),
    ):
        if src_m.exists():
            shutil.copy2(src_m, out_dir / name_m)

    elapsed = round(time.monotonic() - t0, 2)
    est_usd = round(elapsed * (0.000553 + 4 * 0.0000131 + 24 * 0.00000222), 4)

    report = {
        "model": "v4_koochik_hybrid",
        "before": {"fa_dev": before_fa, "cs_dev": before_cs},
        "after_best": {"fa_dev": after_fa, "cs_dev": after_cs},
        "stage1": s1,
        "stage2": s2,
        "gpu_elapsed_seconds": elapsed,
        "estimated_cost_usd": est_usd,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    vol.commit()
    print("KOOCHIK TRAINING REPORT:", json.dumps(report, ensure_ascii=False), flush=True)
    return report


@app.local_entrypoint()
def run(stage1_steps: int = 600, stage2_steps: int = 1800) -> None:
    """Upload Koochik .nemo if needed, train on Modal L40S, and pull best checkpoint locally."""
    nemo_path = ROOT / "checkpoints" / "koochik-0.9-base" / "shenava-koochik-0.9.nemo"
    assert nemo_path.exists(), f"Missing {nemo_path}"

    existing = {e.path for e in vol.listdir("/")}
    if "shenava-koochik-0.9.nemo" not in existing:
        print("Uploading shenava-koochik-0.9.nemo to Modal Volume...", flush=True)
        with vol.batch_upload(force=False) as batch:
            batch.put_file(str(nemo_path), "shenava-koochik-0.9.nemo")

    print("Preparing Koochik extras on Modal...", flush=True)
    prep_summary = prepare_koochik_extras.remote()
    print("Prep summary:", prep_summary, flush=True)

    print("Running L40S 2-stage fine-tuning for 114.7M Koochik...", flush=True)
    report = train_modal_koochik.remote(stage1_steps=stage1_steps, stage2_steps=stage2_steps)

    dest = ROOT / "checkpoints" / "v4_koochik_hybrid_fa_en" / "latest"
    dest.mkdir(parents=True, exist_ok=True)
    for fname in ("model.safetensors", "arch_spec.yaml", "tokenizer.model"):
        data = b"".join(vol.read_file(f"checkpoints/v4_koochik_hybrid_fa_en/best/{fname}"))
        (dest / fname).write_bytes(data)
    for mname in ("metrics_stage1_heads.jsonl", "metrics_stage2_joint.jsonl"):
        try:
            data = b"".join(vol.read_file(f"checkpoints/v4_koochik_hybrid_fa_en/{mname}"))
            (dest.parent / mname).write_bytes(data)
        except FileNotFoundError:
            print(f"Metrics file missing on volume: {mname}", flush=True)

    out_report = ROOT / "experiments" / "v4_koochik_modal_report.json"
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved fine-tuned 114.7M Apache-2.0 model -> {dest}", flush=True)
    print(f"Saved report -> {out_report}", flush=True)
