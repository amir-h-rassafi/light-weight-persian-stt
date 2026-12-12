"""Modal L40S multi-dataset fine-tuning for Apache-2.0 bilingual streaming Rizeh 0.9."""

import json
import tarfile
from pathlib import Path

import modal
import torch

ROOT = Path(__file__).resolve().parent
APP_NAME = "persian-stt-rizeh-v3"
VOL_NAME = "persian-stt-rizeh-v3"
VOL_MOUNT = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.4.0",
        "torchaudio>=2.4.0",
        "safetensors>=0.4.0",
        "huggingface-hub>=0.25.0",
        "pyyaml>=6.0",
        "numpy>=1.26.0,<2.3.0",
        "datasets>=3.0.0",
        "soundfile>=0.12.0",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "jiwer>=3.0.0",
        # training/__init__.py imports the CTC trainer, which imports tensorboard.
        # evaluation.metrics imports the speaker tracker, which imports onnxruntime.
        "tensorboard>=2.17.0",
        "onnxruntime>=1.19.0",
    )
    .env({"PYTHONPATH": "/app/src"})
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
    timeout=1800,
    retries=0,
    max_containers=1,
)
def prepare_modal_dataset() -> dict[str, int]:
    """Build speaker-disjoint, test-leakage-free bilingual dataset cache on Modal Volume."""
    import random
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import HfFileSystem

    from persian_stt.data import (
        decode_audio_16k,
        expand_rizeh_tokenizer_with_english,
        is_valid_utterance,
        iter_utterances,
        normalize_fa_en,
        splice_code_switch,
        transcript_hash,
    )

    vol.reload()
    vroot = Path(VOL_MOUNT)
    prep_dir = vroot / "prepared_v3"
    if (prep_dir / "manifest.json").exists() and (vroot / "tokenizer_1280.model").exists():
        summary = json.loads((prep_dir / "manifest.json").read_text(encoding="utf-8"))
        print("Reusing cached Modal dataset:", summary, flush=True)
        return summary

    prep_dir.mkdir(parents=True, exist_ok=True)
    banned_info = json.loads((vroot / "banned_info.json").read_text(encoding="utf-8"))
    banned_hashes: set[str] = set(banned_info["hashes"])
    banned_perle_ids: set[str] = set(banned_info["perle_ids"])

    def _to_int16(wav: torch.Tensor) -> torch.Tensor:
        return torch.clamp(wav.detach().float() * 32767.0, -32768.0, 32767.0).to(torch.int16)

    def _pack(clips: list[dict]) -> list[dict]:
        return [
            {"id": c["id"], "wav_i16": _to_int16(c["wav_16k"]), "text": c["text"], "source": c["source"]}
            for c in clips
        ]

    # 1. Local Common Voice Persian (~5,500 clips across 36 train + 2 dev speakers)
    cv_dir = prep_dir / "cv_unpacked"
    with tarfile.open(vroot / "cv_local_train_dev.tar", "r:*") as tf:
        tf.extractall(cv_dir, filter="data")

    cv_train: list[dict] = []
    cv_dev: list[dict] = []
    for line in (cv_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        norm = item["text"]
        if transcript_hash(norm) in banned_hashes:
            continue
        try:
            wav = decode_audio_16k(cv_dir / item["rel_path"])
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Skipping unreadable CV clip {item['rel_path']}: {exc}", flush=True)
            continue
        if not is_valid_utterance(wav, norm, min_sec=0.8, max_sec=14.0):
            continue
        row = {"id": item["id"], "wav_16k": wav, "text": norm, "source": "cv_fa_local"}
        if item["split"] == "dev":
            cv_dev.append(row)
        else:
            cv_train.append(row)
    cv_dev = cv_dev[:40]
    print(f"Prepared CV local: train={len(cv_train)}, dev={len(cv_dev)}", flush=True)

    # 2. FLEURS Persian (val for dev + up to 2400 train clips)
    fleurs_dev = [
        c for c in iter_utterances("fleurs_fa_ir", split="validation", limit=48)
        if c["wav_16k"].numel() <= 14 * 16000
    ][:40]
    dev_hashes = {transcript_hash(c["text"]) for c in (fleurs_dev + cv_dev)}
    all_banned = banned_hashes | dev_hashes

    fleurs_train = [
        c for c in iter_utterances("fleurs_fa_ir", split="train", limit=2400, excluded_hashes=all_banned)
        if c["wav_16k"].numel() <= 14 * 16000
    ]
    print(f"Prepared FLEURS: train={len(fleurs_train)}, dev={len(fleurs_dev)}", flush=True)

    # 3. SeyedAli MIT Persian Speech Dataset (up to 3,000 train clips)
    seyed_train = [
        c for c in iter_utterances("seyedali_fa", split="train", limit=3000, excluded_hashes=all_banned)
        if 0.8 * 16000 <= c["wav_16k"].numel() <= 14 * 16000
    ]
    print(f"Prepared SeyedAli: train={len(seyed_train)}", flush=True)

    # 4. Optional Thomcles/Persian-Farsi-Speech if HF_TOKEN authorized (mos_ovr >= 2.8)
    pfs_train: list[dict] = []
    try:
        for c in iter_utterances(
            "persian_farsi_speech", split="train", limit=1500, excluded_hashes=all_banned
        ):
            if 0.8 * 16000 <= c["wav_16k"].numel() <= 14 * 16000:
                pfs_train.append(c)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"Skipping gated persian_farsi_speech ({type(exc).__name__}): {exc}", flush=True)
    print(f"Prepared Persian-Farsi-Speech: train={len(pfs_train)}", flush=True)

    # 5. Held-in Perle-ai Persian-English Code-Switch (strictly excluding perle_100.pt!)
    fs = HfFileSystem()
    perle_rows = []
    with fs.open("datasets/Perle-ai/ASR_Code_Switch/data/persian_english/metadata.jsonl", "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            pid = f"perle_{idx}"
            row = json.loads(line)
            norm = normalize_fa_en(row["transcript"])
            if not norm or pid in banned_perle_ids or transcript_hash(norm) in all_banned:
                continue
            perle_rows.append((pid, row["file_name"], norm))

    def _fetch_perle(item: tuple[str, str, str]) -> dict | None:
        pid, rel, norm = item
        try:
            with HfFileSystem().open(
                f"datasets/Perle-ai/ASR_Code_Switch/data/persian_english/{rel}", "rb"
            ) as af:
                wav = decode_audio_16k(af.read())
            if not is_valid_utterance(wav, norm, min_sec=0.8, max_sec=14.0):
                return None
            return {"id": pid, "wav_16k": wav, "text": norm, "source": "perle_fa_en_cs"}
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Skipping unreadable Perle clip {pid}: {exc}", flush=True)
            return None

    with ThreadPoolExecutor(max_workers=12) as pool:
        perle_all = [r for r in pool.map(_fetch_perle, perle_rows) if r is not None]

    perle_dev = perle_all[:24]
    perle_train = perle_all[24:]
    print(f"Prepared Perle held-in: train={len(perle_train)}, dev={len(perle_dev)}", flush=True)

    # 6. Clean LibriSpeech English + Synthetic Intra-Sentence Persian-English Splice
    en_pool = [
        c for c in iter_utterances("librispeech_clean_100", split="train", limit=1400)
        if 1.0 * 16000 <= c["wav_16k"].numel() <= 6.5 * 16000
    ]
    fa_for_splice = [c for c in (cv_train + fleurs_train + seyed_train) if c["wav_16k"].numel() <= 7.0 * 16000]
    rng = random.Random(42)
    rng.shuffle(fa_for_splice)
    rng.shuffle(en_pool)

    splice_train: list[dict] = []
    n_splice = min(900, len(fa_for_splice), len(en_pool))
    for i in range(n_splice):
        fa_c = fa_for_splice[i]
        en_c = en_pool[i]
        if i % 3 == 0:
            wav, txt = splice_code_switch(en_c["wav_16k"], en_c["text"], fa_c["wav_16k"], fa_c["text"])
        else:
            wav, txt = splice_code_switch(fa_c["wav_16k"], fa_c["text"], en_c["wav_16k"], en_c["text"])
        if wav.numel() <= 14 * 16000:
            splice_train.append({"id": f"splice_{i}", "wav_16k": wav, "text": txt, "source": "splice_fa_en"})
    en_train = en_pool[:400]
    print(f"Prepared English/Splice: en={len(en_train)}, splice={len(splice_train)}", flush=True)

    # 7. Build 1,280 bilingual tokenizer from Rizeh 0.9 base + held-in English lines
    base_tok = _extract_nemo_tokenizer(vroot / "shenava-rizeh-0.9.nemo", prep_dir / "base_1024.model")
    en_texts = [c["text"] for c in (perle_train + en_pool)]
    expand_rizeh_tokenizer_with_english(
        base_tok,
        vroot / "tokenizer_1280.model",
        english_texts=en_texts,
        num_new_tokens=256,
    )

    fa_train_all = cv_train + fleurs_train + seyed_train + pfs_train
    cs_train_all = (perle_train * 4) + splice_train
    torch.save(
        {
            "fa_train": _pack(fa_train_all),
            "cs_train": _pack(cs_train_all),
            "en_train": _pack(en_train),
            "fa_dev": _pack(fleurs_dev + cv_dev),
            "cs_dev": _pack(perle_dev),
        },
        prep_dir / "dataset_v3.pt",
    )
    summary = {
        "cv_train": len(cv_train),
        "fleurs_train": len(fleurs_train),
        "seyed_train": len(seyed_train),
        "pfs_train": len(pfs_train),
        "perle_train": len(perle_train),
        "splice_train": len(splice_train),
        "en_train": len(en_train),
        "fa_dev": len(fleurs_dev) + len(cv_dev),
        "cs_dev": len(perle_dev),
    }
    (prep_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()
    print("Dataset cached on Modal Volume:", summary, flush=True)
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
def train_modal_rizeh(stage1_steps: int = 400, stage2_steps: int = 1800) -> dict:
    """Two-stage BF16 multi-dataset fine-tuning of Rizeh 0.9 into Apache-2.0 fa+en streaming."""
    import random
    import time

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
    out_dir = vroot / "checkpoints" / "v3_rizeh_hybrid_fa_en"
    report_path = vroot / "train_report.json"

    raw = torch.load(vroot / "prepared_v3" / "dataset_v3.pt", weights_only=True)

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

    fa_train = _unpack(raw["fa_train"])
    cs_train = _unpack(raw["cs_train"])
    en_train = _unpack(raw["en_train"])
    fa_dev = _unpack(raw["fa_dev"])
    cs_dev = _unpack(raw["cs_dev"])

    tok = RizehBilingualTokenizer(vroot / "tokenizer_1280.model")
    model = RizehHybridFastConformer.from_nemo(
        vroot / "shenava-rizeh-0.9.nemo",
        extract_dir=vroot / "extracted_base",
        device="cuda",
    )
    model.expand_vocabulary(tok)

    before_fa = evaluate_rizeh_split(model, fa_dev, att_context_size=[70, 1])
    before_cs = evaluate_rizeh_split(model, cs_dev, att_context_size=[70, 1], code_switch=True)
    print("BEFORE:", {"fa_dev": before_fa, "cs_dev": before_cs}, flush=True)

    rng = random.Random(42)

    def _mix_stream(batch_size: int, fa_prob: float, cs_prob: float):
        while True:
            batch = []
            for _ in range(batch_size):
                p = rng.random()
                if p < fa_prob:
                    batch.append(rng.choice(fa_train))
                elif p < fa_prob + cs_prob:
                    batch.append(rng.choice(cs_train))
                else:
                    batch.append(rng.choice(en_train))
            yield collate_rizeh_batch(batch, tok)

    # Stage 1: Freeze encoder, align expanded 256 English BPE head embeddings
    s1 = train_rizeh_stage(
        model,
        _mix_stream(12, fa_prob=0.50, cs_prob=0.35),
        RizehTrainConfig(
            steps=stage1_steps,
            batch_size=12,
            grad_accum_steps=2,
            encoder_lr=0.0,
            head_lr=3e-4,
            warmup_steps=min(60, max(10, stage1_steps // 6)),
            freeze_encoder=True,
            anchor_weight=0.0,
            ctc_weight=0.3,
            augment=True,
            noise_prob=0.15,
            log_every=40,
            eval_every=200,
            out_dir=str(out_dir),
            seed=42,
        ),
        dev_fa=fa_dev,
        dev_cs=cs_dev,
        device="cuda",
        precision="bf16",
        stage_name="stage1_heads",
    )
    vol.commit()

    # Stage 2: Joint differential adaptation with encoder L2 anchor to prevent Persian drift
    s2 = train_rizeh_stage(
        model,
        _mix_stream(10, fa_prob=0.75, cs_prob=0.20),
        RizehTrainConfig(
            steps=stage2_steps,
            batch_size=10,
            grad_accum_steps=2,
            encoder_lr=2.5e-5,
            head_lr=8e-5,
            warmup_steps=min(150, max(20, stage2_steps // 10)),
            freeze_encoder=False,
            anchor_weight=5.0,
            ctc_weight=0.3,
            augment=True,
            noise_prob=0.20,
            log_every=60,
            eval_every=300,
            out_dir=str(out_dir),
            seed=43,
        ),
        dev_fa=fa_dev,
        dev_cs=cs_dev,
        device="cuda",
        precision="bf16",
        stage_name="stage2_joint",
    )

    best_model = RizehHybridFastConformer.from_pretrained(out_dir / "best", device="cuda")
    after_fa = evaluate_rizeh_split(best_model, fa_dev, att_context_size=[70, 1])
    after_cs = evaluate_rizeh_split(best_model, cs_dev, att_context_size=[70, 1], code_switch=True)
    elapsed = round(time.monotonic() - t0, 2)
    est_usd = round(elapsed * (0.000553 + 4 * 0.0000131 + 24 * 0.00000222), 4)

    report = {
        "before": {"fa_dev": before_fa, "cs_dev": before_cs},
        "after_best": {"fa_dev": after_fa, "cs_dev": after_cs},
        "stage1": s1,
        "stage2": s2,
        "gpu_elapsed_seconds": elapsed,
        "estimated_cost_usd": est_usd,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    vol.commit()
    print("TRAINING REPORT:", json.dumps(report, ensure_ascii=False), flush=True)
    return report


def _build_local_cv_bundle_and_banned() -> tuple[Path, Path]:
    from persian_stt.data import load_local_common_voice_fa, transcript_hash

    cache_dir = ROOT / "checkpoints" / "rizeh-0.9-base"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Compute all hashes from frozen benchmarks
    banned_hashes: set[str] = set()
    for fname in ("fleurs_test_100.pt", "farsi_asr_100.pt", "perle_100.pt"):
        p = ROOT / "checkpoints" / "public-benchmark" / fname
        if p.exists():
            rows = torch.load(p, weights_only=True)
            for r in rows:
                banned_hashes.add(transcript_hash(r["text"]))

    perle_test = torch.load(ROOT / "checkpoints" / "public-benchmark" / "perle_100.pt", weights_only=True)
    perle_ids = sorted(str(r["id"]) for r in perle_test)

    # 2. Split local Common Voice (/home/amir/Downloads/persian_audio_1/fa) deterministically by speaker
    cv_raw = load_local_common_voice_fa(heldout_speakers=4, seed=42, excluded_hashes=banned_hashes, decode=False)

    # Save 100 speaker-disjoint clips locally into public-benchmark/cv_fa_test.pt
    from persian_stt.data import decode_audio_16k, is_valid_utterance

    cv_test_path = ROOT / "checkpoints" / "public-benchmark" / "cv_fa_test.pt"
    if not cv_test_path.exists():
        test_decoded = []
        for item in cv_raw["test"]:
            wav = decode_audio_16k(item["clip_path"])
            if is_valid_utterance(wav, item["text"]):
                test_decoded.append(
                    {
                        "id": item["id"],
                        "wav_16k": wav,
                        "text": item["text"],
                        "speaker_id": item["speaker_id"],
                        "source": "cv_fa_local",
                    }
                )
            if len(test_decoded) >= 100:
                break
        torch.save(test_decoded, cv_test_path)
        print(f"Saved {len(test_decoded)} unseen-speaker test clips -> {cv_test_path}")

    for item in cv_raw["test"]:
        banned_hashes.add(transcript_hash(item["text"]))

    banned_path = cache_dir / "banned_info.json"
    banned_path.write_text(
        json.dumps({"hashes": sorted(banned_hashes), "perle_ids": perle_ids}), encoding="utf-8"
    )

    tar_path = cache_dir / "cv_local_train_dev.tar"
    if not tar_path.exists():
        manifest_lines: list[str] = []
        with tarfile.open(tar_path, "w") as tf:
            for split_name in ("train", "dev"):
                for item in cv_raw[split_name]:
                    rel = f"clips/{item['clip_name']}"
                    tf.add(item["clip_path"], arcname=rel)
                    manifest_lines.append(
                        json.dumps(
                            {
                                "id": item["id"],
                                "split": split_name,
                                "rel_path": rel,
                                "text": item["text"],
                            },
                            ensure_ascii=False,
                        )
                    )
            import io

            mb = ("\n".join(manifest_lines) + "\n").encode("utf-8")
            ti = tarfile.TarInfo("manifest.jsonl")
            ti.size = len(mb)
            tf.addfile(ti, io.BytesIO(mb))
        print(f"Packed CV local train+dev tar -> {tar_path} ({tar_path.stat().st_size / 1e6:.1f} MB)")

    return tar_path, banned_path


@app.local_entrypoint()
def run(stage1_steps: int = 400, stage2_steps: int = 1800) -> None:
    """Upload local Common Voice + Rizeh .nemo, run Modal training, and download best checkpoint."""
    tar_path, banned_path = _build_local_cv_bundle_and_banned()
    nemo_path = ROOT / "checkpoints" / "rizeh-0.9-base" / "shenava-rizeh-0.9.nemo"
    assert nemo_path.exists(), f"Missing {nemo_path}"

    existing = {e.path for e in vol.listdir("/")}
    with vol.batch_upload(force=True) as batch:
        batch.put_file(str(banned_path), "banned_info.json")
        if "cv_local_train_dev.tar" not in existing:
            print("Uploading cv_local_train_dev.tar to Modal Volume...", flush=True)
            batch.put_file(str(tar_path), "cv_local_train_dev.tar")
        if "shenava-rizeh-0.9.nemo" not in existing:
            print("Uploading shenava-rizeh-0.9.nemo to Modal Volume...", flush=True)
            batch.put_file(str(nemo_path), "shenava-rizeh-0.9.nemo")

    print("Preparing dataset on Modal...", flush=True)
    prep_summary = prepare_modal_dataset.remote()
    print("Prep summary:", prep_summary, flush=True)

    print("Running L40S 2-stage fine-tuning on Modal...", flush=True)
    report = train_modal_rizeh.remote(stage1_steps=stage1_steps, stage2_steps=stage2_steps)

    dest = ROOT / "checkpoints" / "v3_rizeh_hybrid_fa_en" / "latest"
    dest.mkdir(parents=True, exist_ok=True)
    for fname in ("model.safetensors", "arch_spec.yaml", "tokenizer.model"):
        data = b"".join(vol.read_file(f"checkpoints/v3_rizeh_hybrid_fa_en/best/{fname}"))
        (dest / fname).write_bytes(data)
    for mname in ("metrics_stage1_heads.jsonl", "metrics_stage2_joint.jsonl"):
        try:
            data = b"".join(vol.read_file(f"checkpoints/v3_rizeh_hybrid_fa_en/{mname}"))
            (dest.parent / mname).write_bytes(data)
        except FileNotFoundError:
            print(f"Metrics file not present on volume: {mname}", flush=True)

    out_report = ROOT / "experiments" / "v3_rizeh_modal_report.json"
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved fine-tuned Apache-2.0 model -> {dest}", flush=True)
    print(f"Saved report -> {out_report}", flush=True)
