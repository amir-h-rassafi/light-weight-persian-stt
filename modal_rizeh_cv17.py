"""Fine-tune untouched Rizeh 0.9 on the official Common Voice 17 Persian train split.

That split is 30.7 hours, 28,893 human-validated clips, one 713 MB tar. The official
dev split has no speakers in common with train. This does not download the 373-hour
validated dump.
"""

from __future__ import annotations

import csv
import json
import queue
import random
import tarfile
import threading
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
APP_NAME = "persian-stt-rizeh-cv17"
VOL_NAME = "persian-stt-rizeh-v3"
VOL_MOUNT = "/vol"
CV_REPO = "fsicoli/common_voice_17_0"

# L40S $0.000553/s plus 8 cores and 32 GiB. Three hours is about $7.87.
GPU_USD_PER_S = 0.000553 + 8 * 0.0000131 + 32 * 0.00000222
GPU_TIMEOUT_S = 10800
GPU_SOFT_USD = 6.0
MIN_PASS_USD = 1.5
_TAR_LOCK = threading.Lock()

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
        "tensorboard>=2.17.0",
        "onnxruntime>=1.19.0",
    )
    .env({"PYTHONPATH": "/app/src", "HF_XET_HIGH_PERFORMANCE": "1", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ROOT / "src", remote_path="/app/src")
    .add_local_dir(ROOT / "configs", remote_path="/app/configs")
)

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])


def _read_tsv(path: Path) -> list[dict[str, str]]:
    csv.field_size_limit(10**8)
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _tar_index(path: Path) -> tuple[tarfile.TarFile, dict[str, tarfile.TarInfo]]:
    handle = tarfile.open(path, "r:")  # noqa: SIM115
    index = {
        Path(member.name).name: member
        for member in handle.getmembers()
        if member.isfile() and member.name.endswith(".mp3")
    }
    return handle, index


def _read_member(handle: tarfile.TarFile, member: tarfile.TarInfo) -> bytes:
    with _TAR_LOCK:
        extracted = handle.extractfile(member)
        if extracted is None:
            raise FileNotFoundError(member.name)
        return extracted.read()


@app.function(
    gpu="L40S",
    cpu=8,
    memory=32768,
    timeout=GPU_TIMEOUT_S,
    retries=0,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def train(max_epochs: int = 3, batch_size: int = 16) -> dict:
    """Up to three passes over the 31-hour train split. Stop when WER does not fall."""
    import torch
    from huggingface_hub import hf_hub_download

    from persian_stt.data.audio import decode_audio_16k, is_valid_utterance
    from persian_stt.data.normalizer import normalize_fa_en
    from persian_stt.data.rizeh_tokenizer import RizehBilingualTokenizer
    from persian_stt.data.sources import transcript_hash
    from persian_stt.models.rizeh_hybrid import RizehHybridFastConformer
    from persian_stt.training.rizeh_trainer import collate_rizeh_batch, evaluate_rizeh_split

    t0 = time.monotonic()

    def gpu_spent() -> float:
        return (time.monotonic() - t0) * GPU_USD_PER_S

    vol.reload()
    nemo = Path(VOL_MOUNT) / "shenava-rizeh-0.9.nemo"
    if not nemo.exists():
        raise FileNotFoundError(f"Missing base weights at {nemo}")

    local = Path("/tmp/cv17")
    local.mkdir(parents=True, exist_ok=True)
    files = {
        "train_tar": "audio/fa/train/fa_train_0.tar",
        "dev_tar": "audio/fa/dev/fa_dev_0.tar",
        "train_tsv": "transcript/fa/train.tsv",
        "dev_tsv": "transcript/fa/dev.tsv",
        "dur_tsv": "transcript/fa/clip_durations.tsv",
    }
    paths: dict[str, Path] = {}
    for key, name in files.items():
        print(f"fetch {name}", flush=True)
        saved = hf_hub_download(CV_REPO, name, repo_type="dataset", local_dir=str(local))
        paths[key] = Path(saved)

    durations = {
        row["clip"]: float(row["duration[ms]"]) / 1000.0 for row in _read_tsv(paths["dur_tsv"])
    }

    def rows_for(tsv: Path) -> list[dict]:
        kept = []
        for row in _read_tsv(tsv):
            if int(row.get("down_votes") or 0) > 0:
                continue
            dur = durations.get(row["path"], 0.0)
            if not (0.8 <= dur <= 16.0):
                continue
            text = normalize_fa_en(str(row.get("sentence") or ""))
            if not text:
                continue
            kept.append({"path": row["path"], "text": text, "duration_s": dur})
        return kept

    dev_rows = rows_for(paths["dev_tsv"])
    random.Random(42).shuffle(dev_rows)
    dev_rows = dev_rows[:200]
    dev_hashes = {transcript_hash(item["text"]) for item in dev_rows}
    train_rows = [
        item for item in rows_for(paths["train_tsv"]) if transcript_hash(item["text"]) not in dev_hashes
    ]
    train_hours = sum(item["duration_s"] for item in train_rows) / 3600.0
    print(
        f"train_clips={len(train_rows)} train_hours={train_hours:.2f} dev={len(dev_rows)}",
        flush=True,
    )
    if train_hours < 20:
        raise RuntimeError(f"Train split is only {train_hours:.2f}h")

    train_tar, train_index = _tar_index(paths["train_tar"])
    dev_tar, dev_index = _tar_index(paths["dev_tar"])
    dev_clips = []
    for item in dev_rows:
        member = dev_index.get(item["path"])
        if member is None:
            continue
        wav = decode_audio_16k(_read_member(dev_tar, member))
        dev_clips.append({"wav_16k": wav, "text": item["text"]})
    if len(dev_clips) < 50:
        raise RuntimeError(f"Only decoded {len(dev_clips)} dev clips")

    model = RizehHybridFastConformer.from_nemo(
        nemo, extract_dir=Path(VOL_MOUNT) / "rizeh09_extracted", device="cuda"
    )
    tok = model.tokenizer
    assert isinstance(tok, RizehBilingualTokenizer)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params={n_params / 1e6:.2f}M vocab={tok.vocab_size}", flush=True)
    print(
        f"budget gpu_soft=${GPU_SOFT_USD:.2f} timeout_s={GPU_TIMEOUT_S} "
        f"rate=${GPU_USD_PER_S * 3600:.2f}/h",
        flush=True,
    )

    out_dir = Path(VOL_MOUNT) / "checkpoints" / "v3_rizeh_cv17"
    out_dir.mkdir(parents=True, exist_ok=True)

    def score(tag: str) -> dict:
        metrics = evaluate_rizeh_split(model, dev_clips, att_context_size=[70, 1])
        hyp = model.decode_greedy(
            dev_clips[0]["wav_16k"].unsqueeze(0).cuda(),
            torch.tensor([dev_clips[0]["wav_16k"].numel()], device="cuda"),
            att_context_size=[70, 1],
        )[0]
        print(
            f"{tag} wer={metrics['wer_norm']:.2f} cer={metrics['cer_norm']:.2f} n={metrics['n']}",
            flush=True,
        )
        print(f"{tag} REF: {dev_clips[0]['text'][:100]}", flush=True)
        print(f"{tag} HYP: {hyp[:100]}", flush=True)
        return metrics

    baseline = score("BEFORE")
    best_wer = float(baseline["wer_norm"])
    model.save_pretrained(out_dir / "best")
    vol.commit()
    history = [{"epoch": 0, "wer_norm": baseline["wer_norm"], "cer_norm": baseline["cer_norm"]}]
    stop_reason = "completed"

    def batches(epoch: int):
        order = list(range(len(train_rows)))
        random.Random(1000 + epoch).shuffle(order)
        incoming: queue.Queue = queue.Queue()
        for idx in order:
            incoming.put(train_rows[idx])
        outgoing: queue.Queue = queue.Queue(maxsize=48)

        def worker() -> None:
            while True:
                row = incoming.get()
                if row is None:
                    outgoing.put(None)
                    return
                try:
                    member = train_index.get(row["path"])
                    if member is None:
                        continue
                    wav = decode_audio_16k(_read_member(train_tar, member))
                    if is_valid_utterance(wav, row["text"], min_sec=0.8, max_sec=16.0):
                        outgoing.put({"wav_16k": wav, "text": row["text"]})
                except (OSError, RuntimeError, ValueError) as exc:
                    print(f"Skipping unreadable clip: {exc}", flush=True)
                    continue

        for _ in range(4):
            incoming.put(None)
            threading.Thread(target=worker, daemon=True).start()
        batch: list[dict] = []
        finished = 0
        while finished < 4:
            item = outgoing.get()
            if item is None:
                finished += 1
                continue
            batch.append(item)
            if len(batch) == batch_size:
                yield collate_rizeh_batch(batch, tok)
                batch = []
        if len(batch) >= 4:
            yield collate_rizeh_batch(batch, tok)

    budget_stop = False
    for epoch in range(1, max_epochs + 1):
        spent = gpu_spent()
        if spent + MIN_PASS_USD > GPU_SOFT_USD:
            stop_reason = "budget"
            print(
                f"stop: gpu=${spent:.2f}, less than ${MIN_PASS_USD:.1f} left under ${GPU_SOFT_USD:.2f}",
                flush=True,
            )
            break
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
        step = 0
        loss_sum = 0.0
        for batch in batches(epoch):
            if gpu_spent() >= GPU_SOFT_USD:
                budget_stop = True
                stop_reason = "budget"
                print(f"stop: gpu=${gpu_spent():.2f} reached ${GPU_SOFT_USD:.2f}", flush=True)
                break
            step += 1
            batch = {key: value.cuda(non_blocking=True) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model.compute_loss(
                    batch, augment=True, att_context_size=[70, 1], ctc_weight=0.3
                )
            if not torch.isfinite(out["loss"]):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch} step {step}")
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(out["loss"].detach())
            if step % 200 == 0:
                print(
                    f"[epoch {epoch}] step {step} loss={loss_sum / step:.3f} "
                    f"rnnt={float(out['rnnt_loss']):.3f} ctc={float(out['ctc_loss']):.3f} "
                    f"gpu=${gpu_spent():.2f}",
                    flush=True,
                )
        if budget_stop:
            vol.commit()
            break
        metrics = score(f"EPOCH {epoch}")
        history.append(
            {
                "epoch": epoch,
                "steps": step,
                "loss": round(loss_sum / max(1, step), 4),
                "wer_norm": metrics["wer_norm"],
                "cer_norm": metrics["cer_norm"],
            }
        )
        if float(metrics["wer_norm"]) < best_wer:
            best_wer = float(metrics["wer_norm"])
            model.save_pretrained(out_dir / "best")
            model.save_pretrained(out_dir / f"epoch_{epoch:03d}")
            print(f"saved epoch {epoch} wer={best_wer:.2f}", flush=True)
        else:
            stop_reason = "wer"
            print(
                f"stop: epoch {epoch} wer={metrics['wer_norm']:.2f} did not beat {best_wer:.2f}",
                flush=True,
            )
            vol.commit()
            break
        vol.commit()

    report = {
        "repo": CV_REPO,
        "split": "official train, official dev sample",
        "train_clips": len(train_rows),
        "train_hours": round(train_hours, 2),
        "dev_clips": len(dev_clips),
        "params_m": round(n_params / 1e6, 2),
        "before_wer": baseline["wer_norm"],
        "before_cer": baseline["cer_norm"],
        "best_wer": best_wer,
        "history": history,
        "gpu_seconds": round(time.monotonic() - t0, 1),
        "stop_reason": stop_reason,
        "gpu_soft_cap_usd": GPU_SOFT_USD,
    }
    report["estimated_cost_usd"] = round(report["gpu_seconds"] * GPU_USD_PER_S, 2)
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    vol.commit()
    print("TRAINING REPORT:", json.dumps(report, ensure_ascii=False), flush=True)
    return report


@app.function(
    gpu="L40S",
    cpu=8,
    memory=32768,
    timeout=14400,
    retries=0,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def train_more(max_epochs: int = 8, batch_size: int = 16) -> dict:
    """Continue from the 19.71% checkpoint. Same dev clips, plus one-upvote other clips."""
    import torch
    from huggingface_hub import hf_hub_download

    from persian_stt.data.audio import decode_audio_16k, is_valid_utterance
    from persian_stt.data.normalizer import normalize_fa_en
    from persian_stt.data.rizeh_tokenizer import RizehBilingualTokenizer
    from persian_stt.data.sources import transcript_hash
    from persian_stt.models.rizeh_hybrid import RizehHybridFastConformer
    from persian_stt.training.rizeh_trainer import collate_rizeh_batch, evaluate_rizeh_split

    soft_cap = 8.0
    t0 = time.monotonic()

    def gpu_spent() -> float:
        return (time.monotonic() - t0) * GPU_USD_PER_S

    vol.reload()
    start = Path(VOL_MOUNT) / "checkpoints" / "v3_rizeh_cv17" / "best"
    if not (start / "model.safetensors").exists():
        raise FileNotFoundError(f"Missing continuation weights at {start}")

    local = Path("/tmp/cv17")
    local.mkdir(parents=True, exist_ok=True)
    files = {
        "train_tar": "audio/fa/train/fa_train_0.tar",
        "dev_tar": "audio/fa/dev/fa_dev_0.tar",
        "other_tar": "audio/fa/other/fa_other_0.tar",
        "train_tsv": "transcript/fa/train.tsv",
        "dev_tsv": "transcript/fa/dev.tsv",
        "test_tsv": "transcript/fa/test.tsv",
        "other_tsv": "transcript/fa/other.tsv",
        "dur_tsv": "transcript/fa/clip_durations.tsv",
    }
    paths = {}
    for key, name in files.items():
        print(f"fetch {name}", flush=True)
        paths[key] = Path(hf_hub_download(CV_REPO, name, repo_type="dataset", local_dir=str(local)))

    durations = {
        row["clip"]: float(row["duration[ms]"]) / 1000.0 for row in _read_tsv(paths["dur_tsv"])
    }
    dev_speakers = {row["client_id"] for row in _read_tsv(paths["dev_tsv"])}
    test_speakers = {row["client_id"] for row in _read_tsv(paths["test_tsv"])}
    blocked_speakers = dev_speakers | test_speakers

    def rows_for(tsv: Path, *, min_up: int, block_speakers: bool) -> list[dict]:
        kept = []
        for row in _read_tsv(tsv):
            if block_speakers and row.get("client_id") in blocked_speakers:
                continue
            if int(row.get("down_votes") or 0) > 0:
                continue
            if int(row.get("up_votes") or 0) < min_up:
                continue
            dur = durations.get(row["path"], 0.0)
            if not (0.8 <= dur <= 16.0):
                continue
            text = normalize_fa_en(str(row.get("sentence") or ""))
            if not text:
                continue
            kept.append({"path": row["path"], "text": text, "duration_s": dur, "source": tsv.stem})
        return kept

    dev_rows = rows_for(paths["dev_tsv"], min_up=0, block_speakers=False)
    random.Random(42).shuffle(dev_rows)
    dev_rows = dev_rows[:200]
    dev_hashes = {transcript_hash(item["text"]) for item in dev_rows}
    train_rows = [
        item
        for item in rows_for(paths["train_tsv"], min_up=0, block_speakers=False)
        + rows_for(paths["other_tsv"], min_up=1, block_speakers=True)
        if transcript_hash(item["text"]) not in dev_hashes
    ]
    train_hours = sum(item["duration_s"] for item in train_rows) / 3600.0
    other_hours = sum(item["duration_s"] for item in train_rows if item["source"] == "other") / 3600.0
    print(
        f"train_clips={len(train_rows)} train_hours={train_hours:.2f} "
        f"other_hours={other_hours:.2f} dev={len(dev_rows)}",
        flush=True,
    )

    indexes = {
        "train": _tar_index(paths["train_tar"]),
        "dev": _tar_index(paths["dev_tar"]),
        "other": _tar_index(paths["other_tar"]),
    }
    dev_handle, dev_index = indexes["dev"]
    dev_clips = []
    for item in dev_rows:
        member = dev_index.get(item["path"])
        if member is None:
            continue
        wav = decode_audio_16k(_read_member(dev_handle, member))
        dev_clips.append({"wav_16k": wav, "text": item["text"]})
    if len(dev_clips) < 50:
        raise RuntimeError(f"Only decoded {len(dev_clips)} dev clips")

    model = RizehHybridFastConformer.from_pretrained(start, device="cuda")
    tok = model.tokenizer
    assert isinstance(tok, RizehBilingualTokenizer)
    print(f"resumed params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)
    print(f"budget gpu_soft=${soft_cap:.2f} rate=${GPU_USD_PER_S * 3600:.2f}/h lr=5e-6", flush=True)

    out_dir = Path(VOL_MOUNT) / "checkpoints" / "v3_rizeh_cv17_more"
    out_dir.mkdir(parents=True, exist_ok=True)

    def score(tag: str) -> dict:
        metrics = evaluate_rizeh_split(model, dev_clips, att_context_size=[70, 1])
        print(
            f"{tag} wer={metrics['wer_norm']:.2f} cer={metrics['cer_norm']:.2f} n={metrics['n']}",
            flush=True,
        )
        for clip in dev_clips[:5]:
            hyp = model.decode_greedy(
                clip["wav_16k"].unsqueeze(0).cuda(),
                torch.tensor([clip["wav_16k"].numel()], device="cuda"),
                att_context_size=[70, 1],
            )[0]
            print(f"{tag} REF: {clip['text'][:80]}", flush=True)
            print(f"{tag} HYP: {hyp[:80]}", flush=True)
        return metrics

    baseline = score("BEFORE")
    if not 18.0 <= float(baseline["wer_norm"]) <= 22.0:
        raise RuntimeError(
            f"Dev score {baseline['wer_norm']} is not the saved 19.71 run; leaving that checkpoint untouched"
        )
    best_wer = float(baseline["wer_norm"])
    model.save_pretrained(out_dir / "best")
    vol.commit()
    history = [{"epoch": 0, "wer_norm": baseline["wer_norm"], "cer_norm": baseline["cer_norm"]}]
    stop_reason = "completed"

    def batches(epoch: int):
        order = list(range(len(train_rows)))
        random.Random(2000 + epoch).shuffle(order)
        incoming: queue.Queue = queue.Queue()
        for idx in order:
            incoming.put(train_rows[idx])
        outgoing: queue.Queue = queue.Queue(maxsize=48)

        def worker() -> None:
            while True:
                row = incoming.get()
                if row is None:
                    outgoing.put(None)
                    return
                try:
                    source = "other" if row["source"] == "other" else "train"
                    handle, index = indexes[source]
                    member = index.get(row["path"])
                    if member is None:
                        continue
                    wav = decode_audio_16k(_read_member(handle, member))
                    if is_valid_utterance(wav, row["text"], min_sec=0.8, max_sec=16.0):
                        outgoing.put({"wav_16k": wav, "text": row["text"]})
                except (OSError, RuntimeError, ValueError, KeyError) as exc:
                    print(f"Skipping unreadable CV clip {row.get('path')}: {exc}", flush=True)
                    continue

        for _ in range(4):
            incoming.put(None)
            threading.Thread(target=worker, daemon=True).start()
        batch: list[dict] = []
        finished = 0
        while finished < 4:
            item = outgoing.get()
            if item is None:
                finished += 1
                continue
            batch.append(item)
            if len(batch) == batch_size:
                yield collate_rizeh_batch(batch, tok)
                batch = []
        if len(batch) >= 4:
            yield collate_rizeh_batch(batch, tok)

    budget_stop = False
    for epoch in range(1, max_epochs + 1):
        if gpu_spent() + 1.5 > soft_cap:
            stop_reason = "budget"
            print(f"stop: gpu=${gpu_spent():.2f} under the ${soft_cap:.0f} cap", flush=True)
            break
        if best_wer <= 10.0:
            stop_reason = "target"
            print(f"stop: wer={best_wer:.2f} reached 10", flush=True)
            break
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-6, weight_decay=0.01)
        step = 0
        loss_sum = 0.0
        for batch in batches(epoch):
            if gpu_spent() >= soft_cap:
                budget_stop = True
                stop_reason = "budget"
                print(f"stop: gpu=${gpu_spent():.2f} reached ${soft_cap:.0f}", flush=True)
                break
            step += 1
            batch = {key: value.cuda(non_blocking=True) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model.compute_loss(batch, augment=True, att_context_size=[70, 1], ctc_weight=0.3)
            if not torch.isfinite(out["loss"]):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch} step {step}")
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(out["loss"].detach())
            if step % 200 == 0:
                print(
                    f"[epoch {epoch}] step {step} loss={loss_sum / step:.3f} gpu=${gpu_spent():.2f}",
                    flush=True,
                )
        if budget_stop:
            vol.commit()
            break
        metrics = score(f"EPOCH {epoch}")
        history.append(
            {
                "epoch": epoch,
                "steps": step,
                "loss": round(loss_sum / max(1, step), 4),
                "wer_norm": metrics["wer_norm"],
                "cer_norm": metrics["cer_norm"],
            }
        )
        if float(metrics["wer_norm"]) < best_wer:
            best_wer = float(metrics["wer_norm"])
            model.save_pretrained(out_dir / "best")
            model.save_pretrained(out_dir / f"epoch_{epoch:03d}")
            print(f"saved epoch {epoch} wer={best_wer:.2f}", flush=True)
        else:
            stop_reason = "wer"
            print(f"stop: epoch {epoch} wer={metrics['wer_norm']:.2f} did not beat {best_wer:.2f}", flush=True)
            vol.commit()
            break
        vol.commit()

    report = {
        "start": "checkpoints/v3_rizeh_cv17/best",
        "train_clips": len(train_rows),
        "train_hours": round(train_hours, 2),
        "other_hours": round(other_hours, 2),
        "dev_clips": len(dev_clips),
        "before_wer": baseline["wer_norm"],
        "before_cer": baseline["cer_norm"],
        "best_wer": best_wer,
        "target_wer": 10.0,
        "history": history,
        "gpu_seconds": round(time.monotonic() - t0, 1),
        "stop_reason": stop_reason,
        "gpu_soft_cap_usd": soft_cap,
        "lr": 5e-6,
    }
    report["estimated_cost_usd"] = round(report["gpu_seconds"] * GPU_USD_PER_S, 2)
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    vol.commit()
    print("TRAINING REPORT:", json.dumps(report, ensure_ascii=False), flush=True)
    return report


@app.local_entrypoint()
def run_more(max_epochs: int = 8, batch_size: int = 16) -> None:
    """Continue the Rizeh fine-tune and copy the best new checkpoint."""
    report = train_more.remote(max_epochs=max_epochs, batch_size=batch_size)
    dest = ROOT / "checkpoints" / "v3_rizeh_cv17_more" / "best"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("model.safetensors", "arch_spec.yaml", "tokenizer.model"):
        data = b"".join(vol.read_file(f"checkpoints/v3_rizeh_cv17_more/best/{name}"))
        (dest / name).write_bytes(data)
    report_path = ROOT / "experiments" / "v3_rizeh_cv17_more_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved best checkpoint -> {dest}", flush=True)
    print(f"Saved report -> {report_path}", flush=True)


@app.local_entrypoint()
def run(max_epochs: int = 3, batch_size: int = 16) -> None:
    """Fine-tune and copy the best checkpoint locally."""
    report = train.remote(max_epochs=max_epochs, batch_size=batch_size)
    dest = ROOT / "checkpoints" / "v3_rizeh_cv17" / "best"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("model.safetensors", "arch_spec.yaml", "tokenizer.model"):
        data = b"".join(vol.read_file(f"checkpoints/v3_rizeh_cv17/best/{name}"))
        (dest / name).write_bytes(data)
    report_path = ROOT / "experiments" / "v3_rizeh_cv17_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved best checkpoint -> {dest}", flush=True)
    print(f"Saved report -> {report_path}", flush=True)
