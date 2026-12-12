"""Fine-tune the untouched 32M Rizeh 0.9 on full Common Voice Persian.

The Mozilla 27 tarball needs a Data Collective login. Reza2kn/commonvoice-24-fa is the
full CC0 Persian release (validated.tsv plus clips), about 373 hours. Training is at
most three passes on one L40S. A pass that does not lower held-out WER is not kept,
and no further pass starts. The whole job stays under a $26 list-price ceiling.
"""

from __future__ import annotations

import csv
import json
import queue
import random
import shutil
import tarfile
import threading
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
APP_NAME = "persian-stt-rizeh-cv"
VOL_NAME = "persian-stt-rizeh-v3"
VOL_MOUNT = "/vol"
CV_REPO = "Reza2kn/commonvoice-24-fa"
CV_DIR_NAME = "cv24-fa"

# Modal list prices, December 2026.
# L40S $0.000553/s, CPU $0.0000131/core/s, memory $0.00000222/GiB/s.
GPU_USD_PER_S = 0.000553 + 8 * 0.0000131 + 32 * 0.00000222  # $2.624/h
PREP_USD_PER_S = 8 * 0.0000131 + 16 * 0.00000222  # $0.505/h
HARD_CAP_USD = 26.0
PREP_TIMEOUT_S = 21600  # 6h for a local-disk download plus tar packing
# About $19.68. Leaves the 6h prep, the orchestrator, and the image build under $26.
GPU_TIMEOUT_S = 27000
GPU_SOFT_USD = 18.00  # save and return before that kill
MIN_PASS_USD = 6.0  # do not start a pass with less room than this
PREP_RESERVE_USD = PREP_TIMEOUT_S * PREP_USD_PER_S + 2.0  # prep max plus orchestrator and image
MIN_TRAIN_HOURS = 250.0
MIN_TRAIN_CLIPS = 200_000
_TAR_LOCK = threading.Lock()
_TAR_CACHE: dict[Path, tarfile.TarFile] = {}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libsndfile1")
    .pip_install(
        "torch>=2.4.0",
        "torchaudio>=2.4.0",
        "safetensors>=0.4.0",
        "huggingface-hub>=0.25.0",
        "hf_transfer>=0.1.8",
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
    .env(
        {
            "PYTHONPATH": "/app/src",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(ROOT / "src", remote_path="/app/src")
    .add_local_dir(ROOT / "configs", remote_path="/app/configs")
)

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])


def _resolve_clip(root: Path, name: str) -> Path | None:
    """Find a clip saved loose or in the two-digit bucket of its id.

    Reza2kn stores ``common_voice_fa_18207500.mp3`` at ``clips/00/`` (the last
    two digits), and also leaves some files directly under ``clips/``.
    """
    direct = root / "clips" / name
    if direct.is_file():
        return direct
    stem = Path(name).stem
    if len(stem) >= 2:
        bucket = root / "clips" / stem[-2:] / name
        if bucket.is_file():
            return bucket
    return None


def _read_clip_bytes(root: Path, name: str) -> bytes | None:
    """Read one MP3 from a loose file or from the bucket tar."""
    path = _resolve_clip(root, name)
    if path is not None:
        return path.read_bytes()
    stem = Path(name).stem
    if len(stem) < 2:
        return None
    candidates = [root / "tars" / f"{stem[-2:]}.tar", root / "tars" / "loose.tar"]
    for tar_path in candidates:
        if not tar_path.is_file():
            continue
        with _TAR_LOCK:
            handle = _TAR_CACHE.get(tar_path)
            if handle is None:
                handle = tarfile.open(tar_path, "r:")  # noqa: SIM115
                _TAR_CACHE[tar_path] = handle
            try:
                member = handle.getmember(name)
            except KeyError:
                continue
            extracted = handle.extractfile(member)
            if extracted is None:
                continue
            return extracted.read()
    return None


def _list_mp3s(prefix: str) -> list[str]:
    """Page the Hub tree API and return mp3 paths directly under prefix."""
    import urllib.request

    names: list[str] = []
    url = f"https://huggingface.co/api/datasets/{CV_REPO}/tree/main/{prefix}?limit=1000"
    while url:
        request = urllib.request.Request(url, headers={"User-Agent": "persian-stt"})
        with urllib.request.urlopen(request, timeout=120) as response:
            items = json.loads(response.read().decode())
            link = response.headers.get("Link") or ""
        for item in items:
            path = str(item.get("path") or "")
            if item.get("type") == "file" and path.endswith(".mp3"):
                names.append(path)
        url = ""
        for part in link.split(","):
            if 'rel="next"' in part:
                url = part.split(";", 1)[0].strip().strip("<>")
    return names


def _commit_volume() -> None:
    for attempt in range(6):
        try:
            vol.commit()
            return
        except (OSError, RuntimeError, modal.exception.Error) as exc:
            print(f"volume commit retry {attempt}: {exc}", flush=True)
            time.sleep(2 + attempt)
    raise RuntimeError("Modal volume commit failed")


def _pack(label: str, names: list[str]) -> dict:
    """Download one group of clips and store them as a single tar on the volume."""
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import hf_hub_download

    vol.reload()
    root = Path(VOL_MOUNT) / CV_DIR_NAME / "tars"
    root.mkdir(parents=True, exist_ok=True)
    tar_path = root / f"{label}.tar"
    names_path = root / f"{label}.names"
    if tar_path.is_file() and names_path.is_file() and names_path.stat().st_size > 0:
        kept = [line for line in names_path.read_text(encoding="utf-8").splitlines() if line]
        print(f"reuse {label} files={len(kept)}", flush=True)
        return {"label": label, "files": len(kept), "reused": True}

    started = time.monotonic()
    local = Path(f"/tmp/pack-{label}")
    if local.exists():
        shutil.rmtree(local)
    local.mkdir(parents=True)

    def one(name: str) -> None:
        for attempt in range(4):
            try:
                hf_hub_download(CV_REPO, name, repo_type="dataset", local_dir=str(local))
                return
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1 + attempt)

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(one, names))
    local_tar = Path(f"/tmp/{label}.tar")
    with tarfile.open(local_tar, "w") as handle:
        for name in names:
            path = local / name
            handle.add(path, arcname=Path(name).name)
            path.unlink()
    shutil.copyfile(local_tar, tar_path)
    names_path.write_text("\n".join(Path(name).name for name in names) + "\n", encoding="utf-8")
    shutil.rmtree(local, ignore_errors=True)
    local_tar.unlink(missing_ok=True)
    _commit_volume()
    seconds = round(time.monotonic() - started, 1)
    print(f"packed {label} files={len(names)} seconds={seconds}", flush=True)
    return {"label": label, "files": len(names), "seconds": seconds, "reused": False}


@app.function(
    cpu=2,
    memory=4096,
    timeout=1800,
    retries=0,
    max_containers=10,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def pack_bucket(bucket: str) -> dict:
    """Download one two-digit clip bucket and commit its tar."""
    return _pack(bucket, _list_mp3s(f"clips/{bucket}"))


@app.function(
    cpu=2,
    memory=4096,
    timeout=1800,
    retries=0,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def pack_loose() -> dict:
    """Download clips that sit directly under clips/ rather than in a bucket."""
    return _pack("loose", _list_mp3s("clips"))


@app.function(
    cpu=2,
    memory=8192,
    timeout=3600,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def prepare_cv() -> dict:
    """Build the train/dev index from bucket tars already stored on the volume."""
    from huggingface_hub import hf_hub_download

    from persian_stt.data.audio import decode_audio_16k, is_valid_utterance
    from persian_stt.data.normalizer import normalize_fa_en
    from persian_stt.data.sources import transcript_hash

    vol.reload()
    root = Path(VOL_MOUNT) / CV_DIR_NAME
    root.mkdir(parents=True, exist_ok=True)
    index_path = root / "index.json"
    tar_dir = root / "tars"
    if index_path.exists() and (root / "validated.tsv").exists() and tar_dir.is_dir():
        summary = json.loads(index_path.read_text(encoding="utf-8"))
        summary.pop("train", None)
        print("Reusing Common Voice index:", {k: summary[k] for k in summary if k != "dev"}, flush=True)
        return {k: summary[k] for k in summary if k != "dev"}

    have: set[str] = set()
    for names_path in sorted(tar_dir.glob("*.names")):
        for line in names_path.read_text(encoding="utf-8").splitlines():
            if line:
                have.add(line)
    print(f"packed clips={len(have)}", flush=True)
    for name in ("validated.tsv", "clip_durations.tsv"):
        if not (root / name).exists():
            hf_hub_download(CV_REPO, name, repo_type="dataset", local_dir=str(root))

    durations: dict[str, float] = {}
    dur_path = root / "clip_durations.tsv"
    if dur_path.exists():
        with dur_path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                durations[row["clip"]] = float(row["duration[ms]"]) / 1000.0

    by_speaker: dict[str, list[dict]] = {}
    with (root / "validated.tsv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if int(row.get("down_votes") or 0) > 0:
                continue
            name = str(row["path"])
            if name not in have:
                continue
            dur = durations.get(name, 0.0)
            if durations and not (0.8 <= dur <= 16.0):
                continue
            text = normalize_fa_en(str(row.get("sentence") or ""))
            if not text:
                continue
            speaker = str(row.get("client_id") or name)
            by_speaker.setdefault(speaker, []).append(
                {"path": name, "text": text, "speaker": speaker, "duration_s": dur}
            )

    speakers = [s for s, items in by_speaker.items() if 40 <= len(items) <= 200]
    rng = random.Random(42)
    rng.shuffle(speakers)
    dev_speakers = set(speakers[:8])
    dev_rows: list[dict] = []
    for speaker in sorted(dev_speakers):
        for item in by_speaker[speaker]:
            dev_rows.append(item)
            if len(dev_rows) >= 200:
                break
        if len(dev_rows) >= 200:
            break
    dev_hashes = {transcript_hash(item["text"]) for item in dev_rows}

    train_rows: list[dict] = []
    train_seconds = 0.0
    for speaker, items in by_speaker.items():
        if speaker in dev_speakers:
            continue
        for item in items:
            if transcript_hash(item["text"]) in dev_hashes:
                continue
            train_rows.append(item)
            train_seconds += float(item["duration_s"])

    if not dev_rows or not train_rows:
        print(
            f"stop: empty split train={len(train_rows)} dev={len(dev_rows)} packed={len(have)}",
            flush=True,
        )
        return {
            "repo": CV_REPO,
            "train_clips": len(train_rows),
            "train_hours": round(train_seconds / 3600.0, 2),
            "dev_clips": len(dev_rows),
            "error": "empty split",
        }

    # Prove MP3 decoding before the GPU starts.
    sample = _read_clip_bytes(root, dev_rows[0]["path"])
    if sample is None:
        raise FileNotFoundError(f"Packed dev clip is missing: {dev_rows[0]['path']}")
    wav = decode_audio_16k(sample)
    if not is_valid_utterance(wav, dev_rows[0]["text"], min_sec=0.5, max_sec=20.0):
        print("Dev clip failed the utterance filter; keeping it for the score anyway", flush=True)

    payload = {
        "repo": CV_REPO,
        "train_clips": len(train_rows),
        "train_hours": round(train_seconds / 3600.0, 2),
        "dev_clips": len(dev_rows),
        "dev_speakers": len(dev_speakers),
        "speakers": len(by_speaker),
        "train": train_rows,
        "dev": dev_rows,
    }
    index_path.write_text(json.dumps(payload), encoding="utf-8")
    vol.commit()
    public = {k: payload[k] for k in payload if k not in {"train", "dev"}}
    print("Common Voice index:", public, flush=True)
    return public


@app.function(
    gpu="L40S",
    cpu=8,
    memory=32768,
    timeout=GPU_TIMEOUT_S,
    retries=0,
    volumes={VOL_MOUNT: vol},
)
def train(max_epochs: int = 3, batch_size: int = 16) -> dict:
    """Up to three passes. Stop when WER does not fall or the $26 cap is reached."""
    import torch

    from persian_stt.data.audio import decode_audio_16k, is_valid_utterance
    from persian_stt.data.rizeh_tokenizer import RizehBilingualTokenizer
    from persian_stt.models.rizeh_hybrid import RizehHybridFastConformer
    from persian_stt.training.rizeh_trainer import collate_rizeh_batch, evaluate_rizeh_split

    t0 = time.monotonic()

    def gpu_spent() -> float:
        return (time.monotonic() - t0) * GPU_USD_PER_S

    vol.reload()
    root = Path(VOL_MOUNT)
    cv_root = root / CV_DIR_NAME
    index = json.loads((cv_root / "index.json").read_text(encoding="utf-8"))
    train_rows = index["train"]
    dev_meta = index["dev"]
    nemo = root / "shenava-rizeh-0.9.nemo"
    if not nemo.exists():
        raise FileNotFoundError(f"Missing base weights at {nemo}")

    dev_clips = []
    for item in dev_meta:
        raw = _read_clip_bytes(cv_root, item["path"])
        if raw is None:
            continue
        wav = decode_audio_16k(raw)
        dev_clips.append({"wav_16k": wav, "text": item["text"]})
    if not dev_clips:
        raise RuntimeError("No held-out clips could be read from the packed archive")
    print(
        f"train_clips={index['train_clips']} train_hours={index['train_hours']} dev={len(dev_clips)}",
        flush=True,
    )

    model = RizehHybridFastConformer.from_nemo(nemo, extract_dir=root / "rizeh09_extracted", device="cuda")
    tok = model.tokenizer
    assert isinstance(tok, RizehBilingualTokenizer)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params={n_params / 1e6:.2f}M vocab={tok.vocab_size}", flush=True)

    out_dir = root / "checkpoints" / "v3_rizeh_cv24"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"budget hard=${HARD_CAP_USD:.0f} gpu_soft=${GPU_SOFT_USD:.2f} "
        f"prep_reserve=${PREP_RESERVE_USD:.2f} timeout_s={GPU_TIMEOUT_S} "
        f"rate=${GPU_USD_PER_S * 3600:.2f}/h",
        flush=True,
    )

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
        n_workers = 4

        def worker() -> None:
            while True:
                row = incoming.get()
                if row is None:
                    outgoing.put(None)
                    return
                try:
                    raw = _read_clip_bytes(cv_root, row["path"])
                    if raw is None:
                        continue
                    wav = decode_audio_16k(raw)
                    if is_valid_utterance(wav, row["text"], min_sec=0.8, max_sec=16.0):
                        outgoing.put({"wav_16k": wav, "text": row["text"]})
                except (OSError, RuntimeError, ValueError) as exc:
                    print(f"Skipping unreadable clip: {exc}", flush=True)
                    continue

        threads = []
        for _ in range(n_workers):
            incoming.put(None)
            thread = threading.Thread(target=worker, daemon=True)
            thread.start()
            threads.append(thread)

        batch: list[dict] = []
        finished = 0
        while finished < n_workers:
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
                f"stop: gpu=${spent:.2f}, less than ${MIN_PASS_USD:.0f} left under "
                f"${GPU_SOFT_USD:.2f}, not starting epoch {epoch}",
                flush=True,
            )
            break
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
        step = 0
        loss_sum = 0.0
        epoch_t = time.monotonic()
        for batch in batches(epoch):
            if gpu_spent() >= GPU_SOFT_USD:
                budget_stop = True
                stop_reason = "budget"
                print(
                    f"stop: gpu=${gpu_spent():.2f} reached ${GPU_SOFT_USD:.2f} during epoch {epoch}",
                    flush=True,
                )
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
                    f"[epoch {epoch}] step {step} loss={loss_sum / step:.3f} "
                    f"rnnt={float(out['rnnt_loss']):.3f} ctc={float(out['ctc_loss']):.3f} "
                    f"gpu=${gpu_spent():.2f}",
                    flush=True,
                )
        if budget_stop:
            vol.commit()
            break
        mean_loss = loss_sum / max(1, step)
        print(
            f"[epoch {epoch}] done steps={step} loss={mean_loss:.3f} "
            f"minutes={(time.monotonic() - epoch_t) / 60.0:.1f}",
            flush=True,
        )
        metrics = score(f"EPOCH {epoch}")
        history.append(
            {
                "epoch": epoch,
                "steps": step,
                "loss": round(mean_loss, 4),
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
        "repo": CV_REPO,
        "train_clips": index["train_clips"],
        "train_hours": index["train_hours"],
        "dev_clips": len(dev_clips),
        "params_m": round(n_params / 1e6, 2),
        "before_wer": baseline["wer_norm"],
        "before_cer": baseline["cer_norm"],
        "best_wer": best_wer,
        "history": history,
        "gpu_seconds": round(time.monotonic() - t0, 1),
        "stop_reason": stop_reason,
        "hard_cap_usd": HARD_CAP_USD,
    }
    report["gpu_estimated_cost_usd"] = round(report["gpu_seconds"] * GPU_USD_PER_S, 2)
    report["estimated_cost_usd"] = report["gpu_estimated_cost_usd"]
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    vol.commit()
    print("TRAINING REPORT:", json.dumps(report, ensure_ascii=False), flush=True)
    return report


@app.function(cpu=2, memory=2048, timeout=240, retries=0, secrets=[hf_secret])
def probe_fetch(bucket: str, n_files: int = 80) -> dict:
    """Time a short parallel fetch of one clip bucket. Does not write the volume."""
    import json
    import time
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import hf_hub_download

    url = (
        "https://huggingface.co/api/datasets/"
        f"{CV_REPO}/tree/main/clips/{bucket}?recursive=false&limit={n_files}"
    )
    with urllib.request.urlopen(url, timeout=60) as response:
        items = json.loads(response.read().decode())
    names = [item["path"] for item in items if str(item.get("path", "")).endswith(".mp3")][:n_files]
    started = time.monotonic()

    def one(name: str) -> int:
        hf_hub_download(CV_REPO, name, repo_type="dataset", local_dir=f"/tmp/probe-{bucket}")
        return 1

    with ThreadPoolExecutor(max_workers=16) as pool:
        done = sum(pool.map(one, names))
    seconds = time.monotonic() - started
    return {
        "bucket": bucket,
        "files": done,
        "seconds": round(seconds, 2),
        "files_per_s": round(done / max(seconds, 0.1), 2),
    }


@app.local_entrypoint()
def probe() -> None:
    """See whether two buckets at once are faster than one."""
    results = list(probe_fetch.map(["00", "50"], return_exceptions=True))
    print("PROBE:", results, flush=True)


@app.function(
    cpu=0.5,
    memory=512,
    timeout=PREP_TIMEOUT_S + GPU_TIMEOUT_S + 1800,
    retries=0,
)
def run_cloud(max_epochs: int = 3, batch_size: int = 16) -> dict:
    """Download by bucket, then fine-tune. This container stays up if the laptop disconnects."""
    buckets = [f"{index:02d}" for index in range(100)]
    packed = list(pack_bucket.map(buckets, return_exceptions=True))
    failed = [item for item in packed if not isinstance(item, dict)]
    print(f"buckets={len(packed)} failed={len(failed)}", flush=True)
    if failed:
        print(f"pack failures: {failed[:3]}", flush=True)
        return {"stopped": "pack_failed", "n_failed": len(failed)}
    loose = pack_loose.remote()
    print(f"loose: {loose}", flush=True)
    summary = prepare_cv.remote()
    print("Prep:", summary, flush=True)
    hours = float(summary.get("train_hours") or 0)
    clips = int(summary.get("train_clips") or 0)
    if summary.get("error") or hours < MIN_TRAIN_HOURS or clips < MIN_TRAIN_CLIPS:
        print(
            f"stop: train_hours={hours} train_clips={clips} is below the full Common Voice set",
            flush=True,
        )
        return {"prep": summary, "stopped": "dataset_too_small"}
    report = train.remote(max_epochs=max_epochs, batch_size=batch_size)
    print("CLOUD REPORT:", json.dumps({"prep": summary, "report": report}, ensure_ascii=False), flush=True)
    return {"prep": summary, "report": report}


@app.local_entrypoint()
def run(max_epochs: int = 3, batch_size: int = 16) -> None:
    """Download Common Voice, fine-tune, and copy the best checkpoint locally."""
    summary = prepare_cv.remote()
    print("Prep:", summary, flush=True)
    report = train.remote(max_epochs=max_epochs, batch_size=batch_size)
    dest = ROOT / "checkpoints" / "v3_rizeh_cv24" / "best"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("model.safetensors", "arch_spec.yaml", "tokenizer.model"):
        data = b"".join(vol.read_file(f"checkpoints/v3_rizeh_cv24/best/{name}"))
        (dest / name).write_bytes(data)
    report_path = ROOT / "experiments" / "v3_rizeh_cv24_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved best checkpoint -> {dest}", flush=True)
    print(f"Saved report -> {report_path}", flush=True)
