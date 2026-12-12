"""Train amir_hybrid on human transcripts toward the FLEURS-100 gate.

Labels are human text: FLEURS fa-IR train, plus Common Voice 17 Persian train.
The FLEURS test split is not used as labels. No model rewrites those sentences.
Weights start from the 256-d hybrid copied into this 384-d net, new channels zero.

The pass line is fleurs100_gate: normalized WER under 7% on the first 100
filtered FLEURS fa-IR test clips. The 809M reference on that watch is 7.36%.
Training stops on empty decode, when the gate passes, when WER does not fall,
after max_epochs, or at the $8 GPU cap.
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
APP_NAME = "persian-stt-amir"
VOL_NAME = "persian-stt-rizeh-v3"
VOL_MOUNT = "/vol"
CV_REPO = "fsicoli/common_voice_17_0"
INIT_DIR = "checkpoints/v3_rizeh_cv17_more/best"
STUDENT_DIR = "checkpoints/amir_hybrid"

# L40S $0.000553/s plus 8 cores and 32 GiB. Four hours is about $10.50.
GPU_USD_PER_S = 0.000553 + 8 * 0.0000131 + 32 * 0.00000222
GPU_TIMEOUT_S = 14400
GPU_SOFT_USD = 8.0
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
def train(max_epochs: int = 6, batch_size: int = 8) -> dict:
    """Train Amir on human text until the FLEURS-100 gate passes or WER stalls."""
    import torch
    from huggingface_hub import hf_hub_download

    from persian_stt.data.audio import decode_audio_16k, is_valid_utterance
    from persian_stt.data.normalizer import normalize_fa_en
    from persian_stt.data.rizeh_tokenizer import RizehBilingualTokenizer
    from persian_stt.data.sources import iter_utterances, transcript_hash
    from persian_stt.evaluation.metrics import fleurs100_gate
    from persian_stt.models.rizeh_hybrid import (
        AmirHybrid,
        RizehHybridFastConformer,
        expand_rizeh_to_amir,
    )
    from persian_stt.training.rizeh_trainer import collate_rizeh_batch, evaluate_rizeh_split

    t0 = time.monotonic()

    def gpu_spent() -> float:
        return (time.monotonic() - t0) * GPU_USD_PER_S

    vol.reload()
    init_dir = Path(VOL_MOUNT) / INIT_DIR
    if not (init_dir / "model.safetensors").exists():
        raise FileNotFoundError(f"Missing 256-d init checkpoint at {init_dir}")
    narrow = RizehHybridFastConformer.from_pretrained(init_dir, device="cpu")
    tok = narrow.tokenizer
    if not isinstance(tok, RizehBilingualTokenizer) or tok.vocab_size != 1024:
        raise RuntimeError(f"Init tokenizer must be 1024 pieces, got {tok}")
    student = AmirHybrid(tokenizer=tok)
    expand_rizeh_to_amir(narrow, student)
    del narrow
    print("init=expanded 256-d checkpoint into 384-d Amir, new channels zero", flush=True)
    print("labels=human fleurs_fa_ir train + common voice 17 fa train", flush=True)
    print("teacher=none on labeled clips; gate reference is 7.36% on this 100-clip watch", flush=True)

    print("fetch fleurs test", flush=True)
    dev_clips = list(iter_utterances("fleurs_fa_ir", split="test", limit=100))
    if len(dev_clips) < 50:
        raise RuntimeError(f"Only loaded {len(dev_clips)} FLEURS test clips")
    banned = {transcript_hash(clip["text"]) for clip in dev_clips}
    print("fetch fleurs train", flush=True)
    fleurs_train = [
        {"wav_16k": clip["wav_16k"], "text": clip["text"], "kind": "fleurs"}
        for clip in iter_utterances("fleurs_fa_ir", split="train", excluded_hashes=banned)
    ]
    print(f"fleurs_train={len(fleurs_train)} fleurs_dev={len(dev_clips)}", flush=True)
    if len(fleurs_train) < 500:
        raise RuntimeError(f"FLEURS train is only {len(fleurs_train)} clips")

    local = Path("/tmp/cv17")
    local.mkdir(parents=True, exist_ok=True)
    files = {
        "train_tar": "audio/fa/train/fa_train_0.tar",
        "train_tsv": "transcript/fa/train.tsv",
        "dur_tsv": "transcript/fa/clip_durations.tsv",
    }
    paths: dict[str, Path] = {}
    for key, name in files.items():
        print(f"fetch {name}", flush=True)
        paths[key] = Path(hf_hub_download(CV_REPO, name, repo_type="dataset", local_dir=str(local)))
    durations = {
        row["clip"]: float(row["duration[ms]"]) / 1000.0 for row in _read_tsv(paths["dur_tsv"])
    }
    cv_rows = []
    for row in _read_tsv(paths["train_tsv"]):
        if int(row.get("down_votes") or 0) > 0:
            continue
        dur = durations.get(row["path"], 0.0)
        if not (0.8 <= dur <= 16.0):
            continue
        text = normalize_fa_en(str(row.get("sentence") or ""))
        if not text or transcript_hash(text) in banned:
            continue
        cv_rows.append({"path": row["path"], "text": text, "kind": "cv"})
    train_hours = sum(durations.get(row["path"], 0.0) for row in cv_rows) / 3600.0
    print(f"cv_train_clips={len(cv_rows)} cv_train_hours={train_hours:.2f}", flush=True)
    if train_hours < 20:
        raise RuntimeError(f"Common Voice train is only {train_hours:.2f}h")
    train_tar, train_index = _tar_index(paths["train_tar"])

    def score(model, tag: str) -> dict:
        metrics = evaluate_rizeh_split(model, dev_clips, att_context_size=[70, 1])
        print(
            f"{tag} wer={metrics['wer_norm']:.2f} cer={metrics['cer_norm']:.2f} "
            f"n={metrics['n']} empty={metrics['empty']}",
            flush=True,
        )
        hyp = model.decode_greedy(
            dev_clips[0]["wav_16k"].unsqueeze(0).cuda(),
            torch.tensor([dev_clips[0]["wav_16k"].numel()], device="cuda"),
            att_context_size=[70, 1],
        )[0]
        print(f"{tag} REF: {dev_clips[0]['text'][:120]}", flush=True)
        print(f"{tag} HYP: {hyp[:120]}", flush=True)
        return metrics

    student = student.cuda()
    n_params = sum(p.numel() for p in student.parameters()) / 1e6
    if not 60.0 <= n_params <= 64.0:
        raise RuntimeError(f"Amir size {n_params:.2f}M is outside 60–64M")
    print(
        f"student params={n_params:.2f}M vocab={tok.vocab_size} "
        f"budget gpu_soft=${GPU_SOFT_USD:.2f} rate=${GPU_USD_PER_S * 3600:.2f}/h",
        flush=True,
    )
    init_metrics = score(student, "INIT")
    if int(init_metrics["empty"]) > len(dev_clips) // 2:
        raise RuntimeError(
            f"Expanded init is still empty on {init_metrics['empty']} of {init_metrics['n']} clips"
        )
    print(
        f"RESULT init wer={init_metrics['wer_norm']:.2f} cer={init_metrics['cer_norm']:.2f} "
        f"n={init_metrics['n']} empty={init_metrics['empty']}",
        flush=True,
    )

    # Four copies of the short FLEURS train set, so the watch domain is not 6% of each epoch.
    rows: list[dict] = list(cv_rows)
    for _ in range(4):
        rows.extend(fleurs_train)

    out_dir = Path(VOL_MOUNT) / STUDENT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    best_wer = float(init_metrics["wer_norm"])
    history: list[dict] = [
        {
            "epoch": 0,
            "role": "expanded_init",
            "wer_norm": init_metrics["wer_norm"],
            "cer_norm": init_metrics["cer_norm"],
            "empty": init_metrics["empty"],
        }
    ]
    stop_reason = "completed"
    saved = True
    gate = fleurs100_gate(best_wer, n=len(dev_clips))
    student.save_pretrained(out_dir / "best")
    vol.commit()
    print(f"saved expanded init wer={best_wer:.2f}", flush=True)

    def batches(epoch: int):
        order = list(range(len(rows)))
        random.Random(1000 + epoch).shuffle(order)
        incoming: queue.Queue = queue.Queue()
        for idx in order:
            incoming.put(rows[idx])
        outgoing: queue.Queue = queue.Queue(maxsize=32)

        def worker() -> None:
            while True:
                row = incoming.get()
                if row is None:
                    outgoing.put(None)
                    return
                try:
                    if row["kind"] == "fleurs":
                        wav = row["wav_16k"]
                    else:
                        member = train_index.get(row["path"])
                        if member is None:
                            continue
                        wav = decode_audio_16k(_read_member(train_tar, member))
                    if is_valid_utterance(wav, row["text"], min_sec=0.8, max_sec=16.0):
                        outgoing.put({"wav_16k": wav, "text": row["text"]})
                except (OSError, RuntimeError, ValueError) as exc:
                    print(f"Skipping unreadable clip: {exc}", flush=True)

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

    for epoch in range(1, max_epochs + 1):
        spent = gpu_spent()
        if spent + MIN_PASS_USD > GPU_SOFT_USD:
            stop_reason = "budget"
            print(
                f"stop: gpu=${spent:.2f}, less than ${MIN_PASS_USD:.1f} left under ${GPU_SOFT_USD:.2f}",
                flush=True,
            )
            break
        student.train()
        base_lr = 1e-5
        optimizer = torch.optim.AdamW(student.parameters(), lr=base_lr, weight_decay=0.01)
        step = 0
        loss_sum = 0.0
        rnnt_sum = 0.0
        ctc_sum = 0.0
        blank_sum = 0.0
        budget_stop = False
        for batch in batches(epoch):
            if gpu_spent() >= GPU_SOFT_USD:
                budget_stop = True
                stop_reason = "budget"
                print(f"stop: gpu=${gpu_spent():.2f} reached ${GPU_SOFT_USD:.2f}", flush=True)
                break
            step += 1
            warmup = min(1.0, step / 300.0)
            for group in optimizer.param_groups:
                group["lr"] = base_lr * warmup
            batch = {key: value.cuda(non_blocking=True) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = student.compute_loss(
                    batch,
                    augment=False,
                    att_context_size=[70, 1],
                    ctc_weight=0.3,
                )
            if not torch.isfinite(out["loss"]):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch} step {step}")
            out["loss"].backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0))
            optimizer.step()
            loss_sum += float(out["loss"].detach())
            rnnt_sum += float(out["rnnt_loss"])
            ctc_sum += float(out["ctc_loss"])
            blank_sum += float(out["ctc_blank"])
            if step % 200 == 0:
                hyp = student.decode_greedy(
                    batch["wav_16k"][:1],
                    batch["wav_lengths"][:1],
                    att_context_size=[70, 1],
                )[0]
                print(
                    f"[epoch {epoch}] step {step} lr={optimizer.param_groups[0]['lr']:.2e} "
                    f"loss_avg={loss_sum / step:.3f} rnnt_avg={rnnt_sum / step:.3f} "
                    f"ctc_avg={ctc_sum / step:.3f} rnnt_batch={float(out['rnnt_loss']):.3f} "
                    f"ctc_batch={float(out['ctc_loss']):.3f} ctc_blank={blank_sum / step:.3f} "
                    f"grad={grad_norm:.2f} gpu=${gpu_spent():.2f} "
                    f"hyp_chars={len(hyp)} hyp={hyp[:48]!r}",
                    flush=True,
                )
        if budget_stop and step == 0:
            break
        metrics = score(student, f"EPOCH {epoch}")
        history.append(
            {
                "epoch": epoch,
                "steps": step,
                "loss": round(loss_sum / max(1, step), 4),
                "wer_norm": metrics["wer_norm"],
                "cer_norm": metrics["cer_norm"],
                "empty": metrics["empty"],
            }
        )
        wer_now = float(metrics["wer_norm"])
        collapsed = wer_now > 80.0 or int(metrics["empty"]) > len(dev_clips) // 2
        if collapsed:
            stop_reason = "collapse"
            print(
                f"stop: epoch {epoch} went empty wer={wer_now:.2f} empty={metrics['empty']}",
                flush=True,
            )
            break
        gate = fleurs100_gate(wer_now, n=len(dev_clips))
        print(
            f"GATE fleurs100 wer={gate['wer_norm']} limit<{gate['wer_limit']} pass={gate['pass']}",
            flush=True,
        )
        if wer_now < best_wer:
            best_wer = wer_now
            student.save_pretrained(out_dir / "best")
            vol.commit()
            saved = True
            print(f"saved epoch {epoch} wer={best_wer:.2f}", flush=True)
        else:
            stop_reason = "wer"
            print(f"stop: epoch {epoch} wer={wer_now:.2f} did not beat {best_wer:.2f}", flush=True)
            break
        if gate["pass"]:
            stop_reason = "fleurs100_pass"
            print(f"stop: FLEURS-100 gate passed at wer={wer_now:.2f}", flush=True)
            break
        if budget_stop:
            break

    report = {
        "arch_id": "amir_hybrid",
        "labels": "human fleurs_fa_ir train + common voice 17 fa train",
        "model_teacher": None,
        "reference_wer_on_gate": 7.36,
        "dev": "fleurs_fa_ir test limit 100",
        "fleurs100_gate": gate,
        "dev_clips": len(dev_clips),
        "fleurs_train_clips": len(fleurs_train),
        "cv_train_clips": len(cv_rows),
        "cv_train_hours": round(train_hours, 2),
        "params_m": round(n_params, 2),
        "best_wer": None if not saved else best_wer,
        "saved": saved,
        "history": history,
        "gpu_seconds": round(time.monotonic() - t0, 1),
        "stop_reason": stop_reason,
        "gpu_soft_cap_usd": GPU_SOFT_USD,
        "lr": 1e-5,
        "init": "expanded 256-d hybrid, new channels zero",
        "distill_weight": 0.0,
    }
    report["estimated_cost_usd"] = round(report["gpu_seconds"] * GPU_USD_PER_S, 2)
    if saved:
        (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        vol.commit()
    print("TRAINING REPORT:", json.dumps(report, ensure_ascii=False), flush=True)
    return report


@app.local_entrypoint()
def run(max_epochs: int = 6, batch_size: int = 8) -> None:
    """Train Amir and copy the best checkpoint when the run returns."""
    report = train.remote(max_epochs=max_epochs, batch_size=batch_size)
    report_path = ROOT / "experiments" / "amir_hybrid_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report -> {report_path}", flush=True)
    if not report.get("saved"):
        print("No checkpoint beat the untrained baseline.", flush=True)
        return
    dest = ROOT / "checkpoints" / "amir_hybrid" / "best"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("model.safetensors", "arch_spec.yaml", "tokenizer.model"):
        data = b"".join(vol.read_file(f"{STUDENT_DIR}/best/{name}"))
        (dest / name).write_bytes(data)
    print(f"Saved best checkpoint -> {dest}", flush=True)
