"""Continue amir_hybrid on a larger human Common Voice slice.

The 12.50% checkpoint is the start. Labels stay human text. The FLEURS test
split is not used as labels. No model rewrites those sentences.

The extra audio is srezas/farsi_voice_dataset, config common_voice_17, train
split only (about 132k clips, 3.7 GB). That repo also has a fleurs config and a
youtube config. Those stay out: fleurs would leak the watch, and the youtube
config is machine captions. Persian-Farsi-Speech's 417h mix is the same
problem, so it is not the training set.

The pass line is fleurs100_gate on the locked 100-clip FLEURS test watch.
FLEURS train is repeated four times so that watch stays in the gradient.
Learning rate is 5e-6. A worse epoch does not stop the run. Training stops on
empty decode, when the gate passes, after max_epochs, or at the GPU cap.
New weights go to checkpoints/amir_hybrid_long only when the watch falls below
the 12.50% start. That checkpoint is not replaced.
"""

from __future__ import annotations

import csv
import json
import queue
import random
import threading
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
APP_NAME = "persian-stt-amir-long"
VOL_NAME = "persian-stt-rizeh-v3"
VOL_MOUNT = "/vol"
CV_REPO = "fsicoli/common_voice_17_0"
VOICE_REPO = "srezas/farsi_voice_dataset"
START_DIR = "checkpoints/amir_hybrid/best"
OUT_DIR_NAME = "checkpoints/amir_hybrid_long"
BASE_LR = 5e-6
FLEURS_REPEAT = 4

# L40S $0.000553/s plus 8 cores and 32 GiB.
GPU_USD_PER_S = 0.000553 + 8 * 0.0000131 + 32 * 0.00000222
GPU_TIMEOUT_S = 36000
GPU_SOFT_USD = 12.0
MIN_PASS_USD = 1.5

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


@app.function(
    gpu="L40S",
    cpu=8,
    memory=32768,
    timeout=GPU_TIMEOUT_S,
    retries=0,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def train_more(max_epochs: int = 6, batch_size: int = 8) -> dict:
    """Fine-tune the 12.50% Amir checkpoint on the larger Common Voice slice."""
    import torch
    from datasets import Audio, load_dataset
    from huggingface_hub import hf_hub_download

    from persian_stt.data.audio import decode_audio_16k, is_valid_utterance
    from persian_stt.data.normalizer import normalize_fa_en
    from persian_stt.data.rizeh_tokenizer import RizehBilingualTokenizer
    from persian_stt.data.sources import _extract_audio_bytes, iter_utterances, transcript_hash
    from persian_stt.evaluation.metrics import fleurs100_gate
    from persian_stt.models.rizeh_hybrid import AmirHybrid
    from persian_stt.training.rizeh_trainer import collate_rizeh_batch, evaluate_rizeh_split

    t0 = time.monotonic()

    def gpu_spent() -> float:
        return (time.monotonic() - t0) * GPU_USD_PER_S

    vol.reload()
    start = Path(VOL_MOUNT) / START_DIR
    if not (start / "model.safetensors").exists():
        raise FileNotFoundError(f"Missing Amir checkpoint at {start}")
    student = AmirHybrid.from_pretrained(start, device="cpu")
    tok = student.tokenizer
    if not isinstance(tok, RizehBilingualTokenizer) or tok.vocab_size != 1024:
        raise RuntimeError(f"Checkpoint tokenizer must be 1024 pieces, got {tok}")
    n_params = sum(p.numel() for p in student.parameters()) / 1e6
    if not 60.0 <= n_params <= 64.0:
        raise RuntimeError(f"Amir size {n_params:.2f}M is outside 60–64M")
    print(
        f"init=amir_hybrid best {n_params:.2f}M vocab={tok.vocab_size} from {START_DIR}",
        flush=True,
    )

    print("fetch fleurs test watch", flush=True)
    dev_clips = list(iter_utterances("fleurs_fa_ir", split="test", limit=100))
    if len(dev_clips) != 100:
        raise RuntimeError(f"FLEURS watch is {len(dev_clips)} clips, need 100")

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
    print(
        f"budget gpu_soft=${GPU_SOFT_USD:.2f} rate=${GPU_USD_PER_S * 3600:.2f}/h lr={BASE_LR:.1e}",
        flush=True,
    )
    init_metrics = score(student, "INIT")
    if int(init_metrics["empty"]) > 50 or float(init_metrics["wer_norm"]) > 20.0:
        raise RuntimeError(
            f"Start checkpoint is not the 12.50% model: wer={init_metrics['wer_norm']} "
            f"empty={init_metrics['empty']}"
        )
    print(
        f"RESULT init wer={init_metrics['wer_norm']:.2f} cer={init_metrics['cer_norm']:.2f} "
        f"n={init_metrics['n']} empty={init_metrics['empty']}",
        flush=True,
    )

    banned = {transcript_hash(clip["text"]) for clip in dev_clips}
    print("fetch fleurs test text for the holdout", flush=True)
    fleurs_test = load_dataset(
        "parquet",
        data_files={
            "test": "hf://datasets/google/fleurs/parquet-data/fa_ir/test-00000-of-00001.parquet"
        },
        split="test",
    )
    text_key = "transcription" if "transcription" in fleurs_test.column_names else "raw_transcription"
    for raw in fleurs_test[text_key]:
        text = normalize_fa_en(str(raw or ""))
        if text:
            banned.add(transcript_hash(text))
    del fleurs_test

    local = Path("/tmp/amir_more")
    local.mkdir(parents=True, exist_ok=True)
    for name in ("transcript/fa/dev.tsv", "transcript/fa/test.tsv"):
        print(f"fetch {name}", flush=True)
        path = Path(hf_hub_download(CV_REPO, name, repo_type="dataset", local_dir=str(local)))
        for row in _read_tsv(path):
            text = normalize_fa_en(str(row.get("sentence") or ""))
            if text:
                banned.add(transcript_hash(text))
    print(f"banned_hashes={len(banned)}", flush=True)

    print("fetch fleurs train", flush=True)
    fleurs_train = [
        {"wav_16k": clip["wav_16k"], "text": clip["text"]}
        for clip in iter_utterances("fleurs_fa_ir", split="train", excluded_hashes=banned)
    ]
    print(f"fleurs_train={len(fleurs_train)}", flush=True)
    if len(fleurs_train) < 500:
        raise RuntimeError(f"FLEURS train is only {len(fleurs_train)} clips")

    shards = [
        str(
            hf_hub_download(
                VOICE_REPO,
                f"common_voice_17/train-{i:05d}-of-00005.parquet",
                repo_type="dataset",
                local_dir=str(local),
            )
        )
        for i in range(5)
    ]
    print("load common_voice_17 train shards", flush=True)
    voice = load_dataset("parquet", data_files={"train": shards}, split="train")
    voice = voice.cast_column("audio", Audio(decode=False))
    kept: list[tuple[int, str]] = []
    for index, raw in enumerate(voice["sentence"]):
        text = normalize_fa_en(str(raw or ""))
        if not text or transcript_hash(text) in banned:
            continue
        kept.append((index, text))
    print(
        f"DATASET common_voice_17 rows={voice.num_rows} kept={len(kept)} "
        f"fleurs_train={len(fleurs_train)} fleurs_repeat={FLEURS_REPEAT} "
        f"youtube=excluded fleurs_config=excluded",
        flush=True,
    )
    if len(kept) < 20000:
        raise RuntimeError(f"Common Voice slice kept only {len(kept)} clips")

    rows: list[dict] = [{"kind": "cv", "index": index, "text": text} for index, text in kept]
    for _ in range(FLEURS_REPEAT):
        for clip in fleurs_train:
            rows.append({"kind": "fleurs", "wav": clip["wav_16k"], "text": clip["text"]})

    out_dir = Path(VOL_MOUNT) / OUT_DIR_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    best_wer = float(init_metrics["wer_norm"])
    history: list[dict] = [
        {
            "epoch": 0,
            "role": "amir_hybrid_best",
            "wer_norm": init_metrics["wer_norm"],
            "cer_norm": init_metrics["cer_norm"],
            "empty": init_metrics["empty"],
        }
    ]
    stop_reason = "completed"
    saved = False
    gate = fleurs100_gate(best_wer, n=len(dev_clips))
    decoded_seconds = 0.0
    decoded_lock = threading.Lock()
    row_lock = threading.Lock()

    def batches(epoch: int):
        order = list(range(len(rows)))
        random.Random(3000 + epoch).shuffle(order)
        incoming: queue.Queue = queue.Queue()
        for idx in order:
            incoming.put(rows[idx])
        outgoing: queue.Queue = queue.Queue(maxsize=32)

        def worker() -> None:
            nonlocal decoded_seconds
            while True:
                row = incoming.get()
                if row is None:
                    outgoing.put(None)
                    return
                try:
                    if row["kind"] == "fleurs":
                        wav = row["wav"]
                    else:
                        with row_lock:
                            audio = voice[row["index"]]["audio"]
                        wav = decode_audio_16k(_extract_audio_bytes(audio))
                    if is_valid_utterance(wav, row["text"], min_sec=0.8, max_sec=16.0):
                        with decoded_lock:
                            decoded_seconds += wav.numel() / 16000.0
                        outgoing.put({"wav_16k": wav, "text": row["text"]})
                except (OSError, RuntimeError, ValueError) as exc:
                    print(f"skip clip: {exc}", flush=True)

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
        base_lr = BASE_LR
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
            if epoch == 1:
                for group in optimizer.param_groups:
                    group["lr"] = base_lr * min(1.0, step / 100.0)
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
                with decoded_lock:
                    hours = decoded_seconds / 3600.0
                print(
                    f"[epoch {epoch}] step {step} lr={optimizer.param_groups[0]['lr']:.2e} "
                    f"loss_avg={loss_sum / step:.3f} rnnt_avg={rnnt_sum / step:.3f} "
                    f"ctc_avg={ctc_sum / step:.3f} rnnt_batch={float(out['rnnt_loss']):.3f} "
                    f"ctc_batch={float(out['ctc_loss']):.3f} ctc_blank={blank_sum / step:.3f} "
                    f"grad={grad_norm:.2f} gpu=${gpu_spent():.2f} decoded_h={hours:.2f} "
                    f"hyp_chars={len(hyp)} hyp={hyp[:48]!r}",
                    flush=True,
                )
        if budget_stop and step == 0:
            break
        print(f"epoch {epoch} decoded_h={decoded_seconds / 3600.0:.2f} steps={step}", flush=True)
        metrics = score(student, f"EPOCH {epoch}")
        history.append(
            {
                "epoch": epoch,
                "steps": step,
                "loss": round(loss_sum / max(1, step), 4),
                "wer_norm": metrics["wer_norm"],
                "cer_norm": metrics["cer_norm"],
                "empty": metrics["empty"],
                "decoded_hours": round(decoded_seconds / 3600.0, 2),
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
            saved = True
            print(f"saved epoch {epoch} wer={best_wer:.2f}", flush=True)
            vol.commit()
        else:
            print(
                f"continue: epoch {epoch} wer={wer_now:.2f} did not beat {best_wer:.2f}",
                flush=True,
            )
        if wer_now > 20.0:
            stop_reason = "wer"
            print(f"stop: epoch {epoch} wer={wer_now:.2f} climbed past 20", flush=True)
            break
        if gate["pass"]:
            stop_reason = "fleurs100_pass"
            print(f"stop: FLEURS-100 gate passed at wer={wer_now:.2f}", flush=True)
            break
        if budget_stop:
            break

    report = {
        "arch_id": "amir_hybrid",
        "start": START_DIR,
        "labels": "human srezas/farsi_voice_dataset common_voice_17 train + fleurs_fa_ir train",
        "excluded": "youtube config, fleurs config, fleurs test, common voice dev/test text",
        "model_teacher": None,
        "reference_wer_on_gate": 7.36,
        "dev": "fleurs_fa_ir test limit 100",
        "fleurs100_gate": gate,
        "dev_clips": len(dev_clips),
        "fleurs_train_clips": len(fleurs_train),
        "fleurs_repeat": FLEURS_REPEAT,
        "cv_kept_clips": len(kept),
        "cv_source_rows": voice.num_rows,
        "decoded_hours": round(decoded_seconds / 3600.0, 2),
        "params_m": round(n_params, 2),
        "best_wer": None if not saved else best_wer,
        "saved": saved,
        "history": history,
        "gpu_seconds": round(time.monotonic() - t0, 1),
        "stop_reason": stop_reason,
        "gpu_soft_cap_usd": GPU_SOFT_USD,
        "lr": BASE_LR,
        "init_wer": init_metrics["wer_norm"],
    }
    report["estimated_cost_usd"] = round(report["gpu_seconds"] * GPU_USD_PER_S, 2)
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    vol.commit()
    print("TRAINING REPORT:", json.dumps(report, ensure_ascii=False), flush=True)
    return report


@app.local_entrypoint()
def run(max_epochs: int = 6, batch_size: int = 8) -> None:
    """Fine-tune Amir on the larger Common Voice slice and copy a better checkpoint."""
    report = train_more.remote(max_epochs=max_epochs, batch_size=batch_size)
    report_path = ROOT / "experiments" / "amir_hybrid_long_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report -> {report_path}", flush=True)
    if not report.get("saved"):
        print("No checkpoint beat the 12.50% start.", flush=True)
        return
    dest = ROOT / "checkpoints" / "amir_hybrid_long" / "best"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("model.safetensors", "arch_spec.yaml", "tokenizer.model"):
        data = b"".join(vol.read_file(f"{OUT_DIR_NAME}/best/{name}"))
        (dest / name).write_bytes(data)
    print(f"Saved best checkpoint -> {dest}", flush=True)
