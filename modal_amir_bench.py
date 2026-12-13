"""Score the saved v2 checkpoint. No training and no weight writes.

Two exams, kept separate:

- FLEURS fa-IR test. The first 100 filtered clips are the fleurs100_gate
  watch. The rest of that filtered test split is reported on its own.
- Common Voice 17 Persian dev, the same 200-clip draw as the published v0
  exam: down-votes removed, 0.8–16 s, Random(42), then the first 200.

Decode is greedy RNN-T with att_context [70, 1]. Text is normalize_for_wer.
"""

from __future__ import annotations

import csv
import json
import random
import tarfile
import threading
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
APP_NAME = "persian-stt-amir-bench"
VOL_NAME = "persian-stt-rizeh-v3"
VOL_MOUNT = "/vol"
CV_REPO = "fsicoli/common_voice_17_0"
CKPT = "checkpoints/amir_hybrid/best"

# L40S $0.000553/s plus 8 cores and 32 GiB.
GPU_USD_PER_S = 0.000553 + 8 * 0.0000131 + 32 * 0.00000222
GPU_TIMEOUT_S = 3600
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
    )
    .env({"PYTHONPATH": "/app/src", "HF_XET_HIGH_PERFORMANCE": "1", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ROOT / "src", remote_path="/app/src")
    .add_local_dir(ROOT / "configs", remote_path="/app/configs")
)

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=False)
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


def _score(model, clips: list[dict], tag: str) -> dict:
    import torch

    from persian_stt.evaluation.metrics import compute_wer_cer

    dev = next(model.parameters()).device
    refs: list[str] = []
    preds: list[str] = []
    samples: list[dict[str, str]] = []
    for i, clip in enumerate(clips, start=1):
        wav = clip["wav_16k"]
        hyp = model.decode_greedy(
            wav.unsqueeze(0).to(dev),
            torch.tensor([wav.numel()], device=dev, dtype=torch.long),
            att_context_size=[70, 1],
        )[0]
        refs.append(clip["text"])
        preds.append(hyp)
        if len(samples) < 8:
            samples.append({"ref": clip["text"][:160], "hyp": hyp[:160]})
        if i == 1 or i % 50 == 0 or i == len(clips):
            print(f"{tag} decoded {i}/{len(clips)}", flush=True)
    metrics = compute_wer_cer(refs, preds)
    metrics["n"] = len(clips)
    metrics["empty"] = sum(1 for pred in preds if not pred.strip())
    metrics["samples"] = samples
    print(
        f"{tag} wer={metrics['wer_norm']:.2f} cer={metrics['cer_norm']:.2f} "
        f"n={metrics['n']} empty={metrics['empty']}",
        flush=True,
    )
    return metrics


@app.function(
    gpu="L40S",
    cpu=8,
    memory=32768,
    timeout=GPU_TIMEOUT_S,
    retries=0,
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
)
def benchmark() -> dict:
    """Score checkpoints/amir_hybrid/best. Does not save weights."""
    from huggingface_hub import hf_hub_download

    from persian_stt.data.audio import decode_audio_16k
    from persian_stt.data.normalizer import normalize_fa_en
    from persian_stt.data.sources import iter_utterances
    from persian_stt.evaluation.metrics import fleurs100_gate
    from persian_stt.models.rizeh_hybrid import AmirHybrid

    t0 = time.monotonic()
    vol.reload()
    ckpt = Path(VOL_MOUNT) / CKPT
    if not (ckpt / "model.safetensors").exists():
        raise FileNotFoundError(f"Missing v2 weights at {ckpt}")

    model = AmirHybrid.from_pretrained(ckpt, device="cuda").eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    if not 60.0 <= n_params <= 64.0:
        raise RuntimeError(f"Checkpoint size {n_params:.2f}M is not v2")
    print(f"loaded {n_params:.2f}M from {CKPT}", flush=True)

    print("fetch fleurs test", flush=True)
    fleurs = list(iter_utterances("fleurs_fa_ir", split="test", limit=None))
    if len(fleurs) < 100:
        raise RuntimeError(f"Only loaded {len(fleurs)} FLEURS test clips")
    watch = fleurs[:100]
    print(f"fleurs_filtered={len(fleurs)} watch={len(watch)}", flush=True)

    fleurs100 = _score(model, watch, "FLEURS-100")
    gate = fleurs100_gate(fleurs100["wer_norm"], n=fleurs100["n"])
    print(
        f"GATE fleurs100 wer={gate['wer_norm']} limit<{gate['wer_limit']} pass={gate['pass']}",
        flush=True,
    )
    fleurs_full = _score(model, fleurs, "FLEURS-test") if len(fleurs) > 100 else None

    local = Path("/tmp/cv17")
    local.mkdir(parents=True, exist_ok=True)
    files = {
        "dev_tar": "audio/fa/dev/fa_dev_0.tar",
        "dev_tsv": "transcript/fa/dev.tsv",
        "dur_tsv": "transcript/fa/clip_durations.tsv",
    }
    paths: dict[str, Path] = {}
    for key, name in files.items():
        print(f"fetch {name}", flush=True)
        paths[key] = Path(hf_hub_download(CV_REPO, name, repo_type="dataset", local_dir=str(local)))
    durations = {
        row["clip"]: float(row["duration[ms]"]) / 1000.0 for row in _read_tsv(paths["dur_tsv"])
    }
    dev_rows = []
    for row in _read_tsv(paths["dev_tsv"]):
        if int(row.get("down_votes") or 0) > 0:
            continue
        dur = durations.get(row["path"], 0.0)
        if not (0.8 <= dur <= 16.0):
            continue
        text = normalize_fa_en(str(row.get("sentence") or ""))
        if not text:
            continue
        dev_rows.append({"path": row["path"], "text": text})
    random.Random(42).shuffle(dev_rows)
    dev_rows = dev_rows[:200]
    dev_tar, dev_index = _tar_index(paths["dev_tar"])
    cv_clips = []
    missing = 0
    for item in dev_rows:
        member = dev_index.get(item["path"])
        if member is None:
            missing += 1
            continue
        wav = decode_audio_16k(_read_member(dev_tar, member))
        cv_clips.append({"wav_16k": wav, "text": item["text"]})
    dev_tar.close()
    print(f"cv17_dev decoded={len(cv_clips)} missing={missing}", flush=True)
    if len(cv_clips) < 190:
        raise RuntimeError(f"Only decoded {len(cv_clips)} CV17 dev clips")
    cv200 = _score(model, cv_clips, "CV17-200")

    gpu_seconds = round(time.monotonic() - t0, 1)
    report = {
        "checkpoint": CKPT,
        "product": "v2",
        "arch_id": "amir_hybrid",
        "params_m": round(n_params, 2),
        "device": "cuda",
        "gpu": "L40S",
        "att_context_size": [70, 1],
        "decode": "greedy",
        "normalizer": "normalize_for_wer",
        "fleurs100": {
            "split": "fleurs_fa_ir test",
            "limit": 100,
            "wer_norm": fleurs100["wer_norm"],
            "cer_norm": fleurs100["cer_norm"],
            "wer_strict_zwnj": fleurs100["wer_strict_zwnj"],
            "cer_strict_zwnj": fleurs100["cer_strict_zwnj"],
            "n": fleurs100["n"],
            "empty": fleurs100["empty"],
            "samples": fleurs100["samples"],
        },
        "fleurs100_gate": gate,
        "fleurs_test": None
        if fleurs_full is None
        else {
            "split": "fleurs_fa_ir test",
            "limit": None,
            "note": "All filtered FLEURS fa_ir test clips. Not the 100-clip gate.",
            "wer_norm": fleurs_full["wer_norm"],
            "cer_norm": fleurs_full["cer_norm"],
            "wer_strict_zwnj": fleurs_full["wer_strict_zwnj"],
            "cer_strict_zwnj": fleurs_full["cer_strict_zwnj"],
            "n": fleurs_full["n"],
            "empty": fleurs_full["empty"],
            "samples": fleurs_full["samples"],
        },
        "cv17_dev_200": {
            "split": "common_voice_17 fa dev",
            "selection": "down_votes==0, 0.8-16s, Random(42), first 200",
            "note": "Same draw as the published v0 CV17-200 exam. Not the FLEURS gate.",
            "wer_norm": cv200["wer_norm"],
            "cer_norm": cv200["cer_norm"],
            "wer_strict_zwnj": cv200["wer_strict_zwnj"],
            "cer_strict_zwnj": cv200["cer_strict_zwnj"],
            "n": cv200["n"],
            "empty": cv200["empty"],
            "missing_audio": missing,
            "samples": cv200["samples"],
        },
        "gpu_seconds": gpu_seconds,
        "estimated_cost_usd": round(gpu_seconds * GPU_USD_PER_S, 2),
        "weights_written": False,
    }
    print("BENCHMARK " + json.dumps(report, ensure_ascii=False), flush=True)
    return report


@app.local_entrypoint()
def main() -> None:
    report = benchmark.remote()
    path = ROOT / "experiments" / "v2_modal_benchmark.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    gate = report["fleurs100_gate"]
    fleurs = report["fleurs100"]
    full = report["fleurs_test"]
    cv = report["cv17_dev_200"]
    print(
        f"FLEURS-100 wer={fleurs['wer_norm']} cer={fleurs['cer_norm']} "
        f"n={fleurs['n']} empty={fleurs['empty']} gate={gate['pass']}",
        flush=True,
    )
    if full is not None:
        print(
            f"FLEURS-test wer={full['wer_norm']} cer={full['cer_norm']} "
            f"n={full['n']} empty={full['empty']}",
            flush=True,
        )
    print(
        f"CV17-200 wer={cv['wer_norm']} cer={cv['cer_norm']} n={cv['n']} empty={cv['empty']}",
        flush=True,
    )
    print(f"cost=${report['estimated_cost_usd']} gpu_s={report['gpu_seconds']}", flush=True)
    print(f"wrote {path}", flush=True)
