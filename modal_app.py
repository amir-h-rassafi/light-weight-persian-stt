"""Modal serverless GPU runner ($30/mo Starter budget guardrails + persistent Volume)."""

from pathlib import Path

import modal

APP_NAME = "light-weight-persian-stt"
VOL_NAME = "persian-stt-vol"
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
        "tensorboard>=2.17.0",
        "wandb>=0.18.0",
    )
    .env({"PYTHONPATH": "/app/src"})
    .add_local_dir(Path(__file__).resolve().parent / "src", remote_path="/app/src")
    .add_local_dir(Path(__file__).resolve().parent / "configs", remote_path="/app/configs")
)

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
# modal secret create huggingface HF_TOKEN=hf_...
hf_secret = modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])


@app.function(
    gpu="A10G",
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
    timeout=3600,  # <= $1.25 hard cap per tokenizer/prep run
    retries=0,
)
def prepare_tokenizer(vocab_size: int = 1024, max_fleurs: int = 3000) -> str:
    """Train and persist the 1,024-token fa-IR+en SentencePiece model onto Modal Volume."""
    import json

    from huggingface_hub import HfFileSystem

    from persian_stt.data import train_bilingual_tokenizer

    out_prefix = Path(VOL_MOUNT) / "tokenizer" / f"bilingual_{vocab_size}"
    if out_prefix.with_suffix(".model").exists():
        return str(out_prefix.with_suffix(".model"))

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
            if idx >= max_fleurs:
                break
            cols = line.rstrip("\n").split("\t")
            if len(cols) >= 3:
                texts.append(cols[2])

    tok = train_bilingual_tokenizer(texts, out_prefix, vocab_size=vocab_size)
    vol.commit()
    return str(tok.model_path)


@app.function(
    gpu="L40S",
    volumes={VOL_MOUNT: vol},
    secrets=[hf_secret],
    timeout=7200,  # Hard 2h cap (~$4.30 max) inside $30/mo Starter budget; no region pinning
    retries=1,
)
def train_modal(
    arch: str = "v1_fastconformer_ctc",
    steps: int = 10000,
    batch_size: int = 16,
    grad_accum: int = 2,
    lr: float = 1e-3,
    datasets: str = "yodalingua_fa,perle_fa_en_cs,fleurs_fa_ir",
    allow_non_commercial: bool = False,
) -> str:
    """Run resumable BF16 FastConformer-CTC training on Modal L40S."""
    from persian_stt.arch import ARCH_REGISTRY
    from persian_stt.data import BilingualCTCTokenizer, iter_utterances, transcript_hash
    from persian_stt.models import build_model
    from persian_stt.training import TrainConfig, collate_ctc_batch, train_loop

    tok_path = Path(prepare_tokenizer.remote(ARCH_REGISTRY[arch].vocab_size))
    # The tokenizer is committed by the other container. This mount stays stale until reload.
    vol.reload()
    tok = BilingualCTCTokenizer(tok_path)
    model = build_model(arch, tokenizer=tok)

    out_dir = Path(VOL_MOUNT) / "checkpoints" / arch
    resume_dir = str(out_dir / "latest") if (out_dir / "latest" / "trainer_state.pt").exists() else None
    ds_keys = [k.strip() for k in datasets.split(",") if k.strip()]
    excluded = {
        transcript_hash(item["text"])
        for item in iter_utterances("fleurs_fa_ir", split="test", limit=500)
    }

    def _batch_stream():
        buf = []
        while True:
            for key in ds_keys:
                for item in iter_utterances(
                    key,
                    split="train",
                    excluded_hashes=excluded,
                    allow_non_commercial=allow_non_commercial,
                ):
                    buf.append(item)
                    if len(buf) >= batch_size:
                        yield collate_ctc_batch(buf, tok)
                        buf.clear()

    cfg = TrainConfig(
        steps=steps,
        batch_size=batch_size,
        grad_accum_steps=grad_accum,
        lr=lr,
        warmup_steps=min(2000, max(100, steps // 10)),
        augment=True,
        dynamic_chunk_prob=0.5,
        log_every=50,
        save_every=500,
        out_dir=str(out_dir),
        resume_dir=resume_dir,
    )
    summary = train_loop(model, _batch_stream(), cfg, device="cuda", precision="bf16")
    vol.commit()
    return f"Done {arch}: {summary} | saved at {out_dir / 'latest'}"
