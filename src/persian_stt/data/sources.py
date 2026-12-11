"""Verified Hugging Face dataset adapters with license and test-leakage guards."""

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from datasets import Audio, load_dataset
from huggingface_hub import HfFileSystem

from persian_stt.data.audio import decode_audio_16k, is_valid_utterance
from persian_stt.data.normalizer import normalize_fa_en, normalize_for_wer


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    hf_repo: str
    license: str
    commercial_safe: bool
    gated: bool
    audio_col: str
    text_col: str
    quality_col: str | None = None
    min_quality: float | None = None


DATASET_SPECS: dict[str, DatasetSpec] = {
    "yodalingua_fa": DatasetSpec(
        key="yodalingua_fa",
        hf_repo="Thomcles/YodaLingua-Farsi",
        license="CC-BY-4.0",
        commercial_safe=True,
        gated=False,
        audio_col="mp3",
        text_col="text",
        quality_col="dnsmos",
        min_quality=2.8,
    ),
    "persian_farsi_speech": DatasetSpec(
        key="persian_farsi_speech",
        hf_repo="Thomcles/Persian-Farsi-Speech",
        license="CC-BY-4.0",
        commercial_safe=True,
        gated=True,
        audio_col="audio",
        text_col="sentence",
        quality_col="mos_ovr",
        min_quality=2.8,
    ),
    "perle_fa_en_cs": DatasetSpec(
        key="perle_fa_en_cs",
        hf_repo="Perle-ai/ASR_Code_Switch",
        license="MIT",
        commercial_safe=True,
        gated=False,
        audio_col="audio_file",
        text_col="transcript",
    ),
    "fleurs_fa_ir": DatasetSpec(
        key="fleurs_fa_ir",
        hf_repo="google/fleurs",
        license="CC-BY-4.0",
        commercial_safe=True,
        gated=False,
        audio_col="audio",
        text_col="transcription",
    ),
    "librispeech_clean_100": DatasetSpec(
        key="librispeech_clean_100",
        hf_repo="openslr/librispeech_asr",
        license="CC-BY-4.0",
        commercial_safe=True,
        gated=False,
        audio_col="audio",
        text_col="text",
    ),
    "parsvoice": DatasetSpec(
        key="parsvoice",
        hf_repo="MohammadJRanjbar/ParsVoice",
        license="CC-BY-NC-4.0",
        commercial_safe=False,
        gated=True,
        audio_col="audio",
        text_col="sentence",
    ),
}


def check_dataset_license(key: str, *, allow_non_commercial: bool = False) -> DatasetSpec:
    """Return DatasetSpec or raise PermissionError if non-commercial use is disabled."""
    if key not in DATASET_SPECS:
        raise KeyError(f"Unknown dataset key: {key}")
    spec = DATASET_SPECS[key]
    if not spec.commercial_safe and not allow_non_commercial:
        raise PermissionError(
            f"Dataset '{key}' ({spec.hf_repo}) is licensed '{spec.license}'. "
            "Pass allow_non_commercial=True to include non-commercial data."
        )
    return spec


def transcript_hash(text: str) -> str:
    """Return canonical SHA-256 hash of normalized text for held-out leakage prevention."""
    canonical = normalize_for_wer(text)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _extract_audio_bytes(audio_field: Any) -> bytes | str:
    if isinstance(audio_field, dict):
        if audio_field.get("bytes"):
            return bytes(audio_field["bytes"])
        if audio_field.get("path"):
            return str(audio_field["path"])
    raise ValueError(f"Unsupported audio payload: {type(audio_field)}")


def _iter_perle_fa_en(limit: int | None) -> Iterator[dict[str, Any]]:
    fs = HfFileSystem()
    meta_path = "datasets/Perle-ai/ASR_Code_Switch/data/persian_english/metadata.jsonl"
    with fs.open(meta_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if limit is not None and idx >= limit:
                break
            row = json.loads(line)
            audio_rel = row["file_name"]
            audio_path = f"datasets/Perle-ai/ASR_Code_Switch/data/persian_english/{audio_rel}"
            with fs.open(audio_path, "rb") as af:
                raw_bytes = af.read()
            yield {
                "id": f"perle_{idx}",
                "audio_source": raw_bytes,
                "raw_text": row["transcript"],
            }


def iter_utterances(
    key: str,
    *,
    split: str = "train",
    limit: int | None = None,
    excluded_hashes: set[str] | None = None,
    allow_non_commercial: bool = False,
) -> Iterator[dict[str, Any]]:
    """Stream normalized, quality-filtered 16 kHz utterances without needing ffmpeg."""
    spec = check_dataset_license(key, allow_non_commercial=allow_non_commercial)
    excluded = excluded_hashes or set()
    yielded = 0

    if key == "perle_fa_en_cs":
        for item in _iter_perle_fa_en(limit=None):
            norm = normalize_fa_en(item["raw_text"])
            if not norm or transcript_hash(norm) in excluded:
                continue
            wav = decode_audio_16k(item["audio_source"])
            if not is_valid_utterance(wav, norm):
                continue
            yield {
                "id": item["id"],
                "wav_16k": wav,
                "text": norm,
                "raw_text": item["raw_text"],
                "source": key,
            }
            yielded += 1
            if limit is not None and yielded >= limit:
                return
        return

    if key == "fleurs_fa_ir":
        split_name = "validation" if split == "dev" else split
        parquet_url = (
            f"hf://datasets/google/fleurs/parquet-data/fa_ir/{split_name}-00000-of-00001.parquet"
        )
        ds = load_dataset("parquet", data_files={split_name: parquet_url}, split=split_name, streaming=True)
    elif key == "librispeech_clean_100":
        ds = load_dataset(spec.hf_repo, "clean", split="train.100", streaming=True)
    else:
        ds = load_dataset(spec.hf_repo, split=split, streaming=True)

    ds = ds.cast_column(spec.audio_col, Audio(decode=False))
    for idx, row in enumerate(ds):
        if spec.quality_col and spec.min_quality is not None:
            q = row.get(spec.quality_col)
            if q is not None and float(q) < spec.min_quality:
                continue
        raw_text = str(row.get(spec.text_col, ""))
        norm = normalize_fa_en(raw_text)
        if not norm or transcript_hash(norm) in excluded:
            continue
        wav = decode_audio_16k(_extract_audio_bytes(row[spec.audio_col]))
        if not is_valid_utterance(wav, norm):
            continue
        yield {
            "id": f"{key}_{idx}",
            "wav_16k": wav,
            "text": norm,
            "raw_text": raw_text,
            "source": key,
        }
        yielded += 1
        if limit is not None and yielded >= limit:
            return
