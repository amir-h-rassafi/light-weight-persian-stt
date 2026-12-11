"""Live Hugging Face smoke check for Phase 2: fa-IR+en data, 1024-token BPE, and Log-Mel."""

import json
from pathlib import Path

from huggingface_hub import HfFileSystem

from persian_stt.data import (
    LogMelSpecAugment,
    format_bidi_rtl,
    iter_utterances,
    normalize_fa_en,
    train_bilingual_tokenizer,
    transcript_hash,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "cache" / "smoke_phase2"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()

    # 1. Stream transcripts from Perle MIT Persian-English + FLEURS fa_ir TSV (fast, no ffmpeg)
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
            if idx >= 600:
                break
            cols = line.rstrip("\n").split("\t")
            if len(cols) >= 3:
                texts.append(cols[2])

    # 2. Lock 10 held-out sentences and train 1,024-token bilingual SentencePiece CTC tokenizer
    heldout_texts = texts[:10]
    heldout_hashes = {transcript_hash(t) for t in heldout_texts}
    train_texts = [t for t in texts if transcript_hash(t) not in heldout_hashes]
    tok = train_bilingual_tokenizer(train_texts, OUT_DIR / "bilingual_1024", vocab_size=1024)

    sample_text = heldout_texts[0]
    ids = tok.encode(sample_text)
    assert tok.blank_id == 0
    assert tok.unk_id not in ids, f"Unexpected <unk> in dataset encoding: {ids}"
    assert tok.ctc_decode([0, ids[0], ids[0], 0, *ids[1:]]) == normalize_fa_en(sample_text)
    pieces = [tok.sp.id_to_piece(i) for i in ids[:8]]
    print(f"Tokenizer ready: vocab={tok.vocab_size}, 0 <unk> on dataset sample -> {len(ids)} ids")
    print("First tokens in spoken order (t=0..):", " -> ".join(f"{i}:{p}" for i, p in enumerate(pieces)))

    # 3. Decode real 16 kHz audio from Perle (MP3) and FLEURS fa_ir (Parquet) without ffmpeg
    mel = LogMelSpecAugment()
    for ds_key, split in [("perle_fa_en_cs", "train"), ("fleurs_fa_ir", "test")]:
        samples = list(
            iter_utterances(ds_key, split=split, limit=3, excluded_hashes=heldout_hashes)
        )
        assert samples, f"No valid samples streamed from {ds_key}"
        feats = mel(samples[0]["wav_16k"], augment=True)
        print(
            f"Streamed {len(samples)} valid clips from {ds_key} | "
            f"sample0 dur={samples[0]['wav_16k'].numel()/16000:.2f}s "
            f"mel_shape={tuple(feats.shape)} text={format_bidi_rtl(samples[0]['text'][:60])}"
        )


if __name__ == "__main__":
    main()
