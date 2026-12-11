"""Bilingual 1,024-token SentencePiece CTC tokenizer for Iranian Persian + English."""

import tempfile
from collections.abc import Iterable
from pathlib import Path

import sentencepiece as spm

from persian_stt.data.normalizer import ZWNJ, normalize_fa_en

PERSIAN_ALPHABET = "آابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی"
ENGLISH_ALPHABET = "abcdefghijklmnopqrstuvwxyz"


class BilingualCTCTokenizer:
    """SentencePiece BPE tokenizer with token ID 0 reserved for CTC <blank>."""

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        self.sp = spm.SentencePieceProcessor(model_file=str(self.model_path))

    @property
    def vocab_size(self) -> int:
        return int(self.sp.get_piece_size())

    @property
    def blank_id(self) -> int:
        return 0

    @property
    def unk_id(self) -> int:
        return int(self.sp.unk_id())

    def encode(self, text: str, *, normalize: bool = True) -> list[int]:
        """Encode normalized text into token IDs (>= 1)."""
        prepared = normalize_fa_en(text) if normalize else text
        if not prepared:
            return []
        return list(self.sp.encode(prepared, out_type=int))

    def decode(self, token_ids: Iterable[int]) -> str:
        """Decode token IDs, stripping CTC <blank> (0)."""
        clean = [int(i) for i in token_ids if int(i) != self.blank_id]
        if not clean:
            return ""
        return str(self.sp.decode(clean)).strip()

    def ctc_decode(self, frame_token_ids: Iterable[int]) -> str:
        """Collapse consecutive CTC frame duplicates, strip <blank> (0), and decode."""
        collapsed: list[int] = []
        prev: int | None = None
        for raw_id in frame_token_ids:
            tid = int(raw_id)
            if tid != prev:
                if tid != self.blank_id:
                    collapsed.append(tid)
                prev = tid
        return self.decode(collapsed)


def train_bilingual_tokenizer(
    texts: Iterable[str],
    model_prefix: str | Path,
    vocab_size: int = 1024,
) -> BilingualCTCTokenizer:
    """Train a bilingual fa-IR + en BPE tokenizer with 100% character coverage."""
    prefix = Path(model_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    normalized = [normalize_fa_en(t) for t in texts]
    non_empty = [t for t in normalized if t]
    if not non_empty:
        raise ValueError("Cannot train tokenizer on empty transcript collection.")

    # Seed full Persian + English alphabets so no character ever maps to <unk>.
    seed_line = " ".join(list(PERSIAN_ALPHABET) + [f"می{ZWNJ}روم"] + list(ENGLISH_ALPHABET))

    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=True) as tmp:
        for line in non_empty:
            tmp.write(line + "\n")
        tmp.write(seed_line + "\n")
        tmp.flush()

        spm.SentencePieceTrainer.Train(
            input=tmp.name,
            model_prefix=str(prefix),
            vocab_size=vocab_size,
            model_type="bpe",
            normalization_rule_name="identity",
            character_coverage=1.0,
            pad_id=0,
            pad_piece="<blank>",
            unk_id=1,
            unk_piece="<unk>",
            bos_id=-1,
            eos_id=-1,
            byte_fallback=False,
            hard_vocab_limit=False,
        )

    return BilingualCTCTokenizer(prefix.with_suffix(".model"))
