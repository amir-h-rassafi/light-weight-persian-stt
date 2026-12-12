"""Phase 2: Iranian Persian (fa-IR + en) text normalization, tokenizer, audio, and datasets."""

from persian_stt.data.audio import (
    LogMelSpecAugment,
    decode_audio_16k,
    is_valid_utterance,
    splice_code_switch,
)
from persian_stt.data.normalizer import (
    format_bidi_rtl,
    normalize_fa_en,
    normalize_for_wer,
    number_to_persian_words,
)
from persian_stt.data.rizeh_tokenizer import (
    RizehBilingualTokenizer,
    expand_rizeh_tokenizer_with_english,
)
from persian_stt.data.sources import (
    DATASET_SPECS,
    DatasetSpec,
    check_dataset_license,
    iter_utterances,
    load_local_common_voice_fa,
    transcript_hash,
)
from persian_stt.data.tokenizer import BilingualCTCTokenizer, train_bilingual_tokenizer

__all__ = [
    "DATASET_SPECS",
    "BilingualCTCTokenizer",
    "DatasetSpec",
    "LogMelSpecAugment",
    "RizehBilingualTokenizer",
    "check_dataset_license",
    "decode_audio_16k",
    "expand_rizeh_tokenizer_with_english",
    "format_bidi_rtl",
    "is_valid_utterance",
    "iter_utterances",
    "load_local_common_voice_fa",
    "normalize_fa_en",
    "normalize_for_wer",
    "number_to_persian_words",
    "splice_code_switch",
    "train_bilingual_tokenizer",
    "transcript_hash",
]
