"""Unit tests for Phase 2 fa-IR+en normalization, tokenizer, audio, and license guards."""

import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from persian_stt.data import (
    LogMelSpecAugment,
    check_dataset_license,
    decode_audio_16k,
    format_bidi_rtl,
    is_valid_utterance,
    normalize_fa_en,
    normalize_for_wer,
    number_to_persian_words,
    splice_code_switch,
    train_bilingual_tokenizer,
    transcript_hash,
)


def test_persian_english_normalizer_and_numbers() -> None:
    assert number_to_persian_words(0) == "صفر"
    assert number_to_persian_words(25) == "بیست و پنج"
    assert number_to_persian_words(1403) == "هزار و چهارصد و سه"

    assert normalize_fa_en("كتاب‌هاي من") == "کتاب‌های من"
    assert normalize_fa_en("مي‌روم؟") == "می‌روم"
    assert "\u200c" not in normalize_for_wer("می‌روم")
    assert normalize_fa_en("۲۵٪") == "بیست و پنج درصد"
    assert normalize_fa_en("اینAPI") == "این api"

    bidi = format_bidi_rtl("برای این project جدید")
    assert bidi.startswith("\u2067") and bidi.endswith("\u2069")
    assert "\u2066project\u2069" in bidi
    assert bidi.translate(dict.fromkeys([0x2066, 0x2067, 0x2069])) == "برای این project جدید"


def test_bilingual_ctc_tokenizer_zero_unk_and_ctc_decode(tmp_path: Path) -> None:
    corpus = [
        "باید تا قبل از deadline فیکسش کنیم",
        "این feature جدید کلی bug داره",
        "مدل روی لپ‌تاپ با سرعت بالا کار می‌کنه",
    ] * 12
    tok = train_bilingual_tokenizer(corpus, tmp_path / "spm", vocab_size=256)
    assert tok.blank_id == 0

    sample = "باید قبل از deadline فیکسش کنیم"
    ids = tok.encode(sample)
    assert ids
    assert tok.unk_id not in ids
    assert all(i > 0 for i in ids)

    framed = [0, ids[0], ids[0], 0, ids[1], 0, *ids[2:]]
    assert tok.ctc_decode(framed) == normalize_fa_en(sample)

    # Verify ZWNJ survives encode -> ctc_decode and spoken word order is strictly preserved
    zwnj_text = "لپ‌تاپ روی میز"
    assert "\u200c" in tok.ctc_decode(tok.encode(zwnj_text))

    ordered = "برای این project جدید"
    pieces = [tok.sp.id_to_piece(i).replace("▁", "") for i in tok.encode(ordered)]
    joined = "".join(pieces)
    assert joined.index("برای") < joined.index("این") < joined.index("project") < joined.index("جدید")


def test_audio_decode_resample_splice_and_logmel() -> None:
    sr_in = 24000
    t = np.arange(sr_in, dtype=np.float32) / sr_in
    stereo = np.stack([0.2 * np.sin(2 * np.pi * 220 * t)] * 2, axis=1)
    buf = io.BytesIO()
    sf.write(buf, stereo, sr_in, format="WAV")

    wav_16k = decode_audio_16k(buf.getvalue(), target_sr=16000)
    assert wav_16k.dim() == 1
    assert wav_16k.shape[0] == 16000
    assert is_valid_utterance(wav_16k, "سلام دنیا") is True
    assert is_valid_utterance(torch.zeros(16000), "سلام") is False

    spliced_wav, spliced_text = splice_code_switch(wav_16k, "این", wav_16k * 0.5, "deploy")
    assert spliced_text == "این deploy"
    assert spliced_wav.numel() > 2 * 16000

    mel = LogMelSpecAugment()(spliced_wav, augment=True)
    assert mel.shape[0] == 1
    assert mel.shape[1] == 80


def test_license_guard_and_leakage_hash() -> None:
    with pytest.raises(PermissionError):
        check_dataset_license("parsvoice", allow_non_commercial=False)
    spec = check_dataset_license("parsvoice", allow_non_commercial=True)
    assert spec.license == "CC-BY-NC-4.0"

    assert transcript_hash("می‌روم خانه") == transcript_hash("می روم خانه")
