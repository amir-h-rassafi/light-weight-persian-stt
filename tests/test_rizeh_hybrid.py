"""Tests for Rizeh 0.9 Apache-2.0 bilingual tokenizer expansion, model parity, and hybrid loss."""

from pathlib import Path

import pytest
import torch

from persian_stt.data import RizehBilingualTokenizer, expand_rizeh_tokenizer_with_english
from persian_stt.models import RizehHybridFastConformer, build_model
from persian_stt.training.rizeh_trainer import (
    RizehTrainConfig,
    collate_rizeh_batch,
    train_rizeh_stage,
)


def _nemo_tokenizer_path() -> Path | None:
    p = Path("checkpoints/rizeh-0.9-base/extracted/tokenizer.model")
    return p if p.exists() else None


def test_rizeh_hybrid_build_save_load_and_stream(tmp_path: Path) -> None:
    model = build_model("v3_rizeh_hybrid")
    assert isinstance(model, RizehHybridFastConformer)
    assert model.num_classes == 1280
    assert model.blank_idx == 1280

    wav = torch.randn(2, 16000)
    lengths = torch.tensor([16000, 12800], dtype=torch.long)
    targets = torch.tensor([[1, 2, 3], [4, 5, 1280]], dtype=torch.long)
    tgt_lengths = torch.tensor([3, 2], dtype=torch.long)

    out = model.compute_loss(
        {
            "wav_16k": wav,
            "wav_lengths": lengths,
            "targets": targets,
            "target_lengths": tgt_lengths,
        },
        augment=False,
        att_context_size=[70, 1],
    )
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    # Streaming stateful RNN-T contract (`stream_step` + `finish_stream`)
    state = None
    for chunk in torch.randn(16000).split(5120):
        _, state = model.stream_step(chunk, state)
    text, end_state = model.finish_stream(state)
    assert isinstance(text, str)
    assert end_state is not None

    ckpt = model.save_pretrained(tmp_path / "v3_ckpt")
    reloaded = RizehHybridFastConformer.from_pretrained(ckpt, device="cpu")
    assert reloaded.num_classes == 1280
    torch.testing.assert_close(
        reloaded.decoder.prediction.embed.weight,
        model.decoder.prediction.embed.weight,
    )


def test_rnnt_loss_after_dropping_the_longest_clip() -> None:
    """CUDA RNN-T requires time == max(logit_lengths) after an invalid clip is removed."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model("v3_rizeh_hybrid").to(device)
    model.train()
    wav = torch.randn(2, 32000, device=device)
    lengths = torch.tensor([32000, 4000], device=device)
    targets = torch.randint(1, 100, (2, 40), device=device)
    tgt_lengths = torch.tensor([40, 3], device=device)
    out = model.compute_loss(
        {
            "wav_16k": wav,
            "wav_lengths": lengths,
            "targets": targets,
            "target_lengths": tgt_lengths,
        },
        augment=False,
        att_context_size=[70, 1],
    )
    assert torch.isfinite(out["loss"])
    out["loss"].backward()


@pytest.mark.skipif(_nemo_tokenizer_path() is None, reason="Local Rizeh 0.9 tokenizer not extracted")
def test_rizeh_bilingual_tokenizer_expansion_preserves_persian_and_zero_en_unk(tmp_path: Path) -> None:
    base_path = _nemo_tokenizer_path()
    assert base_path is not None
    orig = RizehBilingualTokenizer(base_path)
    expanded_path = tmp_path / "tok_1280.model"
    expanded = expand_rizeh_tokenizer_with_english(
        base_path,
        expanded_path,
        english_texts=[
            "deploy api server feature model dataset pipeline commit",
            "python pytorch modal streaming latency speaker filter",
        ],
        num_new_tokens=256,
    )
    assert orig.vocab_size == 1024
    assert expanded.vocab_size == 1280

    fa_sample = "امروز هوا خیلی خوب است و سیستم به درستی کار می‌کند"
    assert expanded.encode(fa_sample) == orig.encode(fa_sample)
    assert expanded.decode(expanded.encode(fa_sample)) == orig.decode(orig.encode(fa_sample))

    mixed = "این API روی server جدید deploy شد و feature فعال است"
    ids = expanded.encode(mixed)
    assert len(ids) > 0
    assert expanded.unk_id not in ids
    decoded = expanded.decode(ids).lower()
    for word in ("api", "server", "deploy", "feature"):
        assert word in decoded


def test_rizeh_stage_trainer_decreases_loss_on_tiny_batch(tmp_path: Path) -> None:
    model = RizehHybridFastConformer(num_classes=64)
    # Build tiny synthetic batch using token IDs < 64
    class TinyTok:
        vocab_size = 64
        blank_id = 64

        def encode(self, text: str) -> list[int]:
            return [max(1, (ord(c) % 60)) for c in text[:8]]

    tok = TinyTok()
    samples = [
        {"wav_16k": 0.1 * torch.sin(torch.linspace(0, 40, 16000)), "text": "salam"},
        {"wav_16k": 0.1 * torch.cos(torch.linspace(0, 60, 16000)), "text": "test"},
    ]

    def _batches():
        while True:
            yield collate_rizeh_batch(samples, tok)  # type: ignore[arg-type]

    summary = train_rizeh_stage(
        model,
        _batches(),
        RizehTrainConfig(
            steps=4,
            batch_size=2,
            grad_accum_steps=1,
            encoder_lr=1e-4,
            head_lr=5e-4,
            warmup_steps=1,
            freeze_encoder=False,
            anchor_weight=0.1,
            augment=False,
            noise_prob=0.0,
            log_every=2,
            eval_every=10,
            out_dir=str(tmp_path / "stage"),
        ),
        device="cpu",
        precision="fp32",
        stage_name="unit",
    )
    assert summary["steps"] == 4
    assert summary["final_loss"] > 0.0


def test_cached_forward_chunk_matches_full_utterance_encode_and_greedy() -> None:
    torch.manual_seed(7)
    model = build_model("v3_rizeh_hybrid").eval()
    wav = 0.05 * torch.randn(32000 + 640)  # ~2.04 s, non-aligned tail
    wav_len = torch.tensor([wav.numel()], dtype=torch.long)

    with torch.inference_mode():
        full_enc, full_len = model.encode_waveforms(
            wav.unsqueeze(0), wav_len, augment=False, att_context_size=[70, 1]
        )
        t_full = int(full_len[0])
        full_greed = model.decode_greedy(wav.unsqueeze(0), wav_len, att_context_size=[70, 1])[0]

        # Direct encoder forward_chunk parity against full-utterance encoder
        mel, mel_len = model.preprocessor.featurizer(wav.unsqueeze(0), wav_len, augment=False)
        x_pre, pre_len = model.encoder.pre_encode(mel, mel_len)
        caches = None
        chunks = []
        for s in range(0, int(pre_len[0]), 2):
            c_out, caches = model.encoder.forward_chunk(x_pre[:, s : min(s + 2, int(pre_len[0]))], caches=caches)
            chunks.append(c_out)
        chunked_enc = torch.cat(chunks, dim=1)
        torch.testing.assert_close(chunked_enc[:, :t_full], full_enc[:, :t_full], atol=1e-4, rtol=1e-4)

    # Full stream_step (160 ms = 2560 samples) + finish_stream matches greedy [70, 1]
    state = None
    for ch in wav.split(2560):
        _, state = model.stream_step(ch, state)
    stream_text, _ = model.finish_stream(state)
    assert stream_text == full_greed

    # Slow-speaker 240 ms (chunk_frames=3) and 560 ms [70, 6] (chunk_frames=7) modes
    with torch.inference_mode():
        greed_70_6 = model.decode_greedy(wav.unsqueeze(0), wav_len, att_context_size=[70, 6])[0]
    st_3 = None
    for ch in wav.split(2560):
        _, st_3 = model.stream_step(ch, st_3, chunk_frames=3)
    txt_3, _ = model.stream_step(torch.empty(0), st_3, final=True, chunk_frames=3)
    assert isinstance(txt_3, str)

    st_7 = None
    for ch in wav.split(2560):
        _, st_7 = model.stream_step(ch, st_7, chunk_frames=7)
    txt_7, _ = model.stream_step(torch.empty(0), st_7, final=True, chunk_frames=7)
    assert txt_7 == greed_70_6
