"""Phase 3 tests: FastConformerCTC param math, strict chunk causality, train loop, and checkpoint roundtrip."""

from pathlib import Path

import torch

from persian_stt.arch import ARCH_REGISTRY
from persian_stt.data import train_bilingual_tokenizer
from persian_stt.models import FastConformerCTC, build_model
from persian_stt.training import TrainConfig, collate_ctc_batch, train_loop


def test_fastconformer_param_count_matches_spec() -> None:
    spec = ARCH_REGISTRY["v1_fastconformer_ctc"]
    model = build_model("v1_fastconformer_ctc")
    actual_m = sum(p.numel() for p in model.parameters()) / 1e6
    assert abs(actual_m - spec.estimate_params_m()) <= 0.6


def test_fastconformer_chunk_streaming_is_strictly_causal() -> None:
    model = build_model("v1_fastconformer_ctc").eval()
    torch.manual_seed(0)
    mel_a = torch.randn(1, 80, 128)
    mel_b = mel_a.clone()
    mel_b[:, :, 64:] = torch.randn(1, 80, 64)  # Change all future frames at/after t_mel=64
    lengths = torch.tensor([128])

    with torch.inference_mode():
        logits_a, _ = model.encode_features(mel_a, lengths, chunk_frames=2)
        logits_b, _ = model.encode_features(mel_b, lengths, chunk_frames=2)

    # First 8 encoder frames (t_enc 0..7 -> chunks 0..3 -> t_mel <= 56) must be untouched
    assert torch.allclose(logits_a[:, :8, :], logits_b[:, :8, :], atol=1e-6)


def test_train_loop_resume_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    corpus = ["باید قبل از deadline فیکسش کنیم", "این سند آماده است"] * 10
    tok = train_bilingual_tokenizer(corpus, tmp_path / "spm", vocab_size=128)
    spec = ARCH_REGISTRY["v1_fastconformer_ctc"]
    tiny_spec = type(spec)(**{**spec.__dict__, "d_model": 64, "n_layers": 2, "n_heads": 2, "vocab_size": tok.vocab_size})
    model = FastConformerCTC(tiny_spec, tokenizer=tok)

    wav = torch.sin(2 * torch.pi * 220 * torch.arange(16000) / 16000) * 0.2
    sample = {"wav_16k": wav, "text": "این سند آماده است"}

    def _batches():
        while True:
            yield collate_ctc_batch([sample, sample], tok)

    out_dir = tmp_path / "ckpts"
    summary1 = train_loop(
        model,
        _batches(),
        TrainConfig(steps=3, batch_size=2, lr=2e-3, warmup_steps=1, augment=False, log_every=3, save_every=3, out_dir=str(out_dir)),
        device="cpu",
        precision="fp32",
    )
    assert summary1["final_loss"] > 0

    # Resume to step 6
    summary2 = train_loop(
        FastConformerCTC(tiny_spec, tokenizer=tok),
        _batches(),
        TrainConfig(steps=6, batch_size=2, lr=2e-3, warmup_steps=1, augment=False, log_every=3, save_every=3, out_dir=str(out_dir), resume_dir=str(out_dir / "latest")),
        device="cpu",
        precision="fp32",
    )
    assert summary2["final_loss"] <= summary1["final_loss"] + 1.0

    reloaded = FastConformerCTC.from_pretrained(out_dir / "latest", device="cpu").eval()
    t_orig, _ = model.eval().stream_step(wav)
    t_reload, _ = reloaded.stream_step(wav)
    assert isinstance(t_orig, str) and isinstance(t_reload, str)
    assert t_reload == FastConformerCTC.from_pretrained(out_dir / "latest", device="cpu").eval().stream_step(wav)[0]


def test_shuffled_batches_keeps_tail_and_empty_transcripts(tmp_path: Path):
    from persian_stt.training.trainer import shuffled_batches
    tok = train_bilingual_tokenizer(['سلام دنیا'] * 4, tmp_path / 'tok', 128)
    samples = [{'wav_16k': torch.ones(1600 + i), 'text': ''} for i in range(5)]
    batches = list(shuffled_batches(iter(samples), tok, batch_size=2, buffer_size=4))
    assert sum(len(b['wav_lengths']) for b in batches) == 5
    assert all((b['target_lengths'] == 0).all() for b in batches)


def test_empty_probe_stops_training_and_saves(tmp_path: Path, monkeypatch):
    from dataclasses import replace

    from persian_stt.models.streaming import StreamingCTC
    spec = replace(ARCH_REGISTRY['v2_streaming_ctc'], d_model=32, n_layers=1, vocab_size=8)
    model = StreamingCTC(spec)
    monkeypatch.setattr(model, 'decode_greedy', lambda *a, **k: [''])
    wav = torch.randn(1600)
    batch = {'wav_16k': wav[None], 'wav_lengths': torch.tensor([1600]),
             'targets': torch.tensor([[2]]), 'target_lengths': torch.tensor([1])}
    def batches():
        while True:
            yield batch
    summary = train_loop(model, batches(), TrainConfig(
        steps=5, log_every=1, save_every=5, out_dir=str(tmp_path),
        stop_on_empty=True, augment=False,
    ), device='cpu', eval_sample={'wav_16k': wav, 'text': 'سلام'})
    assert summary['steps'] == 1
    assert summary['stop_reason'] == 'empty_probe'
    assert torch.load(tmp_path / 'latest/trainer_state.pt', weights_only=True)['step'] == 1
