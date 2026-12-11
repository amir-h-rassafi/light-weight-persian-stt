"""Whole-waveform causality and transport behavior, including the frontend."""
from dataclasses import replace

import pytest
import torch

from persian_stt.arch import ARCH_REGISTRY, load_arch_spec
from persian_stt.models import FastConformerCTC, build_model
from persian_stt.models.streaming import CausalLogMel, StreamingCTC


def tiny_model():
    torch.manual_seed(42)
    spec = replace(ARCH_REGISTRY['v2_streaming_ctc'], d_model=32, n_layers=2,
                   vocab_size=16, left_context_ms=320)
    return StreamingCTC(spec, dropout=0).eval()


def test_config_and_parameter_budget():
    from pathlib import Path
    spec = load_arch_spec(Path(__file__).parents[1] / 'configs/v2_streaming_ctc.yaml')
    assert spec == ARCH_REGISTRY['v2_streaming_ctc']
    model = build_model('v2_streaming_ctc')
    assert 47e6 < sum(p.numel() for p in model.parameters()) < 50e6


def test_frontend_does_not_depend_on_future_or_padding():
    torch.manual_seed(1)
    frontend = CausalLogMel()
    wav = torch.randn(1, 16000)
    padded = torch.nn.functional.pad(wav, (0, 16000))
    assert torch.allclose(frontend(wav), frontend(padded)[..., :100], atol=1e-5)
    changed = wav.clone()
    changed[:, 7680:] = 10 * torch.randn_like(changed[:, 7680:])
    assert torch.allclose(frontend(wav)[..., :48], frontend(changed)[..., :48], atol=1e-5)


def test_whole_encoder_has_480ms_bound_and_audio_sensitivity():
    model = tiny_model()
    wav = torch.randn(1, 16000)
    changed = wav.clone()
    changed[:, 7680:] = torch.randn_like(changed[:, 7680:])
    with torch.inference_mode():
        a, _ = model.encode_waveforms(wav, torch.tensor([16000]), chunk_frames=4)
        b, _ = model.encode_waveforms(changed, torch.tensor([16000]), chunk_frames=4)
        c, _ = model.encode_waveforms(wav.flip(-1), torch.tensor([16000]), chunk_frames=4)
    assert torch.allclose(a[:, :4], b[:, :4], atol=1e-5)
    assert not torch.allclose(a, c, atol=1e-4)


def test_stream_matches_offline_across_overlap_tail_and_context_eviction():
    model = tiny_model()
    wav = torch.randn(99713)
    with torch.inference_mode():
        logits, lengths = model.encode_waveforms(wav[None], torch.tensor([len(wav)]), chunk_frames=4)
    expected = model._ids_to_text(logits[0, :lengths[0]].argmax(-1).tolist())
    state = None
    for end in range(1000, len(wav) + 1000, 1000):
        start = max(0, end - 1300)
        text, state = model.stream_step(wav[start:min(end, len(wav))], state, start_sample=start)
        assert state['wav_buf'].numel() < (4 + 4 + 2 + 3) * 1280
    text, state = model.finish_stream(state)
    assert text == expected
    assert state['next_frame'] == int(lengths[0])
    assert model.finish_stream(state)[0] == text
    assert state['wav_buf'].numel() == 0
    with pytest.raises(ValueError, match='finalized'):
        model.stream_step(wav[:1], state)
    with pytest.raises(ValueError, match='gap'):
        model.stream_step(wav[:1], start_sample=100)


def test_ctc_merge_keeps_repeats_separated_by_blank():
    model = tiny_model()
    state = {'tokens': [], 'previous_token': 0}
    model._commit_ids([2, 2], state)
    model._commit_ids([2, 0, 2, 3], state)
    assert state['tokens'] == [2, 2, 3]


def test_impossible_ctc_is_error_and_silence_is_valid():
    model = tiny_model()
    batch = {'wav_16k': torch.randn(1, 1280), 'wav_lengths': torch.tensor([1280]),
             'targets': torch.tensor([[2, 2]]), 'target_lengths': torch.tensor([2])}
    with pytest.raises(ValueError, match='Impossible CTC'):
        model.compute_loss(batch, augment=False)
    batch['targets'] = torch.zeros(1, 0, dtype=torch.long)
    batch['target_lengths'] = torch.tensor([0])
    assert torch.isfinite(model.compute_loss(batch, augment=False)['loss'])


def test_checkpoint_dispatch(tmp_path):
    model = tiny_model()
    model.save_pretrained(tmp_path)
    loaded = FastConformerCTC.from_pretrained(tmp_path)
    assert isinstance(loaded, StreamingCTC)
    assert loaded.spec == model.spec
