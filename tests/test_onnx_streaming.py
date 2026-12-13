"""Tests for stateful ONNX + dynamic INT8 streaming export and parity."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from persian_stt.arch import ARCH_REGISTRY
from persian_stt.models.onnx_streaming import (
    OnnxHybridStream,
    compute_log_mel_numpy,
    export_hybrid_to_onnx,
)
from persian_stt.models.rizeh_hybrid import RizehHybridFastConformer


def _tiny_hybrid() -> RizehHybridFastConformer:
    torch.manual_seed(7)
    spec = replace(
        ARCH_REGISTRY["v3_rizeh_hybrid"],
        d_model=32,
        n_layers=2,
        n_heads=2,
        conv_kernel=5,
        ffn_mult=2,
        vocab_size=24,
    )
    return RizehHybridFastConformer(spec=spec, num_classes=24, dropout=0.0).eval()


def test_onnx_log_mel_matches_pytorch_featurizer(tmp_path: Path) -> None:
    model = _tiny_hybrid()
    cfg = export_hybrid_to_onnx(model, tmp_path / "onnx", quantize_int8=False, left_ctx=8, max_chunk=4)
    assert (tmp_path / "onnx" / "streaming_config.json").exists()
    assert cfg["vocab_size"] == 24

    fb = model.preprocessor.featurizer.fb.squeeze(0).numpy()
    win = model.preprocessor.featurizer.window.numpy()

    for n_samples in (1600, 3840, 6500):
        wav = 0.2 * torch.randn(n_samples)
        with torch.no_grad():
            pt_mel, pt_len = model.preprocessor.featurizer(
                wav.unsqueeze(0), torch.tensor([n_samples]), augment=False
            )
        np_mel, np_len = compute_log_mel_numpy(wav.numpy(), fb, win)
        assert int(pt_len[0]) == np_len
        assert float(np.max(np.abs(pt_mel.numpy() - np_mel))) < 1e-4


def test_onnx_fp32_encoder_and_stream_match_pytorch(tmp_path: Path) -> None:
    model = _tiny_hybrid()
    out_dir = tmp_path / "onnx"
    cfg = export_hybrid_to_onnx(model, out_dir, quantize_int8=True, left_ctx=16, max_chunk=4)
    assert (out_dir / "encoder_step.int8.onnx").exists()
    assert cfg["int8_bundle_mb"] < cfg["fp32_bundle_mb"]

    eng = OnnxHybridStream(out_dir, use_int8=False, threads=1)
    assert eng.using_int8 is False

    # Compare encoder_step directly against PyTorch encoder.forward_chunk + joint.enc
    caches = None
    k_c = eng._init_state()["k_cache"]
    v_c = eng._init_state()["v_cache"]
    conv_c = eng._init_state()["conv_cache"]
    c_len = np.array([0], dtype=np.int64)
    for _ in range(3):
        x_chunk = torch.randn(1, 2, 32)
        with torch.no_grad():
            pt_out, caches = model.encoder.forward_chunk(x_chunk, caches=caches, left_ctx=16)
            pt_proj = model.joint.enc(pt_out).numpy()
        onx_proj, k_c, v_c, conv_c, c_len = eng.enc_sess.run(
            None,
            {
                "x_pre": x_chunk.numpy().astype(np.float32),
                "k_cache": k_c,
                "v_cache": v_c,
                "conv_cache": conv_c,
                "cache_len": c_len,
            },
        )
        np.testing.assert_allclose(onx_proj, pt_proj, atol=1e-4, rtol=1e-4)

    # Full stream_step + finish_stream parity
    wav = 0.25 * torch.randn(16000)
    pt_st = onx_st = None
    for i in range(0, wav.numel(), 2560):
        chunk = wav[i : i + 2560]
        _, pt_st = model.stream_step(chunk, pt_st, chunk_frames=2)
        _, onx_st = eng.stream_step(chunk, onx_st, chunk_frames=2)
    _, pt_st = model.finish_stream(pt_st, chunk_frames=2)
    _, onx_st = eng.finish_stream(onx_st, chunk_frames=2)
    assert pt_st["tokens"] == onx_st["tokens"]


def test_onnx_int8_streaming_runs_cleanly(tmp_path: Path) -> None:
    model = _tiny_hybrid()
    out_dir = tmp_path / "onnx_int8"
    export_hybrid_to_onnx(model, out_dir, quantize_int8=True, left_ctx=16, max_chunk=4)

    eng = OnnxHybridStream(out_dir, use_int8=True, threads=1)
    assert eng.using_int8 is True
    wav = 0.2 * torch.randn(9600)
    st = None
    for i in range(0, wav.numel(), 2560):
        txt, st = eng.stream_step(wav[i : i + 2560], st, chunk_frames=2)
        assert isinstance(txt, str)
    fin, st = eng.finish_stream(st, chunk_frames=2)
    assert isinstance(fin, str)
    assert st is not None
