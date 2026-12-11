"""Phase 1 setup tests: hardware detection, v1 STT config consistency, and CUDA BF16 CTC."""

from pathlib import Path

import pytest
import torch

from persian_stt.arch import ARCH_REGISTRY, load_arch_spec
from persian_stt.hardware import detect_hardware

ROOT = Path(__file__).resolve().parents[1]


def test_hardware_detection() -> None:
    hw = detect_hardware()
    assert hw.cpu_count >= 1
    assert hw.num_workers in (1, 2)
    if torch.cuda.is_available():
        assert hw.device == "cuda:0"
        assert hw.vram_gb > 0
        assert hw.precision in ("bf16", "fp16")


def test_v1_fastconformer_config_matches_registry() -> None:
    spec = load_arch_spec(ROOT / "configs" / "v1_fastconformer_ctc.yaml")
    assert spec == ARCH_REGISTRY["v1_fastconformer_ctc"]
    assert spec.locale == "fa-IR"
    assert spec.sample_rate == 16000
    assert spec.vocab_size == 512
    assert spec.frame_stride_ms == 80


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_bf16_ctc_forward_backward() -> None:
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    proj = torch.nn.Linear(256, 512, device="cuda", dtype=dtype)
    feats = torch.randn(2, 16, 256, device="cuda", dtype=dtype)
    log_probs = proj(feats).log_softmax(dim=-1).transpose(0, 1).float()
    targets = torch.randint(1, 512, (2, 5), device="cuda", dtype=torch.long)
    loss = torch.nn.CTCLoss(blank=0, zero_infinity=True)(
        log_probs,
        targets,
        torch.full((2,), 16, device="cuda", dtype=torch.long),
        torch.full((2,), 5, device="cuda", dtype=torch.long),
    )
    loss.backward()
    assert proj.weight.grad is not None
    assert torch.isfinite(proj.weight.grad).all()
