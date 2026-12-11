"""Phase 1 setup tests: hardware, v1/v1.1 STT configs, param math, README sync, CUDA BF16 CTC."""

from pathlib import Path

import pytest
import torch

from persian_stt.arch import ARCH_REGISTRY, load_arch_spec
from persian_stt.hardware import detect_hardware
from persian_stt.tracker import build_synced_readme, load_runs

ROOT = Path(__file__).resolve().parents[1]


def test_hardware_detection() -> None:
    hw = detect_hardware()
    assert hw.cpu_count >= 1
    assert hw.num_workers in (1, 2)
    if torch.cuda.is_available():
        assert hw.device == "cuda:0"
        assert hw.vram_gb > 0
        assert hw.precision in ("bf16", "fp16")


def test_arch_configs_match_registry_and_param_math() -> None:
    small = load_arch_spec(ROOT / "configs" / "v1_fastconformer_ctc.yaml")
    med = load_arch_spec(ROOT / "configs" / "v1_fastconformer_med.yaml")

    assert small == ARCH_REGISTRY["v1_fastconformer_ctc"]
    assert med == ARCH_REGISTRY["v1_fastconformer_med"]

    for spec in (small, med):
        assert spec.locale == "fa-IR+en"
        assert spec.sample_rate == 16000
        assert spec.vocab_size == 1024
        assert spec.frame_stride_ms == 80

    assert 18.0 <= small.estimate_params_m() <= 23.0
    assert 55.0 <= med.estimate_params_m() <= 63.0


def test_readme_metrics_table_in_sync() -> None:
    readme_text = (ROOT / "README.md").read_text(encoding="utf-8")
    runs = load_runs(ROOT / "experiments" / "runs.jsonl")
    assert len(runs) >= 2
    assert readme_text == build_synced_readme(readme_text, runs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_bf16_ctc_forward_backward() -> None:
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    proj = torch.nn.Linear(256, 1024, device="cuda", dtype=dtype)
    feats = torch.randn(2, 16, 256, device="cuda", dtype=dtype)
    log_probs = proj(feats).log_softmax(dim=-1).transpose(0, 1).float()
    targets = torch.randint(1, 1024, (2, 5), device="cuda", dtype=torch.long)
    loss = torch.nn.CTCLoss(blank=0, zero_infinity=True)(
        log_probs,
        targets,
        torch.full((2,), 16, device="cuda", dtype=torch.long),
        torch.full((2,), 5, device="cuda", dtype=torch.long),
    )
    loss.backward()
    assert proj.weight.grad is not None
    assert torch.isfinite(proj.weight.grad).all()
