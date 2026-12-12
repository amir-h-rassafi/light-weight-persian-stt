"""Amir hybrid: 64M-cap RNN-T + CTC FastConformer."""

from pathlib import Path

import torch

from persian_stt.arch import ARCH_REGISTRY, load_arch_spec
from persian_stt.models import AmirHybrid, build_model
from persian_stt.models.fastconformer import FastConformerCTC
from persian_stt.models.rizeh_hybrid import expand_rizeh_to_amir

ROOT = Path(__file__).resolve().parents[1]


def test_amir_config_matches_registry_and_stays_under_64m() -> None:
    spec = load_arch_spec(ROOT / "configs" / "amir_hybrid.yaml")
    assert spec == ARCH_REGISTRY["amir_hybrid"]
    assert spec.vocab_size == 1024
    assert spec.d_model == 384
    assert spec.n_layers == 16
    assert spec.n_heads == 6

    model = build_model("amir_hybrid")
    assert isinstance(model, AmirHybrid)
    assert model.blank_idx == 1024
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    assert 60.0 <= params_m <= 64.0


def test_expand_keeps_trained_slice_and_zeros_new_channels() -> None:
    from persian_stt.models.rizeh_hybrid import RizehHybridFastConformer

    narrow = RizehHybridFastConformer(num_classes=1024)
    wide = AmirHybrid()
    expand_rizeh_to_amir(narrow, wide)
    src = narrow.state_dict()
    dst = wide.state_dict()
    copied = grown = 0
    for key, old in src.items():
        new = dst[key]
        if old.shape == new.shape:
            torch.testing.assert_close(new, old)
            copied += 1
            continue
        grown += 1
        if "pointwise_conv1" in key:
            half_old = old.shape[0] // 2
            half_new = new.shape[0] // 2
            if old.ndim == 1:
                torch.testing.assert_close(new[:half_old], old[:half_old])
                torch.testing.assert_close(new[half_new : half_new + half_old], old[half_old:])
            else:
                torch.testing.assert_close(new[:half_old, : old.shape[1]], old[:half_old])
                torch.testing.assert_close(new[half_new : half_new + half_old, : old.shape[1]], old[half_old:])
            continue
        slices = tuple(slice(0, n) for n in old.shape)
        torch.testing.assert_close(new[slices], old)
        if key.endswith(".weight") and "norm" in key:
            assert torch.all(new[old.shape[0] :] == 1)
        elif new.numel() > old.numel():
            mask = torch.ones_like(new, dtype=torch.bool)
            mask[slices] = False
            assert torch.all(new[mask] == 0)
    assert copied > 0 and grown > 0


def test_amir_loss_and_reload(tmp_path: Path) -> None:
    model = build_model("amir_hybrid")
    wav = torch.randn(1, 8000)
    out = model.compute_loss(
        {
            "wav_16k": wav,
            "wav_lengths": torch.tensor([8000]),
            "targets": torch.tensor([[3, 8, 12]]),
            "target_lengths": torch.tensor([3]),
        },
        augment=False,
        att_context_size=[8, 1],
    )
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    ckpt = model.save_pretrained(tmp_path / "amir")
    reloaded = FastConformerCTC.from_pretrained(ckpt, device="cpu")
    assert isinstance(reloaded, AmirHybrid)
    assert reloaded.spec.arch_id == "amir_hybrid"
    torch.testing.assert_close(reloaded.joint.enc.weight, model.joint.enc.weight)
