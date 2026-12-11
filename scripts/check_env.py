"""Verify Python, PyTorch CUDA/BF16, CTCLoss, system RAM, and active v1 STT architecture."""

from pathlib import Path

import torch

from persian_stt.arch import ARCH_REGISTRY, load_arch_spec
from persian_stt.hardware import detect_hardware

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    hw = detect_hardware()
    spec = load_arch_spec(ROOT / "configs" / "v1_fastconformer_ctc.yaml")
    assert spec == ARCH_REGISTRY[spec.arch_id]

    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    print(f"Device: {hw.device} ({hw.gpu_name}, {hw.vram_gb} GiB VRAM, BF16={hw.bf16_supported})")
    print(f"Host RAM: {hw.ram_free_gb}/{hw.ram_total_gb} GiB free | CPUs: {hw.cpu_count}")
    print(
        f"Recommended local settings: precision={hw.precision}, "
        f"grad_checkpointing={hw.grad_checkpointing}, num_workers={hw.num_workers}"
    )
    print(
        f"Architecture: {spec.arch_id} v{spec.version} ({spec.locale}, ~{spec.estimate_params_m()}M) "
        f"-> {spec.hf_target} | {spec.n_layers}L d={spec.d_model} vocab={spec.vocab_size} "
        f"chunk={spec.streaming_chunk_ms}ms"
    )

    if hw.ram_free_gb > 0 and hw.ram_free_gb < 4.0:
        print("Warning: low free system RAM (<4 GiB); keep num_workers=1 locally.")

    if torch.cuda.is_available():
        dtype = torch.bfloat16 if hw.bf16_supported else torch.float16
        proj = torch.nn.Linear(spec.d_model, spec.vocab_size, device="cuda", dtype=dtype)
        feats = torch.randn(2, 20, spec.d_model, device="cuda", dtype=dtype)
        log_probs = proj(feats).log_softmax(dim=-1).transpose(0, 1).float()
        targets = torch.randint(1, spec.vocab_size, (2, 6), device="cuda", dtype=torch.long)
        input_lengths = torch.full((2,), 20, device="cuda", dtype=torch.long)
        target_lengths = torch.full((2,), 6, device="cuda", dtype=torch.long)
        loss = torch.nn.CTCLoss(blank=0, zero_infinity=True)(
            log_probs, targets, input_lengths, target_lengths
        )
        loss.backward()
        print(
            f"CUDA {hw.precision.upper()} CTC forward+backward check: PASSED "
            f"(loss={loss.item():.4f})"
        )


if __name__ == "__main__":
    main()
