"""Hardware detection for local 6 GB GPU vs cloud training profiles."""

import os
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class HardwareInfo:
    device: str
    gpu_name: str
    vram_gb: float
    bf16_supported: bool
    cpu_count: int
    ram_total_gb: float
    ram_free_gb: float
    precision: str
    grad_checkpointing: bool
    num_workers: int


def _read_linux_ram_gb() -> tuple[float, float]:
    """Read total and available system memory from /proc/meminfo."""
    total_kb = avail_kb = 0
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
    except OSError:
        return 0.0, 0.0
    kb_to_gib = 1024 * 1024
    return round(total_kb / kb_to_gib, 2), round(avail_kb / kb_to_gib, 2)


def detect_hardware() -> HardwareInfo:
    """Detect local GPU/VRAM and host RAM to pick safe PyTorch defaults."""
    ram_total_gb, ram_free_gb = _read_linux_ram_gb()
    cpu_count = os.cpu_count() or 1

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024**3), 2)
        bf16_supported = bool(torch.cuda.is_bf16_supported())
        precision = "bf16" if bf16_supported else "fp16"
        return HardwareInfo(
            device="cuda:0",
            gpu_name=props.name,
            vram_gb=vram_gb,
            bf16_supported=bf16_supported,
            cpu_count=cpu_count,
            ram_total_gb=ram_total_gb,
            ram_free_gb=ram_free_gb,
            precision=precision,
            grad_checkpointing=vram_gb < 8.0,
            num_workers=1 if ram_free_gb < 4.0 else 2,
        )

    return HardwareInfo(
        device="cpu",
        gpu_name="none",
        vram_gb=0.0,
        bf16_supported=False,
        cpu_count=cpu_count,
        ram_total_gb=ram_total_gb,
        ram_free_gb=ram_free_gb,
        precision="fp32",
        grad_checkpointing=False,
        num_workers=1,
    )
