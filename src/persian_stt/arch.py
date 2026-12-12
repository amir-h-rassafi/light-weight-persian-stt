"""Versioned PyTorch architecture contract and registry for streaming STT."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml


@dataclass(frozen=True)
class ArchSpec:
    arch_id: str
    version: str
    locale: str
    license: str
    hf_target: str
    sample_rate: int
    n_mels: int
    subsampling_factor: int
    frame_stride_ms: int
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    streaming_chunk_ms: int
    conv_kernel: int = 9
    ffn_mult: int = 4
    bounded_streaming: bool = False
    right_context_ms: int = 0
    left_context_ms: int = 2560

    def estimate_params_m(self) -> float:
        """Design-count of FastConformer-CTC weights, in millions. Biases and norms are omitted."""
        d = self.d_model
        # 8x depthwise-separable conv subsampling + linear projection to d_model
        mel_out_bins = max(1, self.n_mels // self.subsampling_factor)
        subsampling_params = (2 + mel_out_bins) * (d * d) + 27 * d
        # Per block: two FFNs (4 * ffn_mult * d^2), gated attention (Q,K,V,gate,out), depthwise conv.
        ffn_params = 4 * self.ffn_mult * (d * d)
        mhsa_params = 5 * (d * d)
        conv_params = 3 * (d * d) + self.conv_kernel * d
        encoder_params = self.n_layers * (ffn_params + mhsa_params + conv_params)
        ctc_head_params = d * self.vocab_size
        total = subsampling_params + encoder_params + ctc_head_params
        return round(total / 1e6, 1)


# Same modules in fastconformer.py. Only width and depth change.
ARCH_REGISTRY: dict[str, ArchSpec] = {
    "v2_streaming_ctc": ArchSpec(
        arch_id="v2_streaming_ctc", version="2.0.0", locale="fa-IR+en", license="MIT",
        hf_target="amirrassafi/light-weight-persian-stt-v2",
        sample_rate=16000, n_mels=80, subsampling_factor=8, frame_stride_ms=80,
        vocab_size=512, d_model=352, n_layers=16, n_heads=4,
        streaming_chunk_ms=320, bounded_streaming=True, right_context_ms=160,
    ),
    # 20.0M. This is the model the Modal run trains.
    "v1_fastconformer_ctc": ArchSpec(
        arch_id="v1_fastconformer_ctc",
        version="1.0.0",
        locale="fa-IR+en",
        license="MIT",
        hf_target="amirrassafi/light-weight-persian-stt-v1",
        sample_rate=16000,
        n_mels=80,
        subsampling_factor=8,
        frame_stride_ms=80,
        vocab_size=1024,
        d_model=256,
        n_layers=12,
        n_heads=4,
        streaming_chunk_ms=160,
        conv_kernel=9,
        ffn_mult=4,
    ),
    # 58.9M. Same frontend, kernel, vocab, and 160 ms chunk.
    "v1_fastconformer_med": ArchSpec(
        arch_id="v1_fastconformer_med",
        version="1.1.0",
        locale="fa-IR+en",
        license="MIT",
        hf_target="amirrassafi/light-weight-persian-stt-v1-med",
        sample_rate=16000,
        n_mels=80,
        subsampling_factor=8,
        frame_stride_ms=80,
        vocab_size=1024,
        d_model=384,
        n_layers=16,
        n_heads=6,
        streaming_chunk_ms=160,
        conv_kernel=9,
        ffn_mult=4,
    ),
    # Cache-aware FastConformer-Hybrid (RNN-T + CTC). Architecture v3_rizeh_hybrid. Apache-2.0.
    "v3_rizeh_hybrid": ArchSpec(
        arch_id="v3_rizeh_hybrid",
        version="3.0.0",
        locale="fa-IR+en",
        license="Apache-2.0",
        hf_target="amirrassafi/light-weight-persian-stt-v3",
        sample_rate=16000,
        n_mels=80,
        subsampling_factor=8,
        frame_stride_ms=80,
        vocab_size=1280,
        d_model=256,
        n_layers=16,
        n_heads=4,
        streaming_chunk_ms=160,
        conv_kernel=9,
        ffn_mult=4,
        bounded_streaming=True,
        right_context_ms=80,
        left_context_ms=5600,
    ),
    # 114.6M. Cache-aware FastConformer-Hybrid (RNN-T + CTC). Architecture v4_koochik_hybrid. Apache-2.0.
    "v4_koochik_hybrid": ArchSpec(
        arch_id="v4_koochik_hybrid",
        version="4.0.0",
        locale="fa-IR+en",
        license="Apache-2.0",
        hf_target="amirrassafi/light-weight-persian-stt-v4-koochik",
        sample_rate=16000,
        n_mels=80,
        subsampling_factor=8,
        frame_stride_ms=80,
        vocab_size=1280,
        d_model=512,
        n_layers=17,
        n_heads=8,
        streaming_chunk_ms=160,
        conv_kernel=9,
        ffn_mult=4,
        bounded_streaming=True,
        right_context_ms=80,
        left_context_ms=5600,
    ),
    # 63.7M measured at vocab 1024. Cache-aware FastConformer-Hybrid (RNN-T + CTC).
    "amir_hybrid": ArchSpec(
        arch_id="amir_hybrid",
        version="1.0.0",
        locale="fa-IR+en",
        license="Apache-2.0",
        hf_target="amirrassafi/light-weight-persian-stt-amir",
        sample_rate=16000,
        n_mels=80,
        subsampling_factor=8,
        frame_stride_ms=80,
        vocab_size=1024,
        d_model=384,
        n_layers=16,
        n_heads=6,
        streaming_chunk_ms=160,
        conv_kernel=9,
        ffn_mult=4,
        bounded_streaming=True,
        right_context_ms=80,
        left_context_ms=5600,
    ),
}


def load_arch_spec(yaml_path: str | Path) -> ArchSpec:
    """Load and validate an ArchSpec from a YAML config file."""
    data = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    return ArchSpec(
        arch_id=data["arch_id"],
        version=str(data["version"]),
        locale=data["locale"],
        license=data["license"],
        hf_target=data["hf_target"],
        sample_rate=int(data["sample_rate"]),
        n_mels=int(data["n_mels"]),
        subsampling_factor=int(data["subsampling_factor"]),
        frame_stride_ms=int(data["frame_stride_ms"]),
        vocab_size=int(data["vocab_size"]),
        d_model=int(data["d_model"]),
        n_layers=int(data["n_layers"]),
        n_heads=int(data["n_heads"]),
        streaming_chunk_ms=int(data["streaming_chunk_ms"]),
        conv_kernel=int(data.get("conv_kernel", 9)),
        ffn_mult=int(data.get("ffn_mult", 4)),
        bounded_streaming=bool(data.get("bounded_streaming", False)),
        right_context_ms=int(data.get("right_context_ms", 0)),
        left_context_ms=int(data.get("left_context_ms", 2560)),
    )


class BaseSTT(torch.nn.Module, ABC):
    """Shared PyTorch contract decoupling data/eval pipelines from model versions."""

    spec: ArchSpec

    def finish_stream(self, state: Any) -> tuple[str, Any]:
        """Flush buffered audio at an utterance boundary."""
        return self.stream_step(torch.empty(0), state)

    @abstractmethod
    def compute_loss(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Compute training loss dictionary (must include 'loss')."""

    @abstractmethod
    def decode_greedy(self, wav_16k: torch.Tensor, lengths: torch.Tensor) -> list[str]:
        """Run offline greedy CTC decoding on 16 kHz mono waveforms."""

    @abstractmethod
    def stream_step(
        self, chunk_16k: torch.Tensor, state: Any | None = None
    ) -> tuple[str, Any]:
        """Process one streaming 16 kHz audio chunk and return incremental text + state."""
