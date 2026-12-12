"""Streaming FastConformer-CTC. Read top to bottom; that is the forward pass.

    16 kHz wave
      -> log-mel, 10 ms hop, 80 bins          LogMelSpecAugment
      -> 3 causal stride-2 convs (8x)         CausalConvSubsampling8x
      -> N FastConformer blocks               FastConformerBlock
      -> linear over the 1,024 CTC tokens     ctc_head

One encoder frame is 80 ms. A streaming chunk is 160 ms, which is 2 frames.
CTC blank is token 0. Shapes are the v1_fastconformer_ctc run (d_model 256,
12 layers, 4 heads). v1_fastconformer_med uses the same modules at 384 / 16 / 6.
Diagram: ARCHITECTURE.md in this directory.
"""

import shutil
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import load_file, save_file
from torch import nn

from persian_stt.arch import ARCH_REGISTRY, ArchSpec, BaseSTT, load_arch_spec
from persian_stt.data.audio import LogMelSpecAugment
from persian_stt.data.tokenizer import BilingualCTCTokenizer

# --- 1. Subsampling: 10 ms mel frames -> 80 ms encoder frames ---------------

class CausalConvSubsampling8x(nn.Module):
    """Three stride-2 convolutions. Time is left-padded so each frame sees no future audio.

    Stage 1 is a full conv. Stages 2 and 3 are depthwise then pointwise.
    80 mel bins / 8 = 10 bins, flattened and projected to d_model.
    """

    def __init__(self, n_mels: int, d_model: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, d_model, kernel_size=3, stride=2)
        self.dw2 = nn.Conv2d(d_model, d_model, kernel_size=3, stride=2, groups=d_model)
        self.pw2 = nn.Conv2d(d_model, d_model, kernel_size=1)
        self.dw3 = nn.Conv2d(d_model, d_model, kernel_size=3, stride=2, groups=d_model)
        self.pw3 = nn.Conv2d(d_model, d_model, kernel_size=1)
        self.out_proj = nn.Linear((n_mels // 8) * d_model, d_model)

    @staticmethod
    def output_lengths(mel_lengths: torch.Tensor) -> torch.Tensor:
        # Matches kernel 3, stride 2, time pad (2, 0): floor((L + 1) / 2) per stage.
        out = mel_lengths
        for _ in range(3):
            out = ((out + 1) // 2).clamp_min(1)
        return out

    def forward(self, mel_bft: torch.Tensor) -> torch.Tensor:
        # (B, F, T) -> (B, 1, T, F). Pad is (freq_left, freq_right, time_left, time_right).
        x = mel_bft.transpose(1, 2).unsqueeze(1)
        x = F.silu(self.conv1(F.pad(x, (1, 1, 2, 0))))
        x = F.silu(self.pw2(self.dw2(F.pad(x, (1, 1, 2, 0)))))
        x = F.silu(self.pw3(self.dw3(F.pad(x, (1, 1, 2, 0)))))
        b, c, t, f = x.shape
        return self.out_proj(x.permute(0, 2, 1, 3).reshape(b, t, c * f))


# --- 2. Attention: RoPE, then a sigmoid gate on the attention output --------

def _apply_rope(x: torch.Tensor) -> torch.Tensor:
    """Rotary positions on (B, H, T, D). The first D/2 dims rotate with the second D/2."""
    _, _, t, d = x.shape
    half = d // 2
    pos = torch.arange(t, device=x.device, dtype=torch.float32)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    angles = torch.outer(pos, inv_freq)
    cos = angles.cos().to(x.dtype)[None, None, :, :]
    sin = angles.sin().to(x.dtype)[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class GatedRoPEMHSA(nn.Module):
    """Pre-norm attention. The mask decides whether a frame can see the future.

    Q, K, V, the sigmoid gate, and the output projection are five d_model x d_model matrices.
    head_dim must be even because RoPE splits it in half.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0 or (d_model // n_heads) % 2 != 0:
            raise ValueError(f"d_model={d_model} must give even head_dim for n_heads={n_heads}")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.gate_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        h_in = self.norm(x)
        q = self.q_proj(h_in).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h_in).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h_in).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        q, k = _apply_rope(q), _apply_rope(k)
        drop_p = self.dropout if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p)
        attn = attn.transpose(1, 2).reshape(b, t, d)
        # Per-dimension gate, applied before the output projection.
        gated = attn * torch.sigmoid(self.gate_proj(h_in))
        return self.out_proj(gated)


# --- 3. Local convolution and the two feed-forward halves -------------------

class CausalConvModule(nn.Module):
    """GLU, then a depthwise conv that only looks left. Kernel 9 sees 8 past frames (640 ms)."""

    def __init__(self, d_model: int, kernel_size: int = 9, dropout: float = 0.1) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, 2 * d_model)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, groups=d_model)
        self.dw_norm = nn.LayerNorm(d_model)
        self.pw2 = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.glu(self.pw1(self.norm(x)), dim=-1)
        h = h.transpose(1, 2)
        # Left pad only: the kernel's right edge sits on the current frame.
        h = self.dw(F.pad(h, (self.kernel_size - 1, 0)))
        h = F.silu(self.dw_norm(h.transpose(1, 2)))
        return self.drop(self.pw2(h))


class MacaronFFN(nn.Module):
    """Expand by ffn_mult (4), SiLU, project back. The block adds this at half scale."""
    def __init__(self, d_model: int, ffn_mult: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_mult * d_model)
        self.fc2 = nn.Linear(ffn_mult * d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.silu(self.fc1(self.norm(x))))
        return self.drop(self.fc2(h))


# --- 4. One block, then the mask that limits how far attention looks --------

class FastConformerBlock(nn.Module):
    """Macaron order: half-FFN, attention, causal conv, half-FFN, LayerNorm.

    The two 0.5 scales make the feed-forward pair count as one full residual.
    """
    def __init__(
        self, d_model: int, n_heads: int, conv_kernel: int = 9, ffn_mult: int = 4, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.ffn1 = MacaronFFN(d_model, ffn_mult=ffn_mult, dropout=dropout)
        self.mhsa = GatedRoPEMHSA(d_model, n_heads=n_heads, dropout=dropout)
        self.conv = CausalConvModule(d_model, kernel_size=conv_kernel, dropout=dropout)
        self.ffn2 = MacaronFFN(d_model, ffn_mult=ffn_mult, dropout=dropout)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        x = x + self.mhsa(x, attn_mask=attn_mask)
        x = x + self.conv(x)
        x = x + 0.5 * self.ffn2(x)
        return self.final_norm(x)


def build_chunk_causal_mask(
    seq_len: int,
    lengths: torch.Tensor,
    chunk_frames: int | None,
    left_context_frames: int = 32,
) -> torch.Tensor:
    """Boolean SDPA mask, shape (B, 1, T, T). True means the query may use that key.

    chunk_frames is None: only padding is hidden, so attention sees the whole clip.
    chunk_frames is set: a query sees its own chunk and earlier ones, and only
    left_context_frames back. 32 frames at 80 ms is 2.56 s. Training picks this
    at random; eval and the microphone path pass 2 (one 160 ms chunk).
    """
    device = lengths.device
    idx = torch.arange(seq_len, device=device)
    valid_k = idx[None, :] < lengths[:, None]  # (B, T)
    mask = valid_k[:, None, None, :].expand(-1, 1, seq_len, seq_len).clone()

    if chunk_frames is not None and chunk_frames > 0:
        q_chunk = idx[:, None] // chunk_frames
        k_chunk = idx[None, :] // chunk_frames
        causal_chunk = k_chunk <= q_chunk
        left_bound = (idx[:, None] - idx[None, :]) <= left_context_frames
        chunk_ok = causal_chunk & left_bound
        mask = mask & chunk_ok[None, None, :, :]

    # Ensure key 0 is unmasked if a sequence has length 0 so softmax never yields NaN
    mask[:, :, :, 0] = True
    return mask


# --- 5. Full network: frontend, stack, CTC head, greedy decode --------------

class FastConformerCTC(BaseSTT):
    """Log-mel frontend, causal subsampling, the block stack, and a CTC linear head."""

    def __init__(
        self,
        spec: ArchSpec,
        tokenizer: BilingualCTCTokenizer | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.tokenizer = tokenizer
        self.frontend = LogMelSpecAugment(sample_rate=spec.sample_rate, n_mels=spec.n_mels)
        self.subsampling = CausalConvSubsampling8x(spec.n_mels, spec.d_model)
        self.layers = nn.ModuleList(
            [
                FastConformerBlock(
                    d_model=spec.d_model,
                    n_heads=spec.n_heads,
                    conv_kernel=spec.conv_kernel,
                    ffn_mult=spec.ffn_mult,
                    dropout=dropout,
                )
                for _ in range(spec.n_layers)
            ]
        )
        self.ctc_head = nn.Linear(spec.d_model, spec.vocab_size)
        # 160 ms / 80 ms = 2 encoder frames per live chunk.
        self.stream_chunk_frames = max(1, spec.streaming_chunk_ms // spec.frame_stride_ms)

    def encode_features(
        self,
        mel_bft: torch.Tensor,
        mel_lengths: torch.Tensor,
        *,
        chunk_frames: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run 8x causal subsampling + FastConformer blocks + CTC head on Log-Mel inputs."""
        x = self.subsampling(mel_bft)
        enc_lengths = self.subsampling.output_lengths(mel_lengths).clamp(max=x.shape[1])
        mask = build_chunk_causal_mask(x.shape[1], enc_lengths, chunk_frames=chunk_frames)
        for layer in self.layers:
            x = layer(x, attn_mask=mask)
        return self.ctc_head(x), enc_lengths

    def encode_waveforms(
        self,
        wav_16k: torch.Tensor,
        wav_lengths: torch.Tensor,
        *,
        augment: bool = False,
        chunk_frames: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mel = self.frontend(wav_16k, augment=augment)
        mel_lengths = ((wav_lengths // 160) + 1).clamp(min=1, max=mel.shape[-1])
        return self.encode_features(mel, mel_lengths, chunk_frames=chunk_frames)

    def compute_loss(
        self, batch: dict[str, torch.Tensor], *, augment: bool = True, chunk_frames: int | None = None
    ) -> dict[str, torch.Tensor]:
        logits, enc_lengths = self.encode_waveforms(
            batch["wav_16k"], batch["wav_lengths"], augment=augment, chunk_frames=chunk_frames
        )
        targets, target_lengths = batch["targets"], batch["target_lengths"]
        positions = torch.arange(targets.shape[1], device=targets.device)[None, :]
        valid_targets = positions < target_lengths[:, None]
        if ((targets <= 0) | (targets >= self.spec.vocab_size))[valid_targets].any():
            raise ValueError("CTC targets must be nonblank IDs inside the model vocabulary")
        repeats = ((targets[:, 1:] == targets[:, :-1]) & valid_targets[:, 1:]).sum(1)
        required = target_lengths + repeats
        if (required > enc_lengths).any():
            raise ValueError(
                f"Impossible CTC alignment: frames={enc_lengths.tolist()}, "
                f"required (tokens + repeats)={required.tolist()}. Use intact clips or fewer tokens."
            )
        # Do not silently turn impossible alignments into zero loss and zero gradients.
        log_probs = logits.float().log_softmax(dim=-1).transpose(0, 1)
        loss = F.ctc_loss(
            log_probs,
            batch["targets"],
            enc_lengths,
            batch["target_lengths"],
            blank=0,
            zero_infinity=False,
        )
        frames = torch.arange(logits.shape[1], device=logits.device)[None, :] < enc_lengths[:, None]
        blank_fraction = (logits.detach().argmax(-1)[frames] == 0).float().mean()
        return {"loss": loss, "ctc_loss": loss.detach(), "blank_fraction": blank_fraction,
                "min_alignment_margin": (enc_lengths - required).min().detach()}

    def _ids_to_text(self, token_ids: list[int]) -> str:
        if self.tokenizer is not None:
            return self.tokenizer.ctc_decode(token_ids)
        collapsed = [t for i, t in enumerate(token_ids) if t != 0 and (i == 0 or t != token_ids[i - 1])]
        return " ".join(str(t) for t in collapsed)

    @torch.inference_mode()
    def decode_greedy(
        self, wav_16k: torch.Tensor, lengths: torch.Tensor, *, chunk_frames: int | None = None
    ) -> list[str]:
        was_training = self.training
        self.eval()
        logits, enc_lengths = self.encode_waveforms(
            wav_16k, lengths, augment=False, chunk_frames=chunk_frames
        )
        preds = logits.argmax(dim=-1)
        out = [self._ids_to_text(preds[i, : int(enc_lengths[i])].tolist()) for i in range(preds.shape[0])]
        if was_training:
            self.train()
        return out

    @torch.inference_mode()
    def stream_step(self, chunk_16k: torch.Tensor, state: Any | None = None) -> tuple[str, Any]:
        """Append the new audio (keep the last 15 s) and decode the whole buffer again.

        There is no stored key/value cache. The chunk mask makes the result causal,
        but every call re-runs subsampling and all blocks.
        """
        device = next(self.parameters()).device
        chunk = chunk_16k.detach().float().flatten().to(device)
        if state is None:
            wav_buf = chunk
        else:
            wav_buf = torch.cat([state["wav_buf"], chunk], dim=0)[-(self.spec.sample_rate * 15) :]

        lengths = torch.tensor([wav_buf.numel()], device=device, dtype=torch.long)
        text = self.decode_greedy(
            wav_buf.unsqueeze(0), lengths, chunk_frames=self.stream_chunk_frames
        )[0]
        return text, {"wav_buf": wav_buf}

    def save_pretrained(self, save_dir: str | Path) -> Path:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        save_file({k: v.detach().cpu() for k, v in self.state_dict().items()}, out / "model.safetensors")
        (out / "arch_spec.yaml").write_text(yaml.safe_dump(asdict(self.spec)), encoding="utf-8")
        if (self.tokenizer is not None and self.tokenizer.model_path.exists()
                and self.tokenizer.model_path.resolve() != (out / "tokenizer.model").resolve()):
            shutil.copy2(self.tokenizer.model_path, out / "tokenizer.model")
        return out

    @classmethod
    def from_pretrained(
        cls, model_dir: str | Path, device: str | torch.device = "cpu"
    ) -> "FastConformerCTC":
        d = Path(model_dir)
        spec = load_arch_spec(d / "arch_spec.yaml")
        if spec.arch_id in ("v3_rizeh_hybrid", "v4_koochik_hybrid", "amir_hybrid"):
            from persian_stt.models.rizeh_hybrid import AmirHybrid, RizehHybridFastConformer

            hybrid_cls = AmirHybrid if spec.arch_id == "amir_hybrid" else RizehHybridFastConformer
            return hybrid_cls.from_pretrained(d, device=device)  # type: ignore[return-value]
        tok_path = d / "tokenizer.model"
        tokenizer = BilingualCTCTokenizer(tok_path) if tok_path.exists() else None
        if spec.bounded_streaming:
            from persian_stt.models.streaming import StreamingCTC

            model = StreamingCTC(spec, tokenizer=tokenizer)
        else:
            model = cls(spec, tokenizer=tokenizer)
        model.load_state_dict(load_file(d / "model.safetensors", device=str(device)))
        return model.to(device)


def build_model(
    arch_id: str = "v1_fastconformer_ctc",
    tokenizer: Any | None = None,
) -> FastConformerCTC:
    if arch_id not in ARCH_REGISTRY:
        raise KeyError(f"Unknown arch_id '{arch_id}'. Available: {list(ARCH_REGISTRY)}")
    spec = ARCH_REGISTRY[arch_id]
    if tokenizer is not None:
        spec = replace(spec, vocab_size=tokenizer.vocab_size)
    if spec.arch_id in ("v3_rizeh_hybrid", "v4_koochik_hybrid", "amir_hybrid"):
        from persian_stt.models.rizeh_hybrid import AmirHybrid, RizehHybridFastConformer

        hybrid_cls = AmirHybrid if spec.arch_id == "amir_hybrid" else RizehHybridFastConformer
        return hybrid_cls(spec=spec, tokenizer=tokenizer)  # type: ignore[return-value]
    if spec.bounded_streaming:
        from persian_stt.models.streaming import StreamingCTC

        return StreamingCTC(spec, tokenizer=tokenizer)
    return FastConformerCTC(spec, tokenizer=tokenizer)
