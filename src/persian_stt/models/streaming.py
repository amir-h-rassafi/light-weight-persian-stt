"""Bounded chunk CTC encoder. Architecture and latency contract: docs/streaming-v2.md."""

import math
from typing import Any

import torch
import torch.nn.functional as F
import torchaudio
from torch import nn
from torch.utils.checkpoint import checkpoint

from persian_stt.models.fastconformer import FastConformerCTC


class CausalLogMel(nn.Module):
    """Left-only STFT with frame-local normalization: independent of padding and future audio."""

    def __init__(self, n_mels: int = 80):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_fft=512, win_length=400, hop_length=160,
            n_mels=n_mels, center=False,
        )
        self.freq_mask = torchaudio.transforms.FrequencyMasking(12)
        self.time_mask = torchaudio.transforms.TimeMasking(20)

    def forward(self, wav: torch.Tensor, *, augment: bool = False) -> torch.Tensor:
        # One frame per 10 ms, including a right-zero-padded final partial frame.
        wav = F.pad(wav.float(), (352, (-wav.shape[-1]) % 160))
        mel = (self.mel(wav) + 1e-6).log()
        mean = mel.mean(dim=1, keepdim=True)
        std = mel.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-5)
        mel = (mel - mean) / std
        if augment:
            mel = self.time_mask(self.freq_mask(mel))
        return mel


class StreamingCTC(FastConformerCTC):
    """Independent left/core/right encoder windows; only the core frames are emitted."""

    def __init__(self, spec, tokenizer=None, dropout: float = 0.1):
        super().__init__(spec, tokenizer, dropout)
        if spec.sample_rate != 16000 or spec.subsampling_factor != 8 or spec.frame_stride_ms != 80:
            raise ValueError("v2 requires 16 kHz audio and 8x / 80 ms subsampling")
        for value in (spec.streaming_chunk_ms, spec.left_context_ms, spec.right_context_ms):
            if value < 0 or value % spec.frame_stride_ms:
                raise ValueError("Chunk and context durations must be nonnegative multiples of 80 ms")
        if spec.streaming_chunk_ms == 0:
            raise ValueError("Chunk duration must be positive")
        self.frontend = CausalLogMel(spec.n_mels)
        self.input_norm = nn.LayerNorm(spec.d_model)
        self.left_frames = spec.left_context_ms // spec.frame_stride_ms
        self.right_frames = spec.right_context_ms // spec.frame_stride_ms
        # Start each residual branch small so the initial stack preserves acoustic differences.
        for layer in self.layers:
            for linear in (layer.ffn1.fc2, layer.mhsa.out_proj, layer.conv.pw2, layer.ffn2.fc2):
                nn.init.normal_(linear.weight, std=0.02 / math.sqrt(spec.n_layers))
                nn.init.zeros_(linear.bias)

    def _run_window(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        mask = valid[:, None, None, :].clone()
        mask[:, :, :, 0] |= ~valid.any(dim=1)[:, None, None]
        for layer in self.layers:
            if self.training and torch.is_grad_enabled():
                x = checkpoint(layer, x, mask, use_reentrant=False)
            else:
                x = layer(x, mask)
            x = x.masked_fill(~valid[..., None], 0)
        return self.ctc_head(x)

    def encode_features(self, mel_bft, mel_lengths, *, chunk_frames=None):
        x = self.input_norm(self.subsampling(mel_bft))
        lengths = self.subsampling.output_lengths(mel_lengths).clamp(max=x.shape[1])
        if chunk_frames is None:
            valid = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
            return self._run_window(x, valid), lengths
        if chunk_frames <= 0:
            raise ValueError("chunk_frames must be positive or None")
        # Windows are separate sequences through ALL layers. Lookahead cannot compound with depth.
        b, t, d = x.shape
        width = self.left_frames + chunk_frames + self.right_frames
        starts = torch.arange(0, t, chunk_frames, device=x.device)
        indices = starts[:, None] - self.left_frames + torch.arange(width, device=x.device)
        valid = (indices[None] >= 0) & (indices[None] < lengths[:, None, None])
        windows = x[:, indices.clamp(0, t - 1)].masked_fill(~valid[..., None], 0)
        logits = self._run_window(windows.reshape(-1, width, d), valid.reshape(-1, width))
        core = logits[:, self.left_frames:self.left_frames + chunk_frames]
        return core.reshape(b, -1, self.spec.vocab_size)[:, :t], lengths

    def encode_waveforms(self, wav_16k, wav_lengths, *, augment=False, chunk_frames=None):
        if (wav_lengths <= 0).any():
            raise ValueError("Audio lengths must be positive")
        mel = self.frontend(wav_16k, augment=augment)
        return self.encode_features(mel, (wav_lengths + 159) // 160, chunk_frames=chunk_frames)

    def _commit_ids(self, ids: list[int], state: dict) -> None:
        for token in ids:
            if token != state["previous_token"] and token != 0:
                state["tokens"].append(token)
            state["previous_token"] = token

    def _stream_text(self, state: dict) -> str:
        if self.tokenizer is None:
            return " ".join(map(str, state["tokens"]))
        return self.tokenizer.decode(state["tokens"])

    @torch.inference_mode()
    def stream_step(self, chunk_16k, state: Any = None, *, start_sample=None, final=False):
        """Append mono PCM once. Optional absolute sample offsets deduplicate transport overlap.

        Gaps are rejected. Acoustic overlap between speakers is not separated by this model.
        Returns cumulative committed text; final=True emits the remaining tail once.
        """
        device = next(self.parameters()).device
        chunk = chunk_16k.detach().float().flatten().to(device)
        if not torch.isfinite(chunk).all():
            raise ValueError("Audio contains NaN or infinity")
        if state is None:
            state = {"wav_buf": chunk[:0], "buffer_start": 0, "received": 0,
                     "next_frame": 0, "tokens": [], "previous_token": 0, "closed": False}
        if state["closed"]:
            if chunk.numel():
                raise ValueError("Stream is finalized; start a new stream with state=None")
            return self._stream_text(state), state
        offset = state["received"] if start_sample is None else start_sample
        if not isinstance(offset, int) or offset < 0 or offset > state["received"]:
            raise ValueError("start_sample must be a nonnegative integer without a gap")
        chunk = chunk[min(chunk.numel(), state["received"] - offset):]
        state["wav_buf"] = torch.cat((state["wav_buf"], chunk))
        state["received"] += chunk.numel()
        core = self.stream_chunk_frames
        total_frames = (state["received"] + 1279) // 1280
        was_training = self.training
        self.eval()
        try:
            while state["next_frame"] < total_frames:
                start = state["next_frame"]
                needed = (start + core + self.right_frames) * 1280
                if not final and state["received"] < needed:
                    break
                stop = min(needed, state["received"])
                wav = state["wav_buf"][:stop - state["buffer_start"]]
                # shortcut: recompute a bounded ~3 s frontend/window; use KV caches if CPU profiling requires it.
                x = self.input_norm(self.subsampling(self.frontend(wav[None])))
                width = self.left_frames + core + self.right_frames
                indices = torch.arange(width, device=device) + start - self.left_frames
                local = indices - state["buffer_start"] // 1280
                valid = (indices >= 0) & (indices < total_frames) & (local < x.shape[1])
                window = x[:, local.clamp(0, x.shape[1] - 1)].masked_fill(~valid[None, :, None], 0)
                logits = self._run_window(window, valid[None])
                count = min(core, total_frames - start)
                ids = logits[0, self.left_frames:self.left_frames + count].argmax(-1).tolist()
                self._commit_ids(ids, state)
                state["next_frame"] += count
                # 3 encoder frames cover STFT history plus the subsampler's 14 mel frames.
                keep_from = max(0, state["next_frame"] - self.left_frames - 3) * 1280
                state["wav_buf"] = state["wav_buf"][keep_from - state["buffer_start"]:].clone()
                state["buffer_start"] = keep_from
            if final:
                state["closed"] = True
                state["wav_buf"] = chunk[:0]
        finally:
            self.train(was_training)
        return self._stream_text(state), state

    def finish_stream(self, state):
        return self.stream_step(torch.empty(0), state, final=True)
