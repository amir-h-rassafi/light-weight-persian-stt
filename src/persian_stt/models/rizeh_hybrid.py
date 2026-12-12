"""Pure-PyTorch cache-aware streaming FastConformer-Hybrid (RNN-T + CTC) for Rizeh 0.9 adaptation.

Exact module & parameter hierarchy parity with `Reza2kn/Shenava-Rizeh-0.9` (Apache-2.0)
so `.nemo` checkpoint weights load cleanly via `load_state_dict(..., strict=True)`.
"""

import math
import shutil
import tarfile
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import torchaudio
import yaml
from safetensors.torch import load_file, save_file
from torch import nn

from persian_stt.arch import ARCH_REGISTRY, ArchSpec, BaseSTT, load_arch_spec
from persian_stt.data.rizeh_tokenizer import RizehBilingualTokenizer


class NeMoFilterbankFeaturizer(nn.Module):
    """Exact replica of NeMo AudioToMelSpectrogramPreprocessor (normalize='NA', preemph=0.97)."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
        preemph: float = 0.97,
        dither: float = 1e-5,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.preemph = preemph
        self.dither = dither
        self.freq_mask = torchaudio.transforms.FrequencyMasking(27)
        self.time_mask = torchaudio.transforms.TimeMasking(25)

        self.register_buffer("window", torch.hann_window(win_length, periodic=False))
        # Placeholder mel filterbank; overwritten verbatim when loading `.nemo` / checkpoint.
        fb = (
            torchaudio.functional.melscale_fbanks(
                n_freqs=n_fft // 2 + 1,
                f_min=0.0,
                f_max=float(sample_rate) / 2.0,
                n_mels=n_mels,
                sample_rate=sample_rate,
                norm="slaney",
                mel_scale="slaney",
            )
            .t()
            .unsqueeze(0)
            .contiguous()
        )
        self.register_buffer("fb", fb)

    def get_seq_len(self, wav_lengths: torch.Tensor) -> torch.Tensor:
        pad_amount = (self.n_fft // 2) * 2
        return torch.floor_divide(wav_lengths + pad_amount - self.n_fft, self.hop_length).clamp_min(0)

    def forward(
        self, wav_16k: torch.Tensor, wav_lengths: torch.Tensor, *, augment: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = wav_16k.float()
        if self.training and self.dither > 0.0:
            x = x + self.dither * torch.randn_like(x)

        if self.preemph is not None:
            timemask = torch.arange(x.shape[1], device=x.device).unsqueeze(0) < wav_lengths.unsqueeze(1)
            x = torch.cat((x[:, :1], x[:, 1:] - self.preemph * x[:, :-1]), dim=1)
            x = x.masked_fill(~timemask, 0.0)

        seq_len = self.get_seq_len(wav_lengths)
        with torch.amp.autocast(x.device.type, enabled=False):
            spec = torch.stft(
                x,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                center=True,
                window=self.window.to(dtype=torch.float32, device=x.device),
                return_complex=True,
                pad_mode="constant",
            )
            power = torch.view_as_real(spec).pow(2).sum(-1)
            mel = torch.matmul(self.fb.to(dtype=power.dtype, device=power.device), power)
            log_mel = torch.log(mel + (2.0**-24))

        mel_mask = torch.arange(log_mel.shape[-1], device=x.device).unsqueeze(0) >= seq_len.unsqueeze(1)
        log_mel = log_mel.masked_fill(mel_mask.unsqueeze(1), 0.0)
        if augment and self.training:
            log_mel = self.time_mask(self.freq_mask(log_mel))
            log_mel = log_mel.masked_fill(mel_mask.unsqueeze(1), 0.0)
        return log_mel, seq_len


class NeMoPreprocessor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.featurizer = NeMoFilterbankFeaturizer()


class CausalConv2D(nn.Conv2d):
    """NeMo-exact causal 2D strided conv with asymmetric (2, 1) left/right & top/bottom padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 2,
        groups: int = 1,
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            groups=groups,
            bias=True,
        )
        self._left = kernel_size - 1
        self._right = stride - 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (self._left, self._right, self._left, self._right))
        return super().forward(x)


class DwStridingCausalSubsampling(nn.Module):
    """8x depthwise-separable causal ConvSubsampling matching NeMo `encoder.pre_encode`."""

    def __init__(self, n_mels: int = 80, d_model: int = 256) -> None:
        super().__init__()
        self.conv = nn.ModuleList(
            [
                CausalConv2D(1, d_model, kernel_size=3, stride=2),
                nn.ReLU(inplace=True),
                CausalConv2D(d_model, d_model, kernel_size=3, stride=2, groups=d_model),
                nn.Conv2d(d_model, d_model, kernel_size=1, stride=1, padding=0),
                nn.ReLU(inplace=True),
                CausalConv2D(d_model, d_model, kernel_size=3, stride=2, groups=d_model),
                nn.Conv2d(d_model, d_model, kernel_size=1, stride=1, padding=0),
                nn.ReLU(inplace=True),
            ]
        )
        out_freq = n_mels
        for _ in range(3):
            out_freq = (out_freq + 3 - 3) // 2 + 1
        self.out = nn.Linear(d_model * out_freq, d_model)

    @staticmethod
    def calc_length(mel_lengths: torch.Tensor) -> torch.Tensor:
        lengths = mel_lengths.float()
        for _ in range(3):
            lengths = torch.floor(lengths / 2.0) + 1.0
        return lengths.to(dtype=torch.long).clamp_min(0)

    def forward(self, mel_bft: torch.Tensor, mel_lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = mel_bft.transpose(1, 2).unsqueeze(1)  # (B, 1, T_mel, 80)
        for layer in self.conv:
            x = layer(x)
        b, c, t, f = x.shape
        x = self.out(x.transpose(1, 2).reshape(b, t, c * f))
        out_lengths = self.calc_length(mel_lengths).clamp(max=t)
        return x, out_lengths


class RelPositionMultiHeadAttention(nn.Module):
    """Transformer-XL relative positional MHA matching NeMo `encoder.layers.*.self_attn`."""

    def __init__(self, d_model: int = 256, n_heads: int = 4, dropout_att: float = 0.1) -> None:
        super().__init__()
        self.h = n_heads
        self.d_k = d_model // n_heads
        self.s_d_k = math.sqrt(self.d_k)
        self.pos_bias_u = nn.Parameter(torch.zeros(n_heads, self.d_k))
        self.pos_bias_v = nn.Parameter(torch.zeros(n_heads, self.d_k))
        self.linear_q = nn.Linear(d_model, d_model, bias=True)
        self.linear_k = nn.Linear(d_model, d_model, bias=True)
        self.linear_v = nn.Linear(d_model, d_model, bias=True)
        self.linear_out = nn.Linear(d_model, d_model, bias=True)
        self.linear_pos = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout_att)

    @staticmethod
    def rel_shift(x: torch.Tensor) -> torch.Tensor:
        b, h, qlen, pos_len = x.shape
        x = F.pad(x, (1, 0)).view(b, h, -1, qlen)
        return x[:, :, 1:].view(b, h, qlen, pos_len)

    def forward(
        self,
        x: torch.Tensor,
        att_mask: torch.Tensor,
        pos_emb: torch.Tensor,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        orig_dtype = x.dtype
        with torch.amp.autocast(x.device.type, enabled=False):
            xf = x.float()
            pf = pos_emb.float()
            q = self.linear_q(xf).view(b, t, self.h, self.d_k)
            k = self.linear_k(xf).view(b, t, self.h, self.d_k).transpose(1, 2)
            v = self.linear_v(xf).view(b, t, self.h, self.d_k).transpose(1, 2)

            p = self.linear_pos(pf).view(pf.shape[0], -1, self.h, self.d_k).transpose(1, 2)
            q_with_u = (q + self.pos_bias_u).transpose(1, 2)
            q_with_v = (q + self.pos_bias_v).transpose(1, 2)

            matrix_ac = torch.matmul(q_with_u, k.transpose(-2, -1))
            matrix_bd = self.rel_shift(torch.matmul(q_with_v, p.transpose(-2, -1)))[:, :, :, :t]
            scores = (matrix_ac + matrix_bd) / self.s_d_k

            mask_4d = att_mask.unsqueeze(1)
            scores = scores.masked_fill(mask_4d, -10000.0)
            attn = self.dropout(torch.softmax(scores, dim=-1).masked_fill(mask_4d, 0.0))
            out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, self.h * self.d_k)
            return self.linear_out(out).to(orig_dtype)


class NeMoConformerFeedForward(nn.Module):
    def __init__(self, d_model: int = 256, d_ff: int = 1024, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(F.silu(self.linear1(x))))


class NeMoConformerConv(nn.Module):
    """Causal Conformer depthwise convolution module with LayerNorm (`batch_norm` attr in NeMo)."""

    def __init__(self, d_model: int = 256, kernel_size: int = 9) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.pointwise_conv1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.depthwise_conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, groups=d_model)
        self.batch_norm = nn.LayerNorm(d_model)
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        h = F.glu(self.pointwise_conv1(x.transpose(1, 2)), dim=1)
        h = h.masked_fill(pad_mask.unsqueeze(1), 0.0)
        h = self.depthwise_conv(F.pad(h, (self.kernel_size - 1, 0)))
        h = F.silu(self.batch_norm(h.transpose(1, 2))).transpose(1, 2)
        return self.pointwise_conv2(h).transpose(1, 2)


class NeMoConformerLayer(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        d_ff: int = 1024,
        n_heads: int = 4,
        conv_kernel: int = 9,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm_feed_forward1 = nn.LayerNorm(d_model)
        self.feed_forward1 = NeMoConformerFeedForward(d_model, d_ff, dropout)
        self.norm_conv = nn.LayerNorm(d_model)
        self.conv = NeMoConformerConv(d_model, conv_kernel)
        self.norm_self_att = nn.LayerNorm(d_model)
        self.self_attn = RelPositionMultiHeadAttention(d_model, n_heads, dropout)
        self.norm_feed_forward2 = nn.LayerNorm(d_model)
        self.feed_forward2 = NeMoConformerFeedForward(d_model, d_ff, dropout)
        self.norm_out = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        att_mask: torch.Tensor,
        pos_emb: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.dropout(self.feed_forward1(self.norm_feed_forward1(x))) * 0.5
        x = x + self.dropout(self.self_attn(self.norm_self_att(x), att_mask, pos_emb))
        x = x + self.dropout(self.conv(self.norm_conv(x), pad_mask))
        x = x + self.dropout(self.feed_forward2(self.norm_feed_forward2(x))) * 0.5
        return self.norm_out(x)


class NeMoConformerEncoder(nn.Module):
    def __init__(self, spec: ArchSpec, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = spec.d_model
        self.xscale = math.sqrt(spec.d_model)
        self.pre_encode = DwStridingCausalSubsampling(spec.n_mels, spec.d_model)
        self.drop_pre = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [
                NeMoConformerLayer(
                    d_model=spec.d_model,
                    d_ff=spec.d_model * spec.ffn_mult,
                    n_heads=spec.n_heads,
                    conv_kernel=spec.conv_kernel,
                    dropout=dropout,
                )
                for _ in range(spec.n_layers)
            ]
        )
        self.default_att_context = [70, 1]

    @staticmethod
    def build_rel_pos_emb(length: int, d_model: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        positions = torch.arange(length - 1, -length, -1, dtype=torch.float32, device=device).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32, device=device)
            * -(math.log(10000.0) / d_model)
        )
        pe = torch.zeros(2 * length - 1, d_model, dtype=torch.float32, device=device)
        pe[:, 0::2] = torch.sin(positions * div_term)
        pe[:, 1::2] = torch.cos(positions * div_term)
        return pe.unsqueeze(0).to(dtype)

    @staticmethod
    def create_masks(
        enc_lengths: torch.Tensor,
        max_len: int,
        att_context_size: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = enc_lengths.device
        left_ctx, right_ctx = att_context_size
        if right_ctx < 0:
            allowed = torch.ones(max_len, max_len, dtype=torch.bool, device=device)
            if left_ctx >= 0:
                allowed = allowed.triu(diagonal=-left_ctx)
        else:
            chunk_size = right_ctx + 1
            left_chunks = left_ctx // chunk_size if left_ctx >= 0 else 10000
            chunk_idx = torch.div(
                torch.arange(max_len, dtype=torch.long, device=device), chunk_size, rounding_mode="trunc"
            )
            diff = chunk_idx.unsqueeze(1) - chunk_idx.unsqueeze(0)
            allowed = (diff >= 0) & (diff <= left_chunks)

        valid = torch.arange(max_len, device=device).unsqueeze(0) < enc_lengths.unsqueeze(1)
        pad_2d = valid.unsqueeze(2) & valid.unsqueeze(1)
        att_mask = ~(pad_2d & allowed.unsqueeze(0))
        pad_mask = ~valid
        return pad_mask, att_mask

    def forward(
        self,
        mel_bft: torch.Tensor,
        mel_lengths: torch.Tensor,
        att_context_size: list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x, enc_lengths = self.pre_encode(mel_bft, mel_lengths)
        x = self.drop_pre(x * self.xscale)
        t = x.shape[1]
        pos_emb = self.build_rel_pos_emb(t, self.d_model, x.device, x.dtype)
        pad_mask, att_mask = self.create_masks(
            enc_lengths, t, att_context_size or self.default_att_context
        )
        for layer in self.layers:
            x = layer(x, att_mask, pos_emb, pad_mask)
        return x, enc_lengths


class _RNNTPredictionInner(nn.Module):
    def __init__(self, num_classes: int, pred_hidden: int = 640, dropout: float = 0.2) -> None:
        super().__init__()
        self.blank_idx = num_classes
        self.pred_hidden = pred_hidden
        self.embed = nn.Embedding(num_classes + 1, pred_hidden, padding_idx=num_classes)
        self.dec_rnn = nn.Module()
        self.dec_rnn.lstm = nn.LSTM(pred_hidden, pred_hidden, num_layers=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, targets: torch.Tensor) -> torch.Tensor:
        b = targets.shape[0]
        device = targets.device
        dtype = self.embed.weight.dtype
        sos = torch.zeros(b, 1, self.pred_hidden, device=device, dtype=dtype)
        if targets.shape[1] > 0:
            emb = self.embed(targets.clamp(min=0, max=self.blank_idx))
            inp = torch.cat([sos, emb], dim=1)
        else:
            inp = sos
        out, _ = self.dec_rnn.lstm(inp.transpose(0, 1))
        return self.drop(out.transpose(0, 1))

    def step(
        self,
        token_id: int | None,
        state: tuple[torch.Tensor, torch.Tensor] | None,
        device: torch.device,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        dtype = self.embed.weight.dtype
        if token_id is None:
            x = torch.zeros(1, 1, self.pred_hidden, device=device, dtype=dtype)
        else:
            tok = torch.tensor([[token_id]], device=device, dtype=torch.long)
            x = self.embed(tok).transpose(0, 1)
        out, new_state = self.dec_rnn.lstm(x, state)
        return out[0, 0], new_state


class NeMoRNNTDecoder(nn.Module):
    def __init__(self, num_classes: int, pred_hidden: int = 640, dropout: float = 0.2) -> None:
        super().__init__()
        self.prediction = _RNNTPredictionInner(num_classes, pred_hidden, dropout)


class NeMoRNNTJoint(nn.Module):
    def __init__(
        self, enc_hidden: int = 256, pred_hidden: int = 640, joint_hidden: int = 640, num_classes: int = 1024
    ) -> None:
        super().__init__()
        self.enc = nn.Linear(enc_hidden, joint_hidden)
        self.pred = nn.Linear(pred_hidden, joint_hidden)
        self.joint_net = nn.Sequential(
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(joint_hidden, num_classes + 1),
        )

    def forward(self, enc_out: torch.Tensor, pred_out: torch.Tensor) -> torch.Tensor:
        e = self.enc(enc_out).unsqueeze(2)
        p = self.pred(pred_out).unsqueeze(1)
        return self.joint_net(F.relu(e + p))


class NeMoCTCDecoder(nn.Module):
    def __init__(self, feat_in: int = 256, num_classes: int = 1024) -> None:
        super().__init__()
        self.decoder_layers = nn.Sequential(nn.Conv1d(feat_in, num_classes + 1, kernel_size=1))

    def forward(self, enc_out: torch.Tensor) -> torch.Tensor:
        return self.decoder_layers(enc_out.transpose(1, 2)).transpose(1, 2)


class RizehHybridFastConformer(BaseSTT):
    """32.8M Cache-Aware FastConformer-Hybrid (RNN-T + CTC) with exact NeMo Rizeh 0.9 parity."""

    def __init__(
        self,
        spec: ArchSpec | None = None,
        tokenizer: RizehBilingualTokenizer | None = None,
        *,
        num_classes: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        base_spec = spec or ARCH_REGISTRY["v3_rizeh_hybrid"]
        n_cls = int(
            num_classes
            if num_classes is not None
            else (tokenizer.vocab_size if tokenizer is not None else base_spec.vocab_size)
        )
        self.spec = replace(base_spec, vocab_size=n_cls)
        self.tokenizer = tokenizer
        self.num_classes = n_cls
        self.blank_idx = n_cls

        self.preprocessor = NeMoPreprocessor()
        self.encoder = NeMoConformerEncoder(self.spec, dropout=dropout)
        self.decoder = NeMoRNNTDecoder(n_cls, pred_hidden=640, dropout=0.2)
        self.joint = NeMoRNNTJoint(
            enc_hidden=self.spec.d_model, pred_hidden=640, joint_hidden=640, num_classes=n_cls
        )
        self.ctc_decoder = NeMoCTCDecoder(feat_in=self.spec.d_model, num_classes=n_cls)

    def encode_waveforms(
        self,
        wav_16k: torch.Tensor,
        wav_lengths: torch.Tensor,
        *,
        augment: bool = False,
        att_context_size: list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mel, mel_lengths = self.preprocessor.featurizer(wav_16k, wav_lengths, augment=augment)
        return self.encoder(mel, mel_lengths, att_context_size=att_context_size)

    def expand_vocabulary(
        self,
        new_tokenizer: RizehBilingualTokenizer,
        *,
        new_token_bias: float = -15.0,
    ) -> None:
        """Expand decoder/joint/ctc_decoder output classes from 1,024 -> 1,280 preserving Persian rows."""
        old_n = self.num_classes
        new_n = new_tokenizer.vocab_size
        if new_n < old_n:
            raise ValueError(f"Cannot shrink vocab from {old_n} to {new_n}")
        if new_n == old_n:
            self.tokenizer = new_tokenizer
            return

        dev = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        # 1. Prediction network embedding (padding_idx stays blank at index new_n)
        old_emb = self.decoder.prediction.embed
        new_emb = nn.Embedding(new_n + 1, old_emb.embedding_dim, padding_idx=new_n).to(dev, dtype)
        with torch.no_grad():
            new_emb.weight[:old_n].copy_(old_emb.weight[:old_n])
            nn.init.normal_(new_emb.weight[old_n:new_n], mean=0.0, std=0.02)
            new_emb.weight[new_n].zero_()
        self.decoder.prediction.embed = new_emb
        self.decoder.prediction.blank_idx = new_n

        # 2. RNN-T Joint output projection: anchor new English rows to suppressed token statistics
        old_j = self.joint.joint_net[2]
        new_j = nn.Linear(old_j.in_features, new_n + 1).to(dev, dtype)
        with torch.no_grad():
            new_j.weight[:old_n].copy_(old_j.weight[:old_n])
            new_j.bias[:old_n].copy_(old_j.bias[:old_n])
            mean_w = old_j.weight[:old_n].mean(dim=0, keepdim=True)
            std_w = float(old_j.weight[:old_n].std())
            new_j.weight[old_n:new_n].copy_(
                mean_w.expand(new_n - old_n, -1) + 0.05 * std_w * torch.randn(new_n - old_n, old_j.in_features, device=dev, dtype=dtype)
            )
            suppressed_b = float(old_j.bias[:old_n].mean()) + new_token_bias
            new_j.bias[old_n:new_n].fill_(suppressed_b)
            new_j.weight[new_n].copy_(old_j.weight[old_n])
            new_j.bias[new_n].copy_(old_j.bias[old_n])
        self.joint.joint_net[2] = new_j

        # 3. Auxiliary CTC head: match suppressed non-blank token statistics
        old_c = self.ctc_decoder.decoder_layers[0]
        new_c = nn.Conv1d(old_c.in_channels, new_n + 1, kernel_size=1).to(dev, dtype)
        with torch.no_grad():
            new_c.weight[:old_n].copy_(old_c.weight[:old_n])
            new_c.bias[:old_n].copy_(old_c.bias[:old_n])
            c_mean_w = old_c.weight[:old_n].mean(dim=0, keepdim=True)
            c_std_w = float(old_c.weight[:old_n].std())
            new_c.weight[old_n:new_n].copy_(
                c_mean_w.expand(new_n - old_n, -1, -1)
                + 0.05 * c_std_w * torch.randn(new_n - old_n, old_c.in_channels, 1, device=dev, dtype=dtype)
            )
            new_c.bias[old_n:new_n].fill_(float(old_c.bias[:old_n].mean()) + new_token_bias)
            new_c.weight[new_n].copy_(old_c.weight[old_n])
            new_c.bias[new_n].copy_(old_c.bias[old_n])
        self.ctc_decoder.decoder_layers[0] = new_c

        self.num_classes = new_n
        self.blank_idx = new_n
        self.tokenizer = new_tokenizer
        self.spec = replace(self.spec, vocab_size=new_n)

    def compute_loss(
        self,
        batch: dict[str, torch.Tensor],
        *,
        augment: bool = True,
        att_context_size: list[int] | None = None,
        ctc_weight: float = 0.3,
    ) -> dict[str, torch.Tensor]:
        enc_out, enc_lengths = self.encode_waveforms(
            batch["wav_16k"],
            batch["wav_lengths"],
            augment=augment,
            att_context_size=att_context_size,
        )
        targets = batch["targets"].long()
        target_lengths = batch["target_lengths"].long()

        # Filter to sequences valid for both RNN-T and CTC (T_enc >= 1 and target_lengths >= 1)
        valid = (enc_lengths >= 1) & (target_lengths >= 1) & (target_lengths <= enc_lengths)
        if not valid.any():
            zero = enc_out.sum() * 0.0
            return {"loss": zero, "rnnt_loss": zero, "ctc_loss": zero}
        if not valid.all():
            enc_out = enc_out[valid]
            enc_lengths = enc_lengths[valid]
            targets = targets[valid]
            target_lengths = target_lengths[valid]

        # torchaudio's CUDA RNN-T kernel requires the time axis to equal
        # max(logit_lengths). Dropping a longer clip leaves the padded axis.
        max_t = int(enc_lengths.max())
        enc_out = enc_out[:, :max_t].contiguous()
        enc_lengths = enc_lengths.contiguous()

        max_u = int(target_lengths.max())
        targets_trimmed = targets[:, :max_u].contiguous()
        target_lengths = target_lengths.contiguous()

        pred_out = self.decoder.prediction(targets_trimmed)
        joint_logits = self.joint(enc_out, pred_out).float()
        rnnt_loss = torchaudio.functional.rnnt_loss(
            logits=joint_logits,
            targets=targets_trimmed.to(dtype=torch.int32),
            logit_lengths=enc_lengths.to(dtype=torch.int32),
            target_lengths=target_lengths.to(dtype=torch.int32),
            blank=self.blank_idx,
            clamp=1.0,
            reduction="mean",
        )

        ctc_logits = self.ctc_decoder(enc_out).float()
        ctc_log_probs = ctc_logits.log_softmax(dim=-1).transpose(0, 1)
        ctc_loss = F.ctc_loss(
            ctc_log_probs,
            targets_trimmed,
            enc_lengths,
            target_lengths,
            blank=self.blank_idx,
            zero_infinity=True,
        )
        total = rnnt_loss + ctc_weight * ctc_loss
        return {"loss": total, "rnnt_loss": rnnt_loss.detach(), "ctc_loss": ctc_loss.detach()}

    @torch.inference_mode()
    def decode_greedy(
        self,
        wav_16k: torch.Tensor,
        lengths: torch.Tensor,
        *,
        att_context_size: list[int] | None = None,
        max_symbols_per_step: int = 8,
    ) -> list[str]:
        was_training = self.training
        self.eval()
        try:
            enc_out, enc_lengths = self.encode_waveforms(
                wav_16k.to(next(self.parameters()).device),
                lengths.to(next(self.parameters()).device),
                augment=False,
                att_context_size=att_context_size or [70, 6],
            )
            results: list[str] = []
            for b in range(enc_out.shape[0]):
                t_len = int(enc_lengths[b])
                e_proj = self.joint.enc(enc_out[b, :t_len])
                g, state = self.decoder.prediction.step(None, None, enc_out.device)
                p_proj = self.joint.pred(g)
                tokens: list[int] = []
                for t in range(t_len):
                    et = e_proj[t]
                    for _ in range(max_symbols_per_step):
                        logits = self.joint.joint_net(F.relu(et + p_proj))
                        tok = int(logits.argmax())
                        if tok == self.blank_idx:
                            break
                        tokens.append(tok)
                        g, state = self.decoder.prediction.step(tok, state, enc_out.device)
                        p_proj = self.joint.pred(g)
                if self.tokenizer is None:
                    results.append(" ".join(map(str, tokens)))
                else:
                    results.append(self.tokenizer.decode(tokens))
            return results
        finally:
            self.train(was_training)

    @torch.inference_mode()
    def stream_step(
        self,
        chunk_16k: torch.Tensor,
        state: Any | None = None,
        *,
        final: bool = False,
    ) -> tuple[str, Any]:
        """Causal stateful RNN-T streaming step (`160 ms` chunks under `[70, 1]` attention context)."""
        was_training = self.training
        self.eval()
        try:
            dev = next(self.parameters()).device
            chunk = chunk_16k.detach().float().flatten().to(dev)
            if state is None:
                g, pred_state = self.decoder.prediction.step(None, None, dev)
                state = {
                    "wav_buf": chunk[:0],
                    "buf_start": 0,
                    "received": 0,
                    "next_frame": 0,
                    "tokens": [],
                    "pred_g": g,
                    "pred_state": pred_state,
                }
            if chunk.numel() > 0:
                state["wav_buf"] = torch.cat([state["wav_buf"], chunk], dim=0)
                state["received"] += chunk.numel()

            total_frames = state["received"] // 1280
            if not final and state["received"] % 1280 != 0:
                pass
            # Hold back 1 encoder frame (80 ms) as causal `[70, 1]` right context until flush/final.
            emit_until = total_frames if final else max(0, total_frames - 1)
            # Chunk-align emission in steps of 2 frames unless final.
            if not final:
                emit_until = state["next_frame"] + ((emit_until - state["next_frame"]) // 2) * 2

            if emit_until > state["next_frame"]:
                wav = state["wav_buf"]
                wav_len = torch.tensor([wav.numel()], device=dev, dtype=torch.long)
                enc_out, enc_lengths = self.encode_waveforms(
                    wav.unsqueeze(0), wav_len, augment=False, att_context_size=[70, 1]
                )
                buf_start_frame = state["buf_start"] // 1280
                local_start = max(0, state["next_frame"] - buf_start_frame)
                local_end = min(int(enc_lengths[0]), emit_until - buf_start_frame)
                if local_end > local_start:
                    e_proj = self.joint.enc(enc_out[0, local_start:local_end])
                    g = state["pred_g"]
                    pred_state = state["pred_state"]
                    p_proj = self.joint.pred(g)
                    for t in range(e_proj.shape[0]):
                        et = e_proj[t]
                        for _ in range(8):
                            logits = self.joint.joint_net(F.relu(et + p_proj))
                            tok = int(logits.argmax())
                            if tok == self.blank_idx:
                                break
                            state["tokens"].append(tok)
                            g, pred_state = self.decoder.prediction.step(tok, pred_state, dev)
                            p_proj = self.joint.pred(g)
                    state["pred_g"] = g
                    state["pred_state"] = pred_state
                    state["next_frame"] = buf_start_frame + local_end

                # Keep <= 72 encoder frames (~5.76s) in buffer so attention sees full [70, 1] left context.
                keep_frame = max(0, state["next_frame"] - 72)
                keep_sample = keep_frame * 1280
                if keep_sample > state["buf_start"]:
                    drop = keep_sample - state["buf_start"]
                    state["wav_buf"] = state["wav_buf"][drop:].clone()
                    state["buf_start"] = keep_sample

            text = (
                self.tokenizer.decode(state["tokens"])
                if self.tokenizer is not None
                else " ".join(map(str, state["tokens"]))
            )
            return text, state
        finally:
            self.train(was_training)

    def finish_stream(self, state: Any) -> tuple[str, Any]:
        if state is None:
            return "", None
        return self.stream_step(torch.empty(0), state, final=True)

    def save_pretrained(self, save_dir: str | Path) -> Path:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()},
            out / "model.safetensors",
        )
        (out / "arch_spec.yaml").write_text(yaml.safe_dump(asdict(self.spec)), encoding="utf-8")
        if (
            self.tokenizer is not None
            and self.tokenizer.model_path.exists()
            and self.tokenizer.model_path.resolve() != (out / "tokenizer.model").resolve()
        ):
            shutil.copy2(self.tokenizer.model_path, out / "tokenizer.model")
        return out

    @classmethod
    def from_pretrained(
        cls, model_dir: str | Path, device: str | torch.device = "cpu"
    ) -> "RizehHybridFastConformer":
        d = Path(model_dir)
        spec = load_arch_spec(d / "arch_spec.yaml")
        tok_path = d / "tokenizer.model"
        tokenizer = RizehBilingualTokenizer(tok_path) if tok_path.exists() else None
        model = cls(spec=spec, tokenizer=tokenizer, num_classes=spec.vocab_size)
        model.load_state_dict(load_file(d / "model.safetensors", device=str(device)), strict=True)
        return model.to(device)

    @classmethod
    def from_nemo(
        cls,
        nemo_path: str | Path,
        extract_dir: str | Path | None = None,
        device: str | torch.device = "cpu",
    ) -> "RizehHybridFastConformer":
        """Extract `shenava-rizeh-0.9.nemo` and load weights strictly into PyTorch."""
        nemo_p = Path(nemo_path)
        target_dir = Path(extract_dir) if extract_dir else nemo_p.parent / f"{nemo_p.stem}_extracted"
        target_dir.mkdir(parents=True, exist_ok=True)
        ckpt_file = target_dir / "model_weights.ckpt"
        tok_file = target_dir / "tokenizer.model"

        if not ckpt_file.exists() or not tok_file.exists():
            with tarfile.open(nemo_p, "r:*") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    name = Path(member.name).name
                    if name == "model_weights.ckpt":
                        with tf.extractfile(member) as src, ckpt_file.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                    elif name.endswith("_tokenizer.model") or name == "tokenizer.model":
                        with tf.extractfile(member) as src, tok_file.open("wb") as dst:
                            shutil.copyfileobj(src, dst)

        tokenizer = RizehBilingualTokenizer(tok_file)
        model = cls(spec=ARCH_REGISTRY["v3_rizeh_hybrid"], tokenizer=tokenizer, num_classes=tokenizer.vocab_size)
        raw_sd = torch.load(ckpt_file, map_location="cpu", weights_only=True)
        model.load_state_dict(raw_sd, strict=True)
        return model.to(device)
