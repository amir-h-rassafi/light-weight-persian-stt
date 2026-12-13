"""Stateful streaming ONNX (+ dynamic INT8) exporter and pure NumPy/ORT runtime.

Exports FastConformer-Hybrid (`AmirHybrid` / `RizehHybridFastConformer`) into 4 browser-friendly
ONNX subgraphs with explicit fixed-size attention & depthwise-conv caches, paired with raw binary
mel assets and `tokens.json` so inference runs with only `numpy` and `onnxruntime`.
"""

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from persian_stt.models.rizeh_hybrid import (
    NeMoConformerEncoder,
    NeMoRNNTJoint,
    RizehHybridFastConformer,
    _RNNTPredictionInner,
)


class PreEncodeExportWrapper(nn.Module):
    """Wrap `DwStridingCausalSubsampling` to take `(1, 80, T_mel)` directly."""

    def __init__(self, pre_encode: nn.Module) -> None:
        super().__init__()
        self.conv = pre_encode.conv
        self.out = pre_encode.out

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = mel.transpose(1, 2).unsqueeze(1)
        for layer in self.conv:
            x = layer(x)
        b, c, t, f = x.shape
        return self.out(x.transpose(1, 2).reshape(b, t, c * f))


class EncoderStepExportWrapper(nn.Module):
    """Wrap cache-aware Conformer encoder layers + `joint.enc` with fixed-size caches."""

    def __init__(
        self,
        encoder: NeMoConformerEncoder,
        joint_enc: nn.Linear,
        *,
        left_ctx: int = 70,
        max_chunk: int = 16,
    ) -> None:
        super().__init__()
        self.d_model = encoder.d_model
        self.xscale = encoder.xscale
        self.left_ctx = int(left_ctx)
        self.max_chunk = int(max_chunk)
        self.layers = encoder.layers
        self.joint_enc = joint_enc
        self.n_layers = len(encoder.layers)
        self.n_heads = encoder.layers[0].self_attn.h
        self.d_k = encoder.layers[0].self_attn.d_k
        self.conv_cache_len = encoder.layers[0].conv.kernel_size - 1

        l_max = self.left_ctx + self.max_chunk
        pe_full = NeMoConformerEncoder.build_rel_pos_emb(
            l_max, self.d_model, torch.device("cpu"), torch.float32
        )
        self.register_buffer("pe_full", pe_full)
        self.l_max = l_max

    def forward(
        self,
        x_pre: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        conv_cache: torch.Tensor,
        cache_len: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x_pre * self.xscale
        m = x.shape[1]
        total_len = self.left_ctx + m
        pe_start = self.l_max - total_len
        pe_end = self.l_max + total_len - 1
        pos_emb = self.pe_full[:, pe_start:pe_end]

        valid_past = torch.clamp(cache_len[0], 0, self.left_ctx)
        key_idx = torch.arange(total_len, device=x.device, dtype=torch.long)
        invalid_k = (key_idx < (self.left_ctx - valid_past)).view(1, 1, 1, total_len)

        new_k_list: list[torch.Tensor] = []
        new_v_list: list[torch.Tensor] = []
        new_conv_list: list[torch.Tensor] = []

        for idx, layer in enumerate(self.layers):
            x = x + layer.feed_forward1(layer.norm_feed_forward1(x)) * 0.5

            attn = layer.self_attn
            norm_att = layer.norm_self_att(x)
            b = norm_att.shape[0]
            q = attn.linear_q(norm_att).view(b, m, attn.h, attn.d_k)
            k_new = attn.linear_k(norm_att).view(b, m, attn.h, attn.d_k).transpose(1, 2)
            v_new = attn.linear_v(norm_att).view(b, m, attn.h, attn.d_k).transpose(1, 2)

            k = torch.cat([k_cache[idx : idx + 1], k_new], dim=2)
            v = torch.cat([v_cache[idx : idx + 1], v_new], dim=2)

            p = attn.linear_pos(pos_emb).view(1, -1, attn.h, attn.d_k).transpose(1, 2)
            q_with_u = (q + attn.pos_bias_u).transpose(1, 2)
            q_with_v = (q + attn.pos_bias_v).transpose(1, 2)

            matrix_ac = torch.matmul(q_with_u, k.transpose(-2, -1))
            matrix_bd = attn.rel_shift(torch.matmul(q_with_v, p.transpose(-2, -1)))[
                :, :, :, :total_len
            ]
            scores = (matrix_ac + matrix_bd) / attn.s_d_k
            scores = scores.masked_fill(invalid_k, -1e9)
            attn_probs = torch.softmax(scores, dim=-1)
            att_out = torch.matmul(attn_probs, v).transpose(1, 2).reshape(b, m, attn.h * attn.d_k)
            x = x + attn.linear_out(att_out)

            new_k_list.append(k[:, :, -self.left_ctx :].squeeze(0))
            new_v_list.append(v[:, :, -self.left_ctx :].squeeze(0))

            conv = layer.conv
            h = F.glu(conv.pointwise_conv1(layer.norm_conv(x).transpose(1, 2)), dim=1)
            h_cat = torch.cat([conv_cache[idx : idx + 1], h], dim=-1)
            new_conv_list.append(h_cat[:, :, -self.conv_cache_len :].squeeze(0))
            h_conv = conv.depthwise_conv(h_cat)
            h_act = F.silu(conv.batch_norm(h_conv.transpose(1, 2))).transpose(1, 2)
            x = x + conv.pointwise_conv2(h_act).transpose(1, 2)

            x = x + layer.feed_forward2(layer.norm_feed_forward2(x)) * 0.5
            x = layer.norm_out(x)

        enc_proj = self.joint_enc(x)
        new_k_cache = torch.stack(new_k_list, dim=0)
        new_v_cache = torch.stack(new_v_list, dim=0)
        new_conv_cache = torch.stack(new_conv_list, dim=0)
        new_cache_len = torch.clamp(cache_len + m, max=self.left_ctx)
        return enc_proj, new_k_cache, new_v_cache, new_conv_cache, new_cache_len


class DecoderStepExportWrapper(nn.Module):
    """Single-token RNN-T prediction LSTM step + `joint.pred` projection."""

    def __init__(self, pred: _RNNTPredictionInner, joint_pred: nn.Linear) -> None:
        super().__init__()
        self.embed = pred.embed
        self.lstm = pred.dec_rnn.lstm
        self.joint_pred = joint_pred

    def forward(
        self, token: torch.Tensor, h_in: torch.Tensor, c_in: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.embed(token).transpose(0, 1)
        out, (h_out, c_out) = self.lstm(x, (h_in, c_in))
        return self.joint_pred(out[0]), h_out, c_out


class JointStepExportWrapper(nn.Module):
    """Fused RNN-T joint activation + output logits for 1 encoder & 1 pred vector."""

    def __init__(self, joint: NeMoRNNTJoint) -> None:
        super().__init__()
        self.joint_net = joint.joint_net

    def forward(self, enc_frame: torch.Tensor, pred_proj: torch.Tensor) -> torch.Tensor:
        return self.joint_net(F.relu(enc_frame + pred_proj))


def _quantize_dynamic_int8(src_onnx: Path, dst_int8: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(src_onnx),
        model_output=str(dst_int8),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
        extra_options={"MatMulConstBOnly": True},
    )


def export_hybrid_to_onnx(
    model: RizehHybridFastConformer,
    out_dir: str | Path,
    *,
    quantize_int8: bool = True,
    left_ctx: int = 70,
    max_chunk: int = 16,
) -> dict[str, Any]:
    """Export FastConformer-Hybrid to stateful streaming ONNX (+ optional INT8) bundle."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m = model.cpu().float().eval()

    pre_wrap = PreEncodeExportWrapper(m.encoder.pre_encode).eval()
    enc_wrap = EncoderStepExportWrapper(
        m.encoder, m.joint.enc, left_ctx=left_ctx, max_chunk=max_chunk
    ).eval()
    dec_wrap = DecoderStepExportWrapper(m.decoder.prediction, m.joint.pred).eval()
    joint_wrap = JointStepExportWrapper(m.joint).eval()

    pre_path = out / "pre_encode.onnx"
    enc_path = out / "encoder_step.onnx"
    dec_path = out / "decoder_step.onnx"
    joint_path = out / "joint_step.onnx"

    dummy_mel = torch.randn(1, m.spec.n_mels, 24)
    torch.onnx.export(
        pre_wrap,
        (dummy_mel,),
        str(pre_path),
        opset_version=17,
        dynamo=False,
        input_names=["mel"],
        output_names=["x_pre"],
        dynamic_axes={"mel": {2: "t_mel"}, "x_pre": {1: "t_sub"}},
    )

    dummy_x = torch.randn(1, 2, enc_wrap.d_model)
    dummy_k = torch.zeros(enc_wrap.n_layers, enc_wrap.n_heads, left_ctx, enc_wrap.d_k)
    dummy_v = torch.zeros(enc_wrap.n_layers, enc_wrap.n_heads, left_ctx, enc_wrap.d_k)
    dummy_conv = torch.zeros(enc_wrap.n_layers, enc_wrap.d_model, enc_wrap.conv_cache_len)
    dummy_len = torch.tensor([0], dtype=torch.long)
    torch.onnx.export(
        enc_wrap,
        (dummy_x, dummy_k, dummy_v, dummy_conv, dummy_len),
        str(enc_path),
        opset_version=17,
        dynamo=False,
        input_names=["x_pre", "k_cache", "v_cache", "conv_cache", "cache_len"],
        output_names=["enc_proj", "new_k_cache", "new_v_cache", "new_conv_cache", "new_cache_len"],
        dynamic_axes={"x_pre": {1: "chunk_frames"}, "enc_proj": {1: "chunk_frames"}},
    )

    pred_hidden = m.decoder.prediction.pred_hidden
    dummy_tok = torch.tensor([[m.blank_idx]], dtype=torch.long)
    dummy_h = torch.zeros(1, 1, pred_hidden)
    dummy_c = torch.zeros(1, 1, pred_hidden)
    torch.onnx.export(
        dec_wrap,
        (dummy_tok, dummy_h, dummy_c),
        str(dec_path),
        opset_version=17,
        dynamo=False,
        input_names=["token", "h_in", "c_in"],
        output_names=["pred_proj", "h_out", "c_out"],
    )

    joint_hidden = m.joint.enc.out_features
    dummy_e = torch.randn(1, joint_hidden)
    dummy_p = torch.randn(1, joint_hidden)
    torch.onnx.export(
        joint_wrap,
        (dummy_e, dummy_p),
        str(joint_path),
        opset_version=17,
        dynamo=False,
        input_names=["enc_frame", "pred_proj"],
        output_names=["logits"],
    )

    if quantize_int8:
        _quantize_dynamic_int8(enc_path, out / "encoder_step.int8.onnx")
        _quantize_dynamic_int8(dec_path, out / "decoder_step.int8.onnx")

    fb_np = m.preprocessor.featurizer.fb.squeeze(0).detach().cpu().numpy().astype("<f4")
    win_np = m.preprocessor.featurizer.window.detach().cpu().numpy().astype("<f4")
    (out / "mel_fb.bin").write_bytes(np.ascontiguousarray(fb_np).tobytes())
    (out / "mel_window.bin").write_bytes(np.ascontiguousarray(win_np).tobytes())

    if m.tokenizer is not None:
        pieces = [m.tokenizer.sp.id_to_piece(i) for i in range(m.num_classes)]
    else:
        pieces = [f"<t{i}>" for i in range(m.num_classes)]
    (out / "tokens.json").write_text(json.dumps(pieces, ensure_ascii=False), encoding="utf-8")

    files_mb = {
        p.name: round(p.stat().st_size / (1024 * 1024), 2)
        for p in sorted(out.iterdir())
        if p.is_file()
    }
    fp32_mb = sum(
        files_mb.get(name, 0.0)
        for name in (
            "pre_encode.onnx",
            "encoder_step.onnx",
            "decoder_step.onnx",
            "joint_step.onnx",
            "mel_fb.bin",
            "mel_window.bin",
            "tokens.json",
        )
    )
    int8_mb = sum(
        files_mb.get(name, 0.0)
        for name in (
            "pre_encode.onnx",
            "encoder_step.int8.onnx",
            "decoder_step.int8.onnx",
            "joint_step.onnx",
            "mel_fb.bin",
            "mel_window.bin",
            "tokens.json",
        )
    )

    cfg = {
        "arch": asdict(m.spec),
        "sample_rate": int(m.preprocessor.featurizer.sample_rate),
        "n_fft": int(m.preprocessor.featurizer.n_fft),
        "win_length": int(m.preprocessor.featurizer.win_length),
        "hop_length": int(m.preprocessor.featurizer.hop_length),
        "n_mels": int(m.preprocessor.featurizer.n_mels),
        "preemph": float(m.preprocessor.featurizer.preemph or 0.0),
        "n_layers": int(enc_wrap.n_layers),
        "n_heads": int(enc_wrap.n_heads),
        "d_model": int(enc_wrap.d_model),
        "d_k": int(enc_wrap.d_k),
        "left_ctx": int(left_ctx),
        "max_chunk": int(max_chunk),
        "conv_cache_len": int(enc_wrap.conv_cache_len),
        "pred_hidden": int(pred_hidden),
        "joint_hidden": int(joint_hidden),
        "vocab_size": int(m.num_classes),
        "blank_idx": int(m.blank_idx),
        "has_int8": bool(quantize_int8),
        "files_mb": files_mb,
        "fp32_bundle_mb": round(fp32_mb, 2),
        "int8_bundle_mb": round(int8_mb, 2) if quantize_int8 else None,
    }
    (out / "streaming_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg


def compute_log_mel_numpy(
    wav_16k: np.ndarray,
    mel_fb: np.ndarray,
    mel_window: np.ndarray,
    *,
    preemph: float = 0.97,
    n_fft: int = 512,
    hop_length: int = 160,
    win_length: int = 400,
) -> tuple[np.ndarray, int]:
    """Pure NumPy replica of `NeMoFilterbankFeaturizer` (`(1, 80, T_mel)`, `seq_len`)."""
    x = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
    n = int(x.shape[0])
    if n == 0:
        return np.zeros((1, mel_fb.shape[0], 0), dtype=np.float32), 0

    if preemph > 0.0:
        x_p = np.empty_like(x)
        x_p[0] = x[0]
        if n > 1:
            x_p[1:] = x[1:] - preemph * x[:-1]
    else:
        x_p = x

    win_full = np.zeros(n_fft, dtype=np.float32)
    left_pad = (n_fft - win_length) // 2
    win_full[left_pad : left_pad + win_length] = mel_window

    pad = n_fft // 2
    padded = np.pad(x_p, (pad, pad), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop_length] * win_full
    spec = np.fft.rfft(frames, n=n_fft, axis=-1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)  # (T, F)
    mel = power @ mel_fb.T  # (T, 80)
    log_mel = np.log(mel + np.float32(math.ldexp(1.0, -24))).T  # (80, T)

    seq_len = n // hop_length
    if seq_len < log_mel.shape[1]:
        log_mel[:, seq_len:] = 0.0
    return np.ascontiguousarray(log_mel[None, :, :], dtype=np.float32), int(seq_len)


def calc_subsampling_length(mel_seq_len: int) -> int:
    """Replica of `DwStridingCausalSubsampling.calc_length`."""
    length = float(mel_seq_len)
    for _ in range(3):
        length = math.floor(length / 2.0) + 1.0
    return max(0, int(length))


def decode_pieces(tokens: list[int], pieces: list[str]) -> str:
    """SentencePiece-compatible piece decoding using `tokens.json` only."""
    if not tokens:
        return ""
    raw = "".join(pieces[t] for t in tokens if 0 <= t < len(pieces))
    return raw.replace("\u2581", " ").strip()


def _to_numpy_1d(chunk: Any) -> np.ndarray:
    if isinstance(chunk, torch.Tensor):
        return chunk.detach().cpu().float().numpy().reshape(-1)
    return np.asarray(chunk, dtype=np.float32).reshape(-1)


class OnnxHybridStream:
    """Drop-in CPU streaming STT engine backed by stateful ONNX Runtime sessions."""

    supports_chunk_frames: bool = True

    def __init__(
        self,
        bundle_dir: str | Path,
        *,
        use_int8: bool = True,
        threads: int = 4,
    ) -> None:
        import onnxruntime as ort

        self.bundle_dir = Path(bundle_dir)
        self.cfg = json.loads((self.bundle_dir / "streaming_config.json").read_text(encoding="utf-8"))
        self.pieces: list[str] = json.loads((self.bundle_dir / "tokens.json").read_text(encoding="utf-8"))
        self.mel_fb = np.frombuffer(
            (self.bundle_dir / "mel_fb.bin").read_bytes(), dtype="<f4"
        ).reshape(int(self.cfg["n_mels"]), int(self.cfg["n_fft"]) // 2 + 1)
        self.mel_window = np.frombuffer(
            (self.bundle_dir / "mel_window.bin").read_bytes(), dtype="<f4"
        ).reshape(int(self.cfg["win_length"]))

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(threads))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        suf = ".int8.onnx" if (use_int8 and self.cfg.get("has_int8")) else ".onnx"
        self.using_int8 = suf == ".int8.onnx"
        providers = ["CPUExecutionProvider"]

        self.pre_sess = ort.InferenceSession(str(self.bundle_dir / "pre_encode.onnx"), opts, providers=providers)
        self.enc_sess = ort.InferenceSession(str(self.bundle_dir / f"encoder_step{suf}"), opts, providers=providers)
        self.dec_sess = ort.InferenceSession(str(self.bundle_dir / f"decoder_step{suf}"), opts, providers=providers)
        self.joint_sess = ort.InferenceSession(str(self.bundle_dir / "joint_step.onnx"), opts, providers=providers)

    def _init_state(self) -> dict[str, Any]:
        c = self.cfg
        blank = np.array([[int(c["blank_idx"])]], dtype=np.int64)
        h0 = np.zeros((1, 1, int(c["pred_hidden"])), dtype=np.float32)
        c0 = np.zeros((1, 1, int(c["pred_hidden"])), dtype=np.float32)
        pred_proj, h_out, c_out = self.dec_sess.run(None, {"token": blank, "h_in": h0, "c_in": c0})
        return {
            "wav_buf": np.zeros(0, dtype=np.float32),
            "buf_start": 0,
            "received": 0,
            "next_frame": 0,
            "tokens": [],
            "pred_proj": pred_proj,
            "pred_h": h_out,
            "pred_c": c_out,
            "k_cache": np.zeros((c["n_layers"], c["n_heads"], c["left_ctx"], c["d_k"]), dtype=np.float32),
            "v_cache": np.zeros((c["n_layers"], c["n_heads"], c["left_ctx"], c["d_k"]), dtype=np.float32),
            "conv_cache": np.zeros((c["n_layers"], c["d_model"], c["conv_cache_len"]), dtype=np.float32),
            "cache_len": np.array([0], dtype=np.int64),
        }

    def stream_step(
        self,
        chunk_16k: torch.Tensor | np.ndarray,
        state: dict[str, Any] | None = None,
        *,
        final: bool = False,
        chunk_frames: int = 2,
    ) -> tuple[str, dict[str, Any]]:
        step_frames = max(1, min(int(self.cfg["max_chunk"]), int(chunk_frames)))
        if state is None:
            state = self._init_state()

        chunk = _to_numpy_1d(chunk_16k)
        if chunk.shape[0] > 0:
            state["wav_buf"] = np.concatenate([state["wav_buf"], chunk], axis=0)
            state["received"] += int(chunk.shape[0])

        total_frames = state["received"] // 1280
        emit_until = total_frames if final else max(0, total_frames - 1)
        if not final:
            emit_until = (
                state["next_frame"]
                + ((emit_until - state["next_frame"]) // step_frames) * step_frames
            )

        if emit_until > state["next_frame"] or (final and state["wav_buf"].shape[0] > 0):
            mel, mel_seq_len = compute_log_mel_numpy(
                state["wav_buf"],
                self.mel_fb,
                self.mel_window,
                preemph=float(self.cfg["preemph"]),
                n_fft=int(self.cfg["n_fft"]),
                hop_length=int(self.cfg["hop_length"]),
                win_length=int(self.cfg["win_length"]),
            )
            (x_pre,) = self.pre_sess.run(None, {"mel": mel})
            enc_len = min(int(x_pre.shape[1]), calc_subsampling_length(mel_seq_len))
            buf_start_frame = state["buf_start"] // 1280
            local_start = max(0, state["next_frame"] - buf_start_frame)
            local_end = enc_len if final else min(enc_len, emit_until - buf_start_frame)

            if local_end > local_start:
                enc_chunks: list[np.ndarray] = []
                k_c = state["k_cache"]
                v_c = state["v_cache"]
                conv_c = state["conv_cache"]
                c_len = state["cache_len"]
                for s in range(local_start, local_end, step_frames):
                    e = min(s + step_frames, local_end)
                    ep, k_c, v_c, conv_c, c_len = self.enc_sess.run(
                        None,
                        {
                            "x_pre": np.ascontiguousarray(x_pre[:, s:e], dtype=np.float32),
                            "k_cache": k_c,
                            "v_cache": v_c,
                            "conv_cache": conv_c,
                            "cache_len": c_len,
                        },
                    )
                    enc_chunks.append(ep[0])
                state["k_cache"] = k_c
                state["v_cache"] = v_c
                state["conv_cache"] = conv_c
                state["cache_len"] = c_len

                e_proj = np.concatenate(enc_chunks, axis=0)
                blank_idx = int(self.cfg["blank_idx"])
                for t in range(e_proj.shape[0]):
                    et = e_proj[t : t + 1]
                    for _ in range(8):
                        (logits,) = self.joint_sess.run(
                            None, {"enc_frame": et, "pred_proj": state["pred_proj"]}
                        )
                        tok = int(np.argmax(logits[0]))
                        if tok == blank_idx:
                            break
                        state["tokens"].append(tok)
                        tok_arr = np.array([[tok]], dtype=np.int64)
                        p_out, h_out, c_out = self.dec_sess.run(
                            None, {"token": tok_arr, "h_in": state["pred_h"], "c_in": state["pred_c"]}
                        )
                        state["pred_proj"] = p_out
                        state["pred_h"] = h_out
                        state["pred_c"] = c_out
                state["next_frame"] = buf_start_frame + local_end

            keep_frame = max(0, state["next_frame"] - 4)
            keep_sample = keep_frame * 1280
            if keep_sample > state["buf_start"]:
                drop = keep_sample - state["buf_start"]
                state["wav_buf"] = state["wav_buf"][drop:].copy()
                state["buf_start"] = keep_sample

        return decode_pieces(state["tokens"], self.pieces), state

    def finish_stream(
        self, state: dict[str, Any] | None, *, chunk_frames: int = 2
    ) -> tuple[str, dict[str, Any] | None]:
        if state is None:
            return "", None
        return self.stream_step(np.zeros(0, dtype=np.float32), state, final=True, chunk_frames=chunk_frames)
