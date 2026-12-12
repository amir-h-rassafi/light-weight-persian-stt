"""Real-time stateful DSP pre-processing & adaptive spectral denoising for 16 kHz speech."""

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class DenoiseResult:
    clean_wav: torch.Tensor
    raw_rms: float
    clean_rms: float
    est_snr_db: float
    viz: dict[str, Any] | None = None


class StatefulBiquadFilter:
    """2nd-order Butterworth IIR filter preserving Direct-Form II Transposed state across chunks."""

    def __init__(self, b: tuple[float, float, float], a: tuple[float, float]) -> None:
        self.b0, self.b1, self.b2 = b
        self.a1, self.a2 = a
        self.z1 = 0.0
        self.z2 = 0.0

    def freq_response_mag(self, n_fft: int = 512) -> torch.Tensor:
        """Exact transfer magnitude |H(e^{jw})| across rfft bins (0..Fs/2)."""
        k = torch.arange(n_fft // 2 + 1, dtype=torch.float64)
        w = 2.0 * math.pi * k / float(n_fft)
        ejw1 = torch.complex(torch.cos(-w), torch.sin(-w))
        ejw2 = torch.complex(torch.cos(-2.0 * w), torch.sin(-2.0 * w))
        num = self.b0 + self.b1 * ejw1 + self.b2 * ejw2
        den = 1.0 + self.a1 * ejw1 + self.a2 * ejw2
        return (num.abs() / den.abs().clamp_min(1e-12)).float()

    @classmethod
    def butterworth_highpass(cls, cutoff_hz: float, sample_rate: int = 16000) -> "StatefulBiquadFilter":
        w0 = 2.0 * math.pi * cutoff_hz / sample_rate
        cos_w = math.cos(w0)
        alpha = math.sin(w0) / math.sqrt(2.0)
        a0 = 1.0 + alpha
        return cls(
            b=((1.0 + cos_w) / (2.0 * a0), -(1.0 + cos_w) / a0, (1.0 + cos_w) / (2.0 * a0)),
            a=(-2.0 * cos_w / a0, (1.0 - alpha) / a0),
        )

    @classmethod
    def butterworth_lowpass(cls, cutoff_hz: float, sample_rate: int = 16000) -> "StatefulBiquadFilter":
        w0 = 2.0 * math.pi * cutoff_hz / sample_rate
        cos_w = math.cos(w0)
        alpha = math.sin(w0) / math.sqrt(2.0)
        a0 = 1.0 + alpha
        return cls(
            b=((1.0 - cos_w) / (2.0 * a0), (1.0 - cos_w) / a0, (1.0 - cos_w) / (2.0 * a0)),
            a=(-2.0 * cos_w / a0, (1.0 - alpha) / a0),
        )

    def reset(self) -> None:
        self.z1 = 0.0
        self.z2 = 0.0

    def process(self, x: torch.Tensor) -> torch.Tensor:
        samples = x.detach().float().flatten().tolist()
        b0, b1, b2 = self.b0, self.b1, self.b2
        a1, a2 = self.a1, self.a2
        z1, z2 = self.z1, self.z2
        out = [0.0] * len(samples)
        for i, xi in enumerate(samples):
            yi = b0 * xi + z1
            z1 = b1 * xi - a1 * yi + z2
            z2 = b2 * xi - a2 * yi
            out[i] = yi
        self.z1, self.z2 = z1, z2
        return torch.tensor(out, dtype=torch.float32)


class StreamingWienerDenoiser:
    """Overlap-add adaptive Wiener spectral denoiser with 22 ms causal lookahead."""

    def __init__(
        self,
        n_fft: int = 512,
        hop_length: int = 160,
        over_subtraction: float = 1.15,
        min_gain: float = 0.18,
    ) -> None:
        self.n_fft = n_fft
        self.hop = hop_length
        self.over_sub = over_subtraction
        self.min_gain = min_gain
        self.win = torch.hann_window(n_fft, periodic=True)
        self.win_sq = self.win.pow(2)
        self.n_bins = n_fft // 2 + 1
        self.reset()

    def reset(self) -> None:
        # Pre-seed n_fft - hop zeros so each N-sample chunk yields exactly N denoised samples.
        self.in_buf = torch.zeros(self.n_fft - self.hop, dtype=torch.float32)
        self.ola_buf = torch.zeros(self.n_fft, dtype=torch.float32)
        self.ola_norm = torch.zeros(self.n_fft, dtype=torch.float32)
        self.noise_psd = torch.full((self.n_bins,), 1e-6, dtype=torch.float32)
        self.smooth_power = torch.zeros(self.n_bins, dtype=torch.float32)
        self.prev_post_gain_power = torch.zeros(self.n_bins, dtype=torch.float32)
        self.last_mean_gain = torch.ones(self.n_bins, dtype=torch.float32)
        self.last_frame_gains: list[torch.Tensor] = []
        self._frames_seen = 0
        self.last_snr_db = 0.0

    def process(self, chunk: torch.Tensor) -> torch.Tensor:
        x_in = chunk.detach().float().flatten()
        if x_in.numel() == 0:
            self.last_frame_gains = []
            return x_in
        self.in_buf = torch.cat([self.in_buf, x_in], dim=0)

        out_hops: list[torch.Tensor] = []
        frame_gains: list[torch.Tensor] = []
        snr_accum = 0.0
        gain_accum = torch.zeros(self.n_bins, dtype=torch.float32)
        n_frames = 0

        while self.in_buf.numel() >= self.n_fft:
            frame = self.in_buf[: self.n_fft]
            spec = torch.fft.rfft(frame * self.win)
            power = spec.abs().pow(2)

            if self._frames_seen == 0:
                self.smooth_power = power.clone()
                self.noise_psd = (1.5 * power).clamp_min(1e-7)
            else:
                self.smooth_power = 0.65 * self.smooth_power + 0.35 * power

            post_snr = self.smooth_power / self.noise_psd.clamp_min(1e-10)
            speech_present = float(post_snr.max()) >= 4.5 or float(torch.quantile(post_snr, 0.85)) >= 2.2
            if self._frames_seen < 4 or not speech_present:
                self.noise_psd = 0.85 * self.noise_psd + 0.15 * self.smooth_power
            else:
                # Only update quiet bins during speech so narrowband formants are never absorbed
                quiet_bins = post_snr < 2.0
                slow = torch.minimum(
                    self.noise_psd * 1.002, 0.98 * self.noise_psd + 0.02 * self.smooth_power
                )
                self.noise_psd = torch.where(quiet_bins, slow, self.noise_psd)

            inst_snr = (post_snr - self.over_sub).clamp_min(0.0)
            dd_snr = 0.75 * (self.prev_post_gain_power / self.noise_psd.clamp_min(1e-10)) + 0.25 * inst_snr
            dd_smooth = F.avg_pool1d(dd_snr.view(1, 1, -1), kernel_size=3, stride=1, padding=1).view(-1)
            gain = (dd_smooth / (1.0 + dd_smooth)).clamp(min=self.min_gain, max=1.0)
            gain_accum += gain
            frame_gains.append(gain)

            clean_spec = spec * gain
            self.prev_post_gain_power = clean_spec.abs().pow(2)
            synth = torch.fft.irfft(clean_spec, n=self.n_fft) * self.win

            self.ola_buf += synth
            self.ola_norm += self.win_sq
            emit = self.ola_buf[: self.hop] / self.ola_norm[: self.hop].clamp_min(1e-6)
            out_hops.append(emit)

            self.ola_buf = F.pad(self.ola_buf[self.hop :], (0, self.hop))
            self.ola_norm = F.pad(self.ola_norm[self.hop :], (0, self.hop))
            self.in_buf = self.in_buf[self.hop :]

            sig_p = float(self.prev_post_gain_power.sum())
            noise_p = float(self.noise_psd.sum()) + 1e-10
            snr_accum += 10.0 * math.log10(max(sig_p / noise_p, 1e-2))
            n_frames += 1
            self._frames_seen += 1

        self.last_frame_gains = frame_gains
        if n_frames > 0:
            self.last_snr_db = max(-10.0, min(45.0, snr_accum / n_frames))
            self.last_mean_gain = gain_accum / float(n_frames)

        if not out_hops:
            return torch.zeros(0, dtype=torch.float32)
        clean = torch.cat(out_hops, dim=0)
        # Keep exact input chunk length (left-over sub-hop samples stay queued in in_buf)
        if clean.numel() < x_in.numel():
            clean = F.pad(clean, (0, x_in.numel() - clean.numel()))
        return clean[: x_in.numel()]


class StreamingSpeechEnhancer:
    """Dedicated real-time DSP front-end supporting 'raw', 'hpf' (IIR-only), and 'full' modes."""

    VALID_MODES = ("raw", "hpf", "full")

    def __init__(
        self,
        sample_rate: int = 16000,
        target_rms: float = 0.055,
        max_agc_gain: float = 4.5,
        gate_rms: float = 0.008,
        mode: str = "full",
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unknown DSP mode {mode!r}; expected one of {self.VALID_MODES}")
        self.mode = mode
        self.hp1 = StatefulBiquadFilter.butterworth_highpass(85.0, sample_rate)
        self.hp2 = StatefulBiquadFilter.butterworth_highpass(85.0, sample_rate)
        self.lp = StatefulBiquadFilter.butterworth_lowpass(6400.0, sample_rate)
        self.wiener = StreamingWienerDenoiser(
            n_fft=512, hop_length=160, over_subtraction=1.25, min_gain=0.14
        )
        self.biquad_mag_257 = (
            self.hp1.freq_response_mag(512)
            * self.hp2.freq_response_mag(512)
            * self.lp.freq_response_mag(512)
        ).clamp_min(1e-3)
        self.spec_power_norm = float(self.wiener.win.sum().pow(2)) * 0.25
        self.target_rms = target_rms
        self.max_agc_gain = max_agc_gain
        self.gate_rms = gate_rms
        self.agc_gain = 1.0
        self._viz_raw_tail = torch.zeros(192, dtype=torch.float32)
        self._viz_out_tail = torch.zeros(192, dtype=torch.float32)
        self._viz_raw_ema: torch.Tensor | None = None
        self._viz_clean_ema: torch.Tensor | None = None

    def reset(self) -> None:
        self.hp1.reset()
        self.hp2.reset()
        self.lp.reset()
        self.wiener.reset()
        self.agc_gain = 1.0
        self._viz_raw_tail.zero_()
        self._viz_out_tail.zero_()
        self._viz_raw_ema = None
        self._viz_clean_ema = None

    def _pool64(self, vec: torch.Tensor, *, decimals: int = 1) -> list[Any]:
        if vec.dim() == 1:
            pooled = F.adaptive_avg_pool1d(vec.view(1, 1, -1), 64).view(-1)
            return [round(float(v), decimals) for v in pooled]
        pooled_2d = F.adaptive_avg_pool1d(vec.unsqueeze(1), 64).squeeze(1)
        return [[round(float(v), decimals) for v in row] for row in pooled_2d]

    def _spec_db_64(self, wav: torch.Tensor) -> list[float]:
        frames = wav.unfold(0, 512, 160) * self.wiener.win
        power = torch.fft.rfft(frames).abs().pow(2).mean(dim=0) / self.spec_power_norm
        db = (10.0 * torch.log10(power.clamp_min(1e-9))).clamp(-85.0, 0.0)
        return self._pool64(db)

    def _smooth_hop_frames(
        self,
        wav: torch.Tensor,
        tail: torch.Tensor,
        prev_ema: torch.Tensor | None,
    ) -> tuple[list[list[float]], torch.Tensor, torch.Tensor | None]:
        """Compute EMA-smoothed 20 ms hop spectra on a shared scale."""
        padded = torch.cat([tail, wav], dim=0)
        new_tail = padded[-192:].clone()
        if padded.numel() < 512:
            return [], new_tail, prev_ema
        hop_frames = padded.unfold(0, 512, 320) * self.wiener.win
        hop_pow = torch.fft.rfft(hop_frames).abs().pow(2) / self.spec_power_norm
        hop_db = (10.0 * torch.log10(hop_pow.clamp_min(1e-9))).clamp(-85.0, 0.0)
        smoothed = []
        cur = prev_ema
        for row in hop_db:
            cur = row if cur is None else (0.35 * cur + 0.65 * row)
            smoothed.append(cur)
        return self._pool64(torch.stack(smoothed)), new_tail, cur

    def _build_viz(self, raw: torch.Tensor, out: torch.Tensor) -> dict[str, Any]:
        if self.mode == "raw":
            flat_zero = [0.0] * 64
            base_mag = torch.ones_like(self.biquad_mag_257)
            total_gain = base_mag
            biquad_db_list = flat_zero
            filter_db_list = flat_zero
        elif self.mode == "hpf":
            base_mag = self.biquad_mag_257
            total_gain = base_mag
            biquad_db = (20.0 * torch.log10(base_mag)).clamp(-36.0, 0.0)
            biquad_db_list = self._pool64(biquad_db)
            filter_db_list = biquad_db_list
        else:
            base_mag = self.biquad_mag_257
            total_gain = (base_mag * self.wiener.last_mean_gain).clamp_min(1e-3)
            filter_db = (20.0 * torch.log10(total_gain)).clamp(-36.0, 0.0)
            biquad_db = (20.0 * torch.log10(base_mag)).clamp(-36.0, 0.0)
            filter_db_list = self._pool64(filter_db)
            biquad_db_list = self._pool64(biquad_db)

        noise_pow = self.wiener.noise_psd / self.spec_power_norm
        noise_db = (10.0 * torch.log10(noise_pow.clamp_min(1e-9))).clamp(-85.0, 0.0)

        # Build apples-to-apples 20 ms hop frames (320 samples/frame -> 8 frames per 160 ms chunk)
        raw_frames, self._viz_raw_tail, self._viz_raw_ema = self._smooth_hop_frames(
            raw, self._viz_raw_tail, self._viz_raw_ema
        )
        clean_frames, self._viz_out_tail, self._viz_clean_ema = self._smooth_hop_frames(
            out, self._viz_out_tail, self._viz_clean_ema
        )

        n_out = min(len(raw_frames), len(clean_frames))
        raw_frames = raw_frames[:n_out]
        clean_frames = clean_frames[:n_out]
        if self.mode == "full" and self.wiener.last_frame_gains and n_out > 0:
            raw_gains = torch.stack(self.wiener.last_frame_gains)
            n_g = raw_gains.shape[0]
            gain_rows = []
            for idx_f in range(n_out):
                s = (idx_f * n_g) // n_out
                e = max(s + 1, ((idx_f + 1) * n_g) // n_out)
                g_frame = (base_mag * raw_gains[s:e].mean(dim=0)).clamp_min(1e-3)
                gain_rows.append((20.0 * torch.log10(g_frame)).clamp(-36.0, 0.0))
            filt_frames = self._pool64(torch.stack(gain_rows))
        else:
            filt_frames = [list(filter_db_list) for _ in range(n_out)]

        frames_20ms = [
            {
                "raw_spec_db": rs,
                "clean_spec_db": cs,
                "filter_gain_db": fg,
                "removed_db": [round(max(0.0, -float(v)), 1) for v in fg],
            }
            for rs, cs, fg in zip(raw_frames, clean_frames, filt_frames, strict=True)
        ]

        idx = torch.linspace(0, raw.numel() - 1, steps=64).long()
        return {
            "raw_spec_db": self._spec_db_64(raw),
            "filter_gain_db": filter_db_list,
            "biquad_db": biquad_db_list,
            "clean_spec_db": self._spec_db_64(out),
            "noise_db": self._pool64(noise_db),
            "raw_wave": [round(float(v), 4) for v in raw[idx]],
            "clean_wave": [round(float(v), 4) for v in out[idx]],
            "frames": frames_20ms,
        }

    def process_chunk(
        self, raw_chunk_16k: torch.Tensor, *, include_viz: bool = False
    ) -> DenoiseResult:
        raw = raw_chunk_16k.detach().float().flatten()
        raw_rms = float(raw.pow(2).mean().sqrt()) if raw.numel() else 0.0
        if raw.numel() == 0:
            return DenoiseResult(raw, 0.0, 0.0, 0.0)

        if self.mode == "raw":
            out = viz_target = raw
            out_rms = raw_rms
            snr_db = 20.0
        elif self.mode == "hpf":
            out = viz_target = self.lp.process(self.hp2.process(self.hp1.process(raw)))
            out_rms = float(out.pow(2).mean().sqrt())
            snr_db = 20.0
        else:
            x = self.lp.process(self.hp2.process(self.hp1.process(raw)))
            x = self.wiener.process(x)
            viz_target = x
            clean_rms = float(x.pow(2).mean().sqrt())

            snr_db = self.wiener.last_snr_db
            if clean_rms >= self.gate_rms and snr_db >= 5.0:
                desired_gain = min(self.max_agc_gain, max(0.5, self.target_rms / clean_rms))
                self.agc_gain = 0.70 * self.agc_gain + 0.30 * desired_gain
            elif snr_db < 3.0:
                self.agc_gain = 0.55 * self.agc_gain + 0.45 * 0.25
            else:
                self.agc_gain = 0.90 * self.agc_gain + 0.10 * 1.0

            out = torch.tanh(x * self.agc_gain * 1.05) / 1.05
            out_rms = float(out.pow(2).mean().sqrt())

        viz = self._build_viz(raw, viz_target) if (include_viz and raw.numel() >= 512) else None
        return DenoiseResult(
            clean_wav=out,
            raw_rms=raw_rms,
            clean_rms=out_rms,
            est_snr_db=snr_db,
            viz=viz,
        )
