"""Real-time stateful DSP pre-processing & adaptive spectral denoising for 16 kHz speech."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class DenoiseResult:
    clean_wav: torch.Tensor
    raw_rms: float
    clean_rms: float
    est_snr_db: float


class StatefulBiquadFilter:
    """2nd-order Butterworth IIR filter preserving Direct-Form II Transposed state across chunks."""

    def __init__(self, b: tuple[float, float, float], a: tuple[float, float]) -> None:
        self.b0, self.b1, self.b2 = b
        self.a1, self.a2 = a
        self.z1 = 0.0
        self.z2 = 0.0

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
        self._frames_seen = 0
        self.last_snr_db = 0.0

    def process(self, chunk: torch.Tensor) -> torch.Tensor:
        x_in = chunk.detach().float().flatten()
        if x_in.numel() == 0:
            return x_in
        self.in_buf = torch.cat([self.in_buf, x_in], dim=0)

        out_hops: list[torch.Tensor] = []
        snr_accum = 0.0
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

        if n_frames > 0:
            self.last_snr_db = max(-10.0, min(45.0, snr_accum / n_frames))

        if not out_hops:
            return torch.zeros(0, dtype=torch.float32)
        clean = torch.cat(out_hops, dim=0)
        # Keep exact input chunk length (left-over sub-hop samples stay queued in in_buf)
        if clean.numel() < x_in.numel():
            clean = F.pad(clean, (0, x_in.numel() - clean.numel()))
        return clean[: x_in.numel()]


class StreamingSpeechEnhancer:
    """Dedicated real-time DSP front-end: 4th-order 85 Hz HPF -> 7.6 kHz LPF -> Wiener -> AGC."""

    def __init__(
        self,
        sample_rate: int = 16000,
        target_rms: float = 0.055,
        max_agc_gain: float = 4.5,
        gate_rms: float = 0.012,
    ) -> None:
        self.hp1 = StatefulBiquadFilter.butterworth_highpass(85.0, sample_rate)
        self.hp2 = StatefulBiquadFilter.butterworth_highpass(85.0, sample_rate)
        self.lp = StatefulBiquadFilter.butterworth_lowpass(7600.0, sample_rate)
        self.wiener = StreamingWienerDenoiser(
            n_fft=512, hop_length=160, over_subtraction=1.6, min_gain=0.10
        )
        self.target_rms = target_rms
        self.max_agc_gain = max_agc_gain
        self.gate_rms = gate_rms
        self.agc_gain = 1.0

    def reset(self) -> None:
        self.hp1.reset()
        self.hp2.reset()
        self.lp.reset()
        self.wiener.reset()
        self.agc_gain = 1.0

    def process_chunk(self, raw_chunk_16k: torch.Tensor) -> DenoiseResult:
        raw = raw_chunk_16k.detach().float().flatten()
        raw_rms = float(raw.pow(2).mean().sqrt()) if raw.numel() else 0.0
        if raw.numel() == 0:
            return DenoiseResult(raw, 0.0, 0.0, 0.0)

        x = self.lp.process(self.hp2.process(self.hp1.process(raw)))
        x = self.wiener.process(x)
        clean_rms = float(x.pow(2).mean().sqrt())

        if clean_rms >= self.gate_rms and self.wiener.last_snr_db >= 5.0:
            desired_gain = min(self.max_agc_gain, max(0.5, self.target_rms / clean_rms))
            self.agc_gain = 0.70 * self.agc_gain + 0.30 * desired_gain
        else:
            # Smoothly attenuate low-SNR background noise rather than boosting it
            self.agc_gain = 0.50 * self.agc_gain + 0.50 * 0.25

        out = torch.tanh(x * self.agc_gain * 1.05) / 1.05
        out_rms = float(out.pow(2).mean().sqrt())
        return DenoiseResult(
            clean_wav=out,
            raw_rms=raw_rms,
            clean_rms=out_rms,
            est_snr_db=self.wiener.last_snr_db,
        )
