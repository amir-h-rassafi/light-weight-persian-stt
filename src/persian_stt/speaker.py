"""Parallel feature-based speaker embedding, Silero VAD, and 20-speaker online tracker."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio


@dataclass(frozen=True)
class SpeakerDecision:
    speaker_id: str
    is_same_speaker: bool
    is_new_speaker: bool
    similarity: float


@dataclass(frozen=True)
class SpeakerStep:
    decision: SpeakerDecision | None
    turn_ended: bool
    num_speakers: int
    embedded_this_step: bool = False
    switched_from: str | None = None


@dataclass(frozen=True)
class SpeakerFeatures:
    fbank_cmn: torch.Tensor  # (T, 80) mean-normalized Kaldi log-fbank
    pitch_hz: float
    energy_rms: float


class SpeakerEmbedder(Protocol):
    def __call__(self, wav_16k: torch.Tensor) -> torch.Tensor:
        """Extract a 1D L2-normalized speaker embedding from clean 16 kHz mono audio."""


def _estimate_pitch_hz(wav: torch.Tensor, sample_rate: int = 16000) -> float:
    """Estimate voiced fundamental pitch (80-400 Hz) via normalized autocorrelation."""
    x = wav - wav.mean()
    energy = float(x.pow(2).sum())
    if energy <= 1e-8 or x.numel() < 400:
        return 0.0
    # Analyze up to last 0.5s for fast per-chunk execution
    seg = x[-min(x.numel(), sample_rate // 2) :]
    min_lag, max_lag = sample_rate // 400, sample_rate // 80  # 40..200 samples
    if seg.numel() <= max_lag + 1:
        return 0.0
    n_fft = 1 << (seg.numel() * 2 - 1).bit_length()
    spec = torch.fft.rfft(seg, n=n_fft)
    acf = torch.fft.irfft(spec * spec.conj(), n=n_fft)[: max_lag + 1]
    acf0 = float(acf[0].clamp_min(1e-8))
    norm_acf = acf[min_lag : max_lag + 1] / acf0
    peak_val, peak_idx = norm_acf.max(dim=0)
    if float(peak_val) < 0.35:
        return 0.0
    return round(sample_rate / float(min_lag + int(peak_idx)), 1)


def extract_speaker_features(
    clean_wav_16k: torch.Tensor, sample_rate: int = 16000
) -> SpeakerFeatures:
    """Extract 80-bin CMN Kaldi Log-Fbank + F0 pitch + RMS from clean denoised speech."""
    wav = clean_wav_16k.detach().cpu().float().flatten()
    if wav.numel() < 512:
        wav = F.pad(wav, (0, 512 - wav.numel()))
    fbank = torchaudio.compliance.kaldi.fbank(
        wav.unsqueeze(0) * 32768.0,
        sample_frequency=float(sample_rate),
        num_mel_bins=80,
        frame_length=25.0,
        frame_shift=10.0,
        dither=0.0,
        snip_edges=False,
    )
    fbank_cmn = fbank - fbank.mean(dim=0, keepdim=True)
    rms = float(wav.pow(2).mean().sqrt())
    return SpeakerFeatures(fbank_cmn=fbank_cmn, pitch_hz=_estimate_pitch_hz(wav, sample_rate), energy_rms=rms)


class MelStatsEmbedder(torch.nn.Module):
    """Zero-download PyTorch voiceprint fallback when no ONNX speaker model is loaded."""

    def __init__(self, sample_rate: int = 16000, n_mels: int = 40) -> None:
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=512,
            win_length=400,
            hop_length=160,
            n_mels=n_mels,
        )

    @torch.inference_mode()
    def forward(self, wav_16k: torch.Tensor) -> torch.Tensor:
        wav = wav_16k.detach().float().flatten()
        if wav.numel() < 512:
            wav = F.pad(wav, (0, 512 - wav.numel()))
        log_mel = torch.log(self.mel(wav.unsqueeze(0)).squeeze(0) + 1e-6)
        mean = log_mel.mean(dim=-1)
        std = log_mel.std(dim=-1, unbiased=False)
        delta_std = (
            (log_mel[:, 1:] - log_mel[:, :-1]).std(dim=-1, unbiased=False)
            if log_mel.shape[-1] >= 2
            else torch.zeros_like(mean)
        )
        return F.normalize(torch.cat([mean, std, delta_std], dim=0), p=2, dim=0)


class CamPlusOnnxEmbedder:
    """Direct ONNX Runtime CAM++ 512-d speaker encoder driven by extract_speaker_features."""

    def __init__(self, model_path: str, num_threads: int = 2) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        self.session = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, wav_16k: torch.Tensor) -> torch.Tensor:
        feats = extract_speaker_features(wav_16k)
        x = feats.fbank_cmn.unsqueeze(0).numpy().astype(np.float32)
        emb = self.session.run(None, {self.input_name: x})[0][0]
        return F.normalize(torch.from_numpy(emb.copy()), p=2, dim=0)


OnnxSpeakerEmbedder = CamPlusOnnxEmbedder


class SherpaSpeakerEmbedder:
    """Thread-safe Sherpa-ONNX SpeakerEmbeddingExtractor (supports ResNet, TitaNet, ERes2Net, CAM++)."""

    def __init__(self, model_path: str, num_threads: int = 2, provider: str = "cpu") -> None:
        import threading

        import sherpa_onnx

        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(model_path),
            num_threads=num_threads,
            provider=provider,
            debug=False,
        )
        self.model_path = str(model_path)
        self.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        self._lock = threading.Lock()

    def __call__(self, wav_16k: torch.Tensor) -> torch.Tensor:
        samples = wav_16k.detach().cpu().float().flatten()
        if samples.numel() < 1600:
            samples = F.pad(samples, (0, 1600 - samples.numel()))
        arr = samples.numpy().astype(np.float32)
        with self._lock:
            stream = self.extractor.create_stream()
            stream.accept_waveform(16000, arr)
            stream.input_finished()
            vec = self.extractor.compute(stream)
        return F.normalize(torch.tensor(vec, dtype=torch.float32), p=2, dim=0)


class SileroVoiceActivity:
    """Stateful ONNX Runtime Silero VAD with anti-click onset debounce and speech-band gate."""

    def __init__(
        self,
        model_path: str,
        onset_threshold: float = 0.52,
        hold_threshold: float = 0.35,
        min_onset_frames: int = 2,
        min_speech_band_ratio: float = 0.35,
    ) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        self.onset = onset_threshold
        self.hold = hold_threshold
        self.min_onset_frames = max(1, int(min_onset_frames))
        self.min_speech_band_ratio = float(min_speech_band_ratio)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._sr = np.array(16000, dtype=np.int64)
        self._context = np.zeros((1, 64), dtype=np.float32)
        self._active = False
        self._consec_onset = 0

    def reset(self) -> None:
        self._state.fill(0.0)
        self._context.fill(0.0)
        self._active = False
        self._consec_onset = 0

    @staticmethod
    def _speech_band_ratio(samples: np.ndarray) -> float:
        spec = np.fft.rfft(samples * np.hanning(samples.size).astype(np.float32))
        pow_spec = np.real(spec) ** 2 + np.imag(spec) ** 2
        freqs = np.fft.rfftfreq(samples.size, d=1.0 / 16000.0)
        total = float(pow_spec[(freqs >= 85.0) & (freqs <= 8000.0)].sum())
        if total <= 1e-10:
            return 0.0
        speech = float(pow_spec[(freqs >= 85.0) & (freqs <= 3600.0)].sum())
        return speech / total

    def __call__(self, wav_16k: torch.Tensor) -> bool:
        samples = wav_16k.detach().cpu().float().flatten().numpy()
        if samples.size < 512:
            samples = np.pad(samples, (0, 512 - samples.size))
        max_prob = 0.0
        max_consec = 0
        for start in range(0, samples.size - 511, 512):
            frame = samples[start : start + 512][None, :]
            inp = np.concatenate([self._context, frame], axis=1)
            out, state_n = self.session.run(
                None, {"input": inp, "state": self._state, "sr": self._sr}
            )
            self._state = state_n
            self._context = frame[:, -64:]
            prob = float(out[0][0])
            max_prob = max(max_prob, prob)
            if prob >= self.onset:
                self._consec_onset += 1
                max_consec = max(max_consec, self._consec_onset)
            else:
                self._consec_onset = 0

        if self._active:
            self._active = max_prob >= self.hold
        else:
            self._active = (
                max_consec >= self.min_onset_frames
                and self._speech_band_ratio(samples) >= self.min_speech_band_ratio
            )
        return self._active


class OnlineSpeakerTracker:
    """Maintains multi-prototype anchors + EMA centroids for up to 20 speakers."""

    def __init__(
        self,
        threshold: float = 0.46,
        new_speaker_margin: float = 0.04,
        ema_alpha: float = 0.88,
        stickiness_bonus: float = 0.04,
        max_speakers: int = 20,
        confirm_chunks: int = 1,
        new_speaker_confirm_chunks: int | None = None,
        enforce_confirm_on_turn_start: bool = False,
        max_prototypes: int = 5,
    ) -> None:
        self.threshold = threshold
        self.new_speaker_margin = new_speaker_margin
        self.ema_alpha = ema_alpha
        self.stickiness_bonus = stickiness_bonus
        self.max_speakers = max_speakers
        self.confirm_chunks = max(1, confirm_chunks)
        self.new_speaker_confirm_chunks = max(
            1, new_speaker_confirm_chunks if new_speaker_confirm_chunks is not None else self.confirm_chunks
        )
        self.enforce_confirm_on_turn_start = enforce_confirm_on_turn_start
        self.max_prototypes = max(1, max_prototypes)
        self._anchors: list[torch.Tensor] = []
        self._anchor_counts: list[int] = []
        self._prototypes: list[list[torch.Tensor]] = []
        self._centroids: list[torch.Tensor] = []
        self._active_idx: int | None = None
        self._cand_switch_idx: int | None = None
        self._cand_switch_count = 0
        self._cand_new: list[torch.Tensor] = []

    @property
    def num_speakers(self) -> int:
        return len(self._centroids)

    def reset(self) -> None:
        self._anchors.clear()
        self._anchor_counts.clear()
        self._prototypes.clear()
        self._centroids.clear()
        self._active_idx = None
        self._cand_switch_idx = None
        self._cand_switch_count = 0
        self._cand_new.clear()

    def _update_matched_voice(self, idx: int, emb: torch.Tensor, sim: float) -> None:
        if self._anchor_counts[idx] < 3:
            self._anchors[idx] = F.normalize(0.65 * self._anchors[idx] + 0.35 * emb, p=2, dim=0)
            self._anchor_counts[idx] += 1
        if sim >= self.threshold + 0.04:
            upd = self.ema_alpha * self._centroids[idx] + (1.0 - self.ema_alpha) * emb
            self._centroids[idx] = F.normalize(upd, p=2, dim=0)
            protos = self._prototypes[idx]
            if len(protos) < self.max_prototypes and max(float(torch.dot(emb, p)) for p in protos) < 0.92:
                protos.append(emb)

    def _hold_active(self, sim: float) -> SpeakerDecision:
        assert self._active_idx is not None
        return SpeakerDecision(
            speaker_id=f"Speaker {self._active_idx + 1}",
            is_same_speaker=True,
            is_new_speaker=False,
            similarity=round(sim, 4),
        )

    def update(self, embedding: torch.Tensor, *, is_turn_start: bool = False) -> SpeakerDecision:
        emb = F.normalize(embedding.detach().float().flatten(), p=2, dim=0)

        if not self._centroids:
            self._anchors.append(emb)
            self._anchor_counts.append(1)
            self._prototypes.append([emb])
            self._centroids.append(emb)
            self._active_idx = 0
            return SpeakerDecision("Speaker 1", is_same_speaker=True, is_new_speaker=True, similarity=1.0)

        raw_sims = [
            max(
                float(torch.dot(emb, c)),
                0.96 * float(torch.dot(emb, a)),
                0.97 * max(float(torch.dot(emb, p)) for p in protos),
            )
            for a, c, protos in zip(self._anchors, self._centroids, self._prototypes, strict=True)
        ]
        scored = [
            sim + (self.stickiness_bonus if idx == self._active_idx else 0.0)
            for idx, sim in enumerate(raw_sims)
        ]
        best_idx = max(range(len(scored)), key=lambda i: scored[i])
        best_sim = raw_sims[best_idx]

        # 1. Confident match to an existing speaker
        if best_sim >= self.threshold:
            self._cand_new.clear()
            if best_idx == self._active_idx:
                self._cand_switch_idx = None
                self._cand_switch_count = 0
                self._update_matched_voice(best_idx, emb, best_sim)
                return SpeakerDecision(f"Speaker {best_idx + 1}", True, False, round(best_sim, 4))

            bypass = (is_turn_start and not self.enforce_confirm_on_turn_start) or (
                best_sim >= self.threshold + 0.08
            )
            if self.confirm_chunks <= 1 or bypass:
                confirmed = True
            elif self._cand_switch_idx == best_idx:
                self._cand_switch_count += 1
                confirmed = self._cand_switch_count >= self.confirm_chunks
            else:
                self._cand_switch_idx = best_idx
                self._cand_switch_count = 1
                confirmed = False

            if not confirmed:
                active_sim = raw_sims[self._active_idx] if self._active_idx is not None else best_sim
                return self._hold_active(active_sim)

            self._cand_switch_idx = None
            self._cand_switch_count = 0
            self._active_idx = best_idx
            self._update_matched_voice(best_idx, emb, best_sim)
            return SpeakerDecision(f"Speaker {best_idx + 1}", False, False, round(best_sim, 4))

        # 2. Gray zone: keep best match without corrupting centroid or spawning duplicate speakers
        if best_sim >= self.threshold - self.new_speaker_margin:
            self._cand_new.clear()
            self._cand_switch_idx = None
            self._cand_switch_count = 0
            is_same = best_idx == self._active_idx
            self._active_idx = best_idx
            return SpeakerDecision(f"Speaker {best_idx + 1}", is_same, False, round(best_sim, 4))

        # 3. Potential new speaker (< threshold - margin)
        self._cand_switch_idx = None
        self._cand_switch_count = 0
        if len(self._centroids) >= self.max_speakers:
            return SpeakerDecision("Speaker unknown", False, False, round(best_sim, 4))

        need_new_confirm = self.new_speaker_confirm_chunks > 1 and (
            self.enforce_confirm_on_turn_start or not is_turn_start
        )
        if need_new_confirm:
            if self._cand_new and float(torch.dot(self._cand_new[-1], emb)) >= self.threshold:
                self._cand_new.append(emb)
            else:
                self._cand_new = [emb]
            if len(self._cand_new) < self.new_speaker_confirm_chunks:
                active_sim = raw_sims[self._active_idx] if self._active_idx is not None else best_sim
                return self._hold_active(active_sim)
            new_emb = F.normalize(torch.stack(self._cand_new).mean(dim=0), p=2, dim=0)
            self._cand_new.clear()
            # Re-check against existing speakers after averaging candidates to avoid duplicates
            merged_sims = [float(torch.dot(new_emb, c)) for c in self._centroids]
            top_old = max(range(len(merged_sims)), key=lambda i: merged_sims[i])
            if merged_sims[top_old] >= self.threshold - 0.02:
                is_same = top_old == self._active_idx
                self._active_idx = top_old
                self._update_matched_voice(top_old, new_emb, merged_sims[top_old])
                return SpeakerDecision(f"Speaker {top_old + 1}", is_same, False, round(merged_sims[top_old], 4))
        else:
            new_emb = emb

        self._anchors.append(new_emb)
        self._anchor_counts.append(1)
        self._prototypes.append([new_emb])
        self._centroids.append(new_emb)
        new_idx = len(self._centroids) - 1
        self._active_idx = new_idx
        return SpeakerDecision(f"Speaker {new_idx + 1}", False, True, round(best_sim, 4))


class StreamingSpeakerDiarizer:
    """Hop-throttled streaming diarizer managing voiced window, turn lifecycle, and tracker."""

    def __init__(
        self,
        embedder: SpeakerEmbedder,
        *,
        threshold: float = 0.44,
        new_speaker_margin: float = 0.08,
        ema_alpha: float = 0.88,
        stickiness_bonus: float = 0.04,
        max_speakers: int = 20,
        confirm_chunks: int = 2,
        new_speaker_confirm_chunks: int | None = None,
        enforce_confirm_on_turn_start: bool = False,
        min_speaker_sec: float = 1.60,
        speaker_window_sec: float = 2.88,
        silence_end_sec: float = 1.28,
        speaker_hop_sec: float = 0.32,
        speaker_reset_silence_sec: float = 0.48,
        sample_rate: int = 16000,
    ) -> None:
        self.embedder = embedder
        self.sample_rate = sample_rate
        self.min_samples = max(1, int(sample_rate * min_speaker_sec))
        self.win_samples = max(self.min_samples, int(sample_rate * speaker_window_sec))
        self.silence_end_samples = max(1, int(sample_rate * silence_end_sec))
        self.hop_samples = max(1, int(sample_rate * speaker_hop_sec))
        self.reset_silence_samples = max(1, int(sample_rate * speaker_reset_silence_sec))
        self.tracker = OnlineSpeakerTracker(
            threshold=threshold,
            new_speaker_margin=new_speaker_margin,
            ema_alpha=ema_alpha,
            stickiness_bonus=stickiness_bonus,
            max_speakers=max_speakers,
            confirm_chunks=confirm_chunks,
            new_speaker_confirm_chunks=new_speaker_confirm_chunks,
            enforce_confirm_on_turn_start=enforce_confirm_on_turn_start,
        )
        self.reset()

    @property
    def num_speakers(self) -> int:
        return self.tracker.num_speakers

    def reset(self) -> None:
        self.tracker.reset()
        self.voiced_chunks: list[torch.Tensor] = []
        self._window_samples = 0
        self.voiced_total = 0
        self.voiced_since_embed = 0
        self.silent_samples = 0
        self.turn_has_decision = False
        self._turn_emitted_speaker: str | None = None
        self.last_decision = SpeakerDecision("Speaker 1", True, True, 1.0)

    def _rolling_window(self) -> torch.Tensor:
        return torch.cat(self.voiced_chunks, dim=0)[-self.win_samples :]

    def active_label(self) -> str:
        if self.turn_has_decision or self.tracker.num_speakers > 0:
            return self.last_decision.speaker_id
        return "Speaker …"

    def flush_turn(self) -> SpeakerDecision:
        short_floor = 4000 if self.tracker.num_speakers == 0 else min(self.min_samples, int(self.sample_rate * 1.28))
        if not self.turn_has_decision and self.voiced_chunks and self._window_samples >= short_floor:
            emb = self.embedder(self._rolling_window())
            self.last_decision = self.tracker.update(emb, is_turn_start=True)
            self.turn_has_decision = True
        dec = (
            self.last_decision
            if (self.turn_has_decision or self._turn_emitted_speaker is not None or self.tracker.num_speakers > 0)
            else SpeakerDecision("Speaker …", True, False, 0.0)
        )
        self.voiced_chunks.clear()
        self._window_samples = 0
        self.voiced_total = 0
        self.voiced_since_embed = 0
        self.silent_samples = 0
        self.turn_has_decision = False
        self._turn_emitted_speaker = None
        return dec

    def process(self, clean_chunk: torch.Tensor, is_speech: bool) -> SpeakerStep:
        if is_speech:
            self.silent_samples = 0
            n = clean_chunk.numel()
            self.voiced_chunks.append(clean_chunk)
            self._window_samples += n
            while len(self.voiced_chunks) > 1 and self._window_samples - self.voiced_chunks[0].numel() >= self.win_samples:
                self._window_samples -= self.voiced_chunks.pop(0).numel()
            self.voiced_total += n
            self.voiced_since_embed += n

            embedded = False
            switched_from: str | None = None
            if self._window_samples >= self.min_samples and (
                not self.turn_has_decision or self.voiced_since_embed >= self.hop_samples
            ):
                emb = self.embedder(self._rolling_window())
                prev_emitted = self._turn_emitted_speaker
                was_decided = self.turn_has_decision
                self.last_decision = self.tracker.update(emb, is_turn_start=(not was_decided))
                self.turn_has_decision = True
                self.voiced_since_embed = 0
                embedded = True
                if prev_emitted is not None and self.last_decision.speaker_id != prev_emitted:
                    switched_from = prev_emitted
                    tail = self._rolling_window()[-min(self._window_samples, int(self.sample_rate * 0.96)) :]
                    self.voiced_chunks = [tail]
                    self._window_samples = tail.numel()
                    self.voiced_total = tail.numel()
                elif len(self.tracker._cand_new) == 1:
                    # Drop stale audio on first new-speaker hint so next hop embeds pure new voice
                    tail = self._rolling_window()[-min(self._window_samples, int(self.sample_rate * 0.96)) :]
                    self.voiced_chunks = [tail]
                    self._window_samples = tail.numel()
                self._turn_emitted_speaker = self.last_decision.speaker_id

            dec = (
                self.last_decision
                if (self.turn_has_decision or self._turn_emitted_speaker is not None or self.tracker.num_speakers > 0)
                else SpeakerDecision("Speaker …", True, False, 0.0)
            )
            return SpeakerStep(
                decision=dec,
                turn_ended=False,
                num_speakers=self.tracker.num_speakers,
                embedded_this_step=embedded,
                switched_from=switched_from,
            )

        if self.voiced_total > 0:
            self.silent_samples += clean_chunk.numel()
            if self.silent_samples >= self.silence_end_samples:
                dec = self.flush_turn()
                return SpeakerStep(decision=dec, turn_ended=True, num_speakers=self.tracker.num_speakers)
            if self.voiced_chunks and self.silent_samples >= self.reset_silence_samples:
                # Clear speaker rolling buffer across >=480 ms pauses so A+B never mix
                self.voiced_chunks.clear()
                self._window_samples = 0
                self.voiced_since_embed = 0
                self.turn_has_decision = False

        return SpeakerStep(decision=None, turn_ended=False, num_speakers=self.tracker.num_speakers)
