"""Online PyTorch speaker embedding and real-time same/different speaker tracker."""

from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as F
import torchaudio


@dataclass(frozen=True)
class SpeakerDecision:
    speaker_id: str
    is_same_speaker: bool
    is_new_speaker: bool
    similarity: float


class SpeakerEmbedder(Protocol):
    def __call__(self, wav_16k: torch.Tensor) -> torch.Tensor:
        """Extract a 1D L2-normalized speaker embedding from 16 kHz mono audio."""


class MelStatsEmbedder(torch.nn.Module):
    """Zero-download PyTorch voiceprint baseline (swap for CAM++/ECAPA ONNX in Phase 5)."""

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
        if log_mel.shape[-1] >= 2:
            delta_std = (log_mel[:, 1:] - log_mel[:, :-1]).std(dim=-1, unbiased=False)
        else:
            delta_std = torch.zeros_like(mean)
        emb = torch.cat([mean, std, delta_std], dim=0)
        return F.normalize(emb, p=2, dim=0)


class OnlineSpeakerTracker:
    """Maintains EMA voice centroids to detect same vs. switched speakers in real time."""

    def __init__(
        self,
        threshold: float = 0.72,
        ema_alpha: float = 0.85,
        stickiness_bonus: float = 0.03,
        max_speakers: int = 8,
    ) -> None:
        self.threshold = threshold
        self.ema_alpha = ema_alpha
        self.stickiness_bonus = stickiness_bonus
        self.max_speakers = max_speakers
        self._centroids: list[torch.Tensor] = []
        self._last_idx: int | None = None

    def reset(self) -> None:
        """Clear all tracked speaker centroids."""
        self._centroids.clear()
        self._last_idx = None

    def update(self, embedding: torch.Tensor) -> SpeakerDecision:
        """Assign embedding to an existing or new speaker and report speaker change."""
        emb = F.normalize(embedding.detach().float().flatten(), p=2, dim=0)

        if not self._centroids:
            self._centroids.append(emb)
            self._last_idx = 0
            return SpeakerDecision(
                speaker_id="Speaker 1",
                is_same_speaker=True,
                is_new_speaker=True,
                similarity=1.0,
            )

        raw_sims = [float(torch.dot(emb, c)) for c in self._centroids]
        scored_sims = [
            sim + (self.stickiness_bonus if idx == self._last_idx else 0.0)
            for idx, sim in enumerate(raw_sims)
        ]
        best_idx = max(range(len(scored_sims)), key=lambda i: scored_sims[i])
        best_raw_sim = raw_sims[best_idx]

        if best_raw_sim >= self.threshold or len(self._centroids) >= self.max_speakers:
            is_same = best_idx == self._last_idx
            updated = self.ema_alpha * self._centroids[best_idx] + (1.0 - self.ema_alpha) * emb
            self._centroids[best_idx] = F.normalize(updated, p=2, dim=0)
            self._last_idx = best_idx
            return SpeakerDecision(
                speaker_id=f"Speaker {best_idx + 1}",
                is_same_speaker=is_same,
                is_new_speaker=False,
                similarity=round(best_raw_sim, 4),
            )

        self._centroids.append(emb)
        new_idx = len(self._centroids) - 1
        self._last_idx = new_idx
        return SpeakerDecision(
            speaker_id=f"Speaker {new_idx + 1}",
            is_same_speaker=False,
            is_new_speaker=True,
            similarity=round(best_raw_sim, 4),
        )
