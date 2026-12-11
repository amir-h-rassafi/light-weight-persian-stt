"""ffmpeg-free 16 kHz audio decoding, quality filtering, code-switch splicing, and Log-Mel."""

import io
from pathlib import Path

import soundfile as sf
import torch
import torchaudio


def decode_audio_16k(source: bytes | str | Path, target_sr: int = 16000) -> torch.Tensor:
    """Decode WAV/FLAC/MP3/OGG bytes or file path into a 1D 16 kHz float32 tensor."""
    src = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source)
    data, sr = sf.read(src, dtype="float32", always_2d=True)
    wav = torch.from_numpy(data).mean(dim=1)  # mono mixdown
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=target_sr)
    return wav.contiguous()


def is_valid_utterance(
    wav_16k: torch.Tensor,
    norm_text: str,
    min_sec: float = 0.5,
    max_sec: float = 25.0,
    min_rms: float = 1e-4,
) -> bool:
    """Filter out silent, overly short/long, or poorly aligned transcripts."""
    if not norm_text:
        return False
    dur = wav_16k.numel() / 16000.0
    if dur < min_sec or dur > max_sec:
        return False
    rms = float(wav_16k.pow(2).mean().sqrt())
    if rms < min_rms:
        return False
    chars_per_sec = len(norm_text) / dur
    return 1.5 <= chars_per_sec <= 32.0


def splice_code_switch(
    fa_wav: torch.Tensor,
    fa_text: str,
    en_wav: torch.Tensor,
    en_text: str,
    pause_ms: int = 80,
    sr: int = 16000,
) -> tuple[torch.Tensor, str]:
    """Concatenate a Persian clip and English clip with RMS matching and smooth fades."""
    fa = fa_wav.detach().float().flatten()
    en = en_wav.detach().float().flatten()
    fa_rms = float(fa.pow(2).mean().sqrt()) + 1e-6
    en_rms = float(en.pow(2).mean().sqrt()) + 1e-6
    en = (en * (fa_rms / en_rms)).clamp(-1.0, 1.0)

    fade = min(int(0.01 * sr), fa.numel() // 4, en.numel() // 4)
    if fade > 0:
        ramp = torch.linspace(0.0, 1.0, fade, dtype=torch.float32)
        fa = fa.clone()
        en = en.clone()
        fa[-fade:] *= 1.0 - ramp
        en[:fade] *= ramp

    pause = torch.zeros(int(sr * pause_ms / 1000.0), dtype=torch.float32)
    return torch.cat([fa, pause, en], dim=0), f"{fa_text.strip()} {en_text.strip()}".strip()


class LogMelSpecAugment(torch.nn.Module):
    """80-bin log-mel (25 ms window, 10 ms hop) with per-clip normalization.

    SpecAugment runs only when augment=True: one frequency mask and one time mask.
    The FastConformer stack starts from this tensor.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 80,
        freq_mask_param: int = 27,
        time_mask_param: int = 40,
    ) -> None:
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=512,
            win_length=400,
            hop_length=160,
            n_mels=n_mels,
        )
        self.freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param)
        self.time_mask = torchaudio.transforms.TimeMasking(time_mask_param)

    def forward(self, wav_16k: torch.Tensor, *, augment: bool = False) -> torch.Tensor:
        if wav_16k.dim() == 1:
            wav_16k = wav_16k.unsqueeze(0)
        log_mel = torch.log(self.mel(wav_16k.float()) + 1e-6)
        mean = log_mel.mean(dim=-1, keepdim=True)
        std = log_mel.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-5)
        feats = (log_mel - mean) / std
        if augment:
            feats = self.freq_mask(feats)
            feats = self.time_mask(feats)
        return feats
