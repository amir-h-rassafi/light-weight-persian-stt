"""Tests for stateful real-time DSP filtering and adaptive Wiener denoising."""

import time

import torch

from persian_stt.dsp import StreamingSpeechEnhancer


def test_enhancer_attenuates_dc_and_50hz_hum_while_preserving_speech_band() -> None:
    sr = 16000
    chunk_samples = 2560  # 160 ms
    t = torch.arange(sr * 2, dtype=torch.float32) / sr
    hum_and_dc = 0.25 + 0.30 * torch.sin(2.0 * torch.pi * 50.0 * t)
    speech_tone = torch.zeros_like(t)
    # Speech starts after 0.32s room-hum lead-in (realistic mic capture)
    speech_tone[5120:] = 0.08 * torch.sin(2.0 * torch.pi * 440.0 * t[5120:])
    raw = hum_and_dc + speech_tone

    enh = StreamingSpeechEnhancer(sample_rate=sr)
    outs = []
    t0 = time.perf_counter()
    for i in range(0, raw.numel(), chunk_samples):
        chunk = raw[i : i + chunk_samples]
        res = enh.process_chunk(chunk)
        assert torch.isfinite(res.clean_wav).all()
        assert res.clean_wav.numel() == chunk.numel()
        outs.append(res.clean_wav)
    ms_per_chunk = 1000.0 * (time.perf_counter() - t0) / len(outs)
    assert ms_per_chunk < 25.0

    # After 0.32s settling, DC offset and 50 Hz hum must be strongly attenuated vs 440 Hz tone
    steady = torch.cat(outs[2:])
    assert abs(float(steady.mean())) < 0.01
    freqs = torch.fft.rfftfreq(steady.numel(), d=1.0 / sr)
    mag = torch.fft.rfft(steady).abs()
    hum_bin = int((freqs - 50.0).abs().argmin())
    speech_bin = int((freqs - 440.0).abs().argmin())
    assert float(mag[speech_bin]) > 5.0 * float(mag[hum_bin])


def test_enhancer_suppresses_stationary_noise_between_speech() -> None:
    sr = 16000
    torch.manual_seed(0)
    noise = 0.04 * torch.randn(sr * 2)
    t = torch.arange(sr, dtype=torch.float32) / sr
    speech = 0.12 * torch.sin(2.0 * torch.pi * 300.0 * t)
    sig = noise.clone()
    sig[sr:] += speech

    enh = StreamingSpeechEnhancer(sample_rate=sr)
    quiet_rms, speech_rms = [], []
    for i in range(0, sig.numel(), 2560):
        res = enh.process_chunk(sig[i : i + 2560])
        if i < sr // 2:
            quiet_rms.append(res.clean_rms)
        elif i >= sr + 2560:
            speech_rms.append(res.clean_rms)

    assert sum(speech_rms) / len(speech_rms) > 4.0 * (sum(quiet_rms) / len(quiet_rms))


def test_enhancer_emits_64_band_2d_signal_and_filter_viz() -> None:
    sr = 16000
    t = torch.arange(5120, dtype=torch.float32) / sr
    # 50 Hz hum (in <125 Hz stopband) + 1.5 kHz tone (passband)
    chunk = 0.15 * torch.sin(2.0 * torch.pi * 50.0 * t) + 0.2 * torch.sin(2.0 * torch.pi * 1500.0 * t)
    enh = StreamingSpeechEnhancer(sample_rate=sr)
    res = enh.process_chunk(chunk, include_viz=True)
    assert res.viz is not None
    for key in ("raw_spec_db", "filter_gain_db", "biquad_db", "clean_spec_db", "noise_db", "raw_wave", "clean_wave"):
        assert len(res.viz[key]) == 64
    # Lowest frequency band (<125 Hz) is strongly attenuated relative to passband (1–3 kHz)
    passband_gain = max(res.viz["filter_gain_db"][8:24])
    assert res.viz["filter_gain_db"][0] < passband_gain - 10.0
    assert res.viz["biquad_db"][0] < -12.0


def test_enhancer_modes_hpf_raw_and_20ms_frames() -> None:
    sr = 16000
    chunk_samples = 2560  # 160 ms -> 8 frames @ 20 ms hop
    t = torch.arange(chunk_samples * 2, dtype=torch.float32) / sr
    sig = 0.20 + 0.25 * torch.sin(2.0 * torch.pi * 50.0 * t) + 0.15 * torch.sin(2.0 * torch.pi * 600.0 * t)

    raw_enh = StreamingSpeechEnhancer(sample_rate=sr, mode="raw")
    hpf_enh = StreamingSpeechEnhancer(sample_rate=sr, mode="hpf")
    full_enh = StreamingSpeechEnhancer(sample_rate=sr, mode="full")

    res_raw = raw_enh.process_chunk(sig[:chunk_samples], include_viz=True)
    torch.testing.assert_close(res_raw.clean_wav, sig[:chunk_samples])
    assert res_raw.viz is not None
    assert len(res_raw.viz["frames"]) == 8
    assert all(abs(v) < 1e-6 for v in res_raw.viz["filter_gain_db"])

    # Run 2nd chunk after 160 ms warm-up so 85 Hz HPF settles
    _ = hpf_enh.process_chunk(sig[:chunk_samples], include_viz=True)
    res_hpf = hpf_enh.process_chunk(sig[chunk_samples:], include_viz=True)
    assert res_hpf.viz is not None
    assert len(res_hpf.viz["frames"]) == 8
    assert abs(float(res_hpf.clean_wav.mean())) < 0.02

    _ = full_enh.process_chunk(sig[:chunk_samples], include_viz=True)
    res_full = full_enh.process_chunk(sig[chunk_samples:], include_viz=True)
    assert res_full.viz is not None
    assert len(res_full.viz["frames"]) == 8
    for frame in res_full.viz["frames"]:
        assert len(frame["clean_spec_db"]) == 64
        assert len(frame["filter_gain_db"]) == 64


def test_enhancer_attenuates_high_freq_above_6400hz_vs_speech() -> None:
    sr = 16000
    chunk_samples = 2560
    t = torch.arange(chunk_samples * 3, dtype=torch.float32) / sr
    sig = 0.2 * torch.sin(2.0 * torch.pi * 1000.0 * t) + 0.2 * torch.sin(2.0 * torch.pi * 7200.0 * t)
    enh = StreamingSpeechEnhancer(sample_rate=sr, mode="hpf")
    outs = [enh.process_chunk(sig[i : i + chunk_samples]).clean_wav for i in range(0, sig.numel(), chunk_samples)]
    steady = torch.cat(outs[1:])
    freqs = torch.fft.rfftfreq(steady.numel(), d=1.0 / sr)
    mag = torch.fft.rfft(steady).abs()
    sp_bin = int((freqs - 1000.0).abs().argmin())
    hf_bin = int((freqs - 7200.0).abs().argmin())
    assert float(mag[sp_bin]) > 3.5 * float(mag[hf_bin])
