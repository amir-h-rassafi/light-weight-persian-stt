"""Browser speaker features and session-local profile matching."""

import shutil
import subprocess

import numpy as np
import pytest
import torch
import torchaudio

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js required")


def test_browser_voice_features_match_wespeaker_frontend():
    wav = torch.randn(15360, generator=torch.Generator().manual_seed(42)) * 0.05
    expected = torchaudio.compliance.kaldi.fbank(
        wav.unsqueeze(0) * 32768, num_mel_bins=80, high_freq=-400, snip_edges=False
    )
    expected -= expected.mean(0)
    script = """
        const { voiceFeatures } = require("./docs/demo/browser_speaker.js");
        const { fft512Power } = require("./docs/demo/browser_stt_worker.js");
        const data = require("node:fs").readFileSync(0);
        const wav = new Float32Array(data.buffer, data.byteOffset, data.length / 4);
        process.stdout.write(Buffer.from(voiceFeatures(wav, fft512Power).buffer));
    """
    raw = subprocess.check_output(["node", "-e", script], input=wav.numpy().tobytes())
    actual = np.frombuffer(raw, dtype=np.float32).reshape(-1, 80)
    np.testing.assert_allclose(actual, expected.numpy(), atol=0.001)


def test_browser_confirms_new_voices_and_recognizes_returns():
    script = """
        const assert = require("node:assert/strict");
        const { VoiceProfiles } = require("./docs/demo/browser_speaker.js");
        const profiles = new VoiceProfiles();
        const a = Float32Array.of(1, 0);
        const b = Float32Array.of(0, 1);
        assert.equal(profiles.match(a).speaker_id, "Speaker 1");
        profiles.pause();
        assert.equal(profiles.match(b), null);
        assert.equal(profiles.match(b).speaker_id, "Speaker 2");
        profiles.pause();
        assert.equal(profiles.match(a).speaker_id, "Speaker 1");
        assert.equal(new VoiceProfiles().match(b).speaker_id, "Speaker 1");
    """
    subprocess.run(["node", "-e", script], check=True)
