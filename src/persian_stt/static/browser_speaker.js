"use strict";

// Kaldi-compatible log filter banks, separate from the recognizer's mel frontend.
const povey = Float32Array.from({ length: 400 }, (_, i) =>
  (0.5 - 0.5 * Math.cos(2 * Math.PI * i / 399)) ** 0.85
);
const mel = hz => 1127 * Math.log1p(hz / 700);
const bandWidth = (mel(7600) - mel(20)) / 81;
const bands = Array.from({ length: 80 }, (_, i) => {
  const center = mel(20) + (i + 1) * bandWidth;
  const bins = [];
  for (let k = 0; k < 256; k++) {
    const weight = 1 - Math.abs(mel(k * 16000 / 512) - center) / bandWidth;
    if (weight > 0) bins.push([k, weight]);
  }
  return bins;
});

function voiceFeatures(wav, fft) {
  const frames = Math.floor((wav.length + 80) / 160);
  const features = new Float32Array(frames * 80);
  const sums = new Float64Array(80);
  const frame = new Float32Array(512);
  const power = new Float32Array(257);
  for (let t = 0; t < frames; t++) {
    let sum = 0;
    for (let i = 0; i < 400; i++) {
      let j = t * 160 - 120 + i;
      if (j < 0) j = -j - 1;
      if (j >= wav.length) j = 2 * wav.length - 1 - j;
      frame[i] = wav[j] * 32768;
      sum += frame[i];
    }
    const mean = sum / 400;
    for (let i = 399; i >= 0; i--) {
      const previous = frame[Math.max(0, i - 1)] - mean;
      frame[i] = (frame[i] - mean - 0.97 * previous) * povey[i];
    }
    fft(frame, power);
    for (let b = 0; b < 80; b++) {
      let energy = 0;
      for (const [k, weight] of bands[b]) energy += power[k] * weight;
      const value = Math.log(Math.max(energy, 2 ** -23));
      features[t * 80 + b] = value;
      sums[b] += value;
    }
  }
  for (let i = 0; i < features.length; i++) features[i] -= sums[i % 80] / frames;
  return features;
}

function dot(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

function normalize(vector) {
  const norm = Math.sqrt(dot(vector, vector));
  if (!Number.isFinite(norm) || !norm) throw new Error("Invalid speaker embedding");
  return vector.map(value => value / norm);
}

function blend(a, b, weight) {
  return normalize(a.map((value, i) => value * (1 - weight) + b[i] * weight));
}

// Require stronger evidence at turn boundaries. Within a turn, prefer continuity.
const TURN_MATCH = 0.38;
const CONTINUOUS_MATCH = 0.30;
class VoiceProfiles {
  voices = [];
  active = -1;
  candidate = null;

  pause() {
    this.candidate = null;
    this.active = -1;
  }

  match(embedding) {
    const starting = this.active < 0;
    let voice = normalize(embedding);
    let score = -Infinity;
    let best = -1;
    for (const [index, profile] of this.voices.entries()) {
      const similarity = starting ? dot(voice, profile.center) : Math.max(
        dot(voice, profile.center),
        0.96 * dot(voice, profile.anchor),
        ...profile.examples.map(example => 0.97 * dot(voice, example))
      );
      const bonus = index === this.active ? 0.04 : 0;
      if (similarity + bonus > score + (best === this.active ? 0.04 : 0)) {
        best = index;
        score = similarity;
      }
    }

    if (best >= 0 && score < (starting ? TURN_MATCH : CONTINUOUS_MATCH - 0.06)) {
      if (this.voices.length >= 20) return this.result(-1, score);
      if (!this.candidate || dot(this.candidate, voice) < 0.30) {
        this.candidate = voice;
        return null;
      }
      voice = blend(this.candidate, voice, 0.5);
      const similarities = this.voices.map(profile => dot(profile.center, voice));
      score = Math.max(...similarities);
      best = score >= (starting ? TURN_MATCH : CONTINUOUS_MATCH - 0.02) ? similarities.indexOf(score) : -1;
    }
    this.candidate = null;
    if (best < 0) {
      best = this.voices.length;
      this.voices.push({ center: voice, anchor: voice, count: 1, examples: [voice] });
      score = 1;
    } else if (score >= CONTINUOUS_MATCH) {
      const profile = this.voices[best];
      if (profile.count < 3) {
        profile.anchor = blend(profile.anchor, voice, 0.35);
        profile.count++;
      }
      if (score >= 0.34) {
        profile.center = blend(profile.center, voice, 0.12);
        if (profile.examples.length < 5 && profile.examples.every(v => dot(v, voice) < 0.92)) {
          profile.examples.push(voice);
        }
      }
    }
    this.active = best;
    return this.result(best, score);
  }

  result(index, similarity) {
    return {
      speaker_id: index < 0 ? "Speaker unknown" : "Speaker " + (index + 1),
      similarity, num_speakers: this.voices.length
    };
  }
}

async function loadVoiceModel() {
  ort.env.wasm.wasmPaths = new URL("./ort/", self.location.href).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const base = "./models/speaker";
  const response = await fetch(base + "/manifest.json", { cache: "no-cache" });
  if (!response.ok) throw new Error("Speaker model unavailable");
  const { files, version } = await response.json();
  const cache = typeof caches === "undefined" ? null : await caches.open("wespeaker-" + version);
  const bytes = new Uint8Array(Object.values(files).reduce((sum, size) => sum + size, 0));
  let offset = 0;
  for (const [file, size] of Object.entries(files)) {
    const shard = await fetchWithCacheAndProgress(base + "/" + version + "/" + file, cache, () => {});
    if (shard.length !== size) throw new Error("Incomplete speaker model");
    bytes.set(shard, offset);
    offset += size;
  }
  return ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { VoiceProfiles, voiceFeatures };
} else {
  let session;
  let profiles = new VoiceProfiles();
  self.onmessage = async ({ data }) => {
    try {
      if (data.action === "init") session = await loadVoiceModel();
      if (data.action === "reset") profiles = new VoiceProfiles();
      if (data.action === "pause") profiles.pause();
      if (data.action !== "match") {
        self.postMessage({});
        return;
      }
      const features = voiceFeatures(data.wav, fft512Power);
      const feats = new ort.Tensor("float32", features, [1, features.length / 80, 80]);
      try {
        const { embs } = await session.run({ feats });
        try {
          self.postMessage({ decision: profiles.match(embs.data) });
        } finally {
          embs.dispose();
        }
      } finally {
        feats.dispose();
      }
    } catch (error) {
      self.postMessage({ error: String(error.message || error) });
    }
  };
}
