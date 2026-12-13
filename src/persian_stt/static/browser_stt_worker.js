/**
 * Browser Web Worker + testable Node module for 100% client-side Persian STT:
 *   - Decoupled DSP (85 Hz 4th-order HPF + 6.4 kHz 2nd-order LPF + light Wiener)
 *   - 50 fps pre-AGC waterfall viz frames (matching web_app.py schema)
 *   - Silero VAD anti-click speech gate (silero_vad.onnx)
 *   - AmirHybrid stateful INT8 RNN-T streaming (pre_encode + sharded encoder_step + decoder_step + joint_step)
 */

"use strict";

const SAMPLE_RATE = 16000;
const STFT_LEN = 512;
const HOP_LEN = 160;
const WIN_LEN = 400;
const PREROLL_CHUNKS = 2; // 320 ms

const PACE_MAP = {
  fast_160ms: { chunkFrames: 2, windowSamples: 30720, silenceEndSamples: 1280 * 16 },     // 1.28 s
  slow_240ms: { chunkFrames: 3, windowSamples: 56320, silenceEndSamples: 1280 * 24 },     // 1.92 s
  accurate_560ms: { chunkFrames: 7, windowSamples: 64000, silenceEndSamples: 1280 * 30 }, // 2.40 s
};

// Precompute bit-reversal & twiddle tables for 512-point radix-2 FFT
const FFT_N = 512;
const BIT_REV = new Uint16Array(FFT_N);
for (let i = 0; i < FFT_N; i++) {
  let x = i;
  let r = 0;
  for (let b = 0; b < 9; b++) {
    r = (r << 1) | (x & 1);
    x >>= 1;
  }
  BIT_REV[i] = r;
}
const COS_TAB = new Float64Array(FFT_N >> 1);
const SIN_TAB = new Float64Array(FFT_N >> 1);
for (let k = 0; k < (FFT_N >> 1); k++) {
  const ang = (-2.0 * Math.PI * k) / FFT_N;
  COS_TAB[k] = Math.cos(ang);
  SIN_TAB[k] = Math.sin(ang);
}

const HANN_512 = new Float32Array(FFT_N);
for (let i = 0; i < FFT_N; i++) {
  HANN_512[i] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / FFT_N));
}

function fft512Power(frame512, outPow257) {
  const re = new Float64Array(FFT_N);
  const im = new Float64Array(FFT_N);
  for (let i = 0; i < FFT_N; i++) {
    re[BIT_REV[i]] = frame512[i];
  }
  for (let size = 2; size <= FFT_N; size <<= 1) {
    const half = size >> 1;
    const step = FFT_N / size;
    for (let i = 0; i < FFT_N; i += size) {
      for (let j = 0; j < half; j++) {
        const k = j * step;
        const c = COS_TAB[k];
        const s = SIN_TAB[k];
        const idx1 = i + j;
        const idx2 = idx1 + half;
        const tRe = re[idx2] * c - im[idx2] * s;
        const tIm = re[idx2] * s + im[idx2] * c;
        re[idx2] = re[idx1] - tRe;
        im[idx2] = im[idx1] - tIm;
        re[idx1] += tRe;
        im[idx1] += tIm;
      }
    }
  }
  for (let k = 0; k <= 256; k++) {
    outPow257[k] = re[k] * re[k] + im[k] * im[k];
  }
}

function computeLogMelJs(wav16k, melFbFlat, melWindow400, preemph = 0.97) {
  const n = wav16k.length;
  if (n === 0) {
    return { mel: new Float32Array(0), nFrames: 0, seqLen: 0 };
  }
  const xp = new Float32Array(n);
  if (preemph > 0) {
    xp[0] = wav16k[0];
    for (let i = 1; i < n; i++) xp[i] = wav16k[i] - preemph * wav16k[i - 1];
  } else {
    xp.set(wav16k);
  }

  const win512 = new Float32Array(STFT_LEN);
  const leftPad = (STFT_LEN - WIN_LEN) >> 1; // 56
  win512.set(melWindow400, leftPad);

  const nFrames = 1 + Math.floor(n / HOP_LEN);
  const seqLen = Math.floor(n / HOP_LEN);
  const mel = new Float32Array(80 * nFrames); // (80, nFrames) row-major
  const frame = new Float32Array(STFT_LEN);
  const pow = new Float32Array(257);
  const logFloor = Math.pow(2.0, -24);

  for (let t = 0; t < nFrames; t++) {
    if (t >= seqLen) continue; // masked out as 0.0
    const centerStart = t * HOP_LEN - 256;
    for (let j = 0; j < STFT_LEN; j++) {
      const si = centerStart + j;
      frame[j] = (si >= 0 && si < n ? xp[si] : 0.0) * win512[j];
    }
    fft512Power(frame, pow);
    for (let m = 0; m < 80; m++) {
      const rowOff = m * 257;
      let acc = 0.0;
      for (let k = 0; k < 257; k++) acc += melFbFlat[rowOff + k] * pow[k];
      mel[m * nFrames + t] = Math.log(acc + logFloor);
    }
  }
  return { mel, nFrames, seqLen };
}

function calcSubsamplingLength(melSeqLen) {
  let length = melSeqLen;
  for (let i = 0; i < 3; i++) length = Math.floor(length / 2) + 1;
  return Math.max(0, length);
}

function decodePieces(tokens, pieces) {
  if (!tokens || tokens.length === 0) return "";
  let raw = "";
  for (const t of tokens) {
    if (t >= 0 && t < pieces.length) raw += pieces[t];
  }
  return raw.replace(/\u2581/g, " ").trim();
}

class StatefulBiquad {
  constructor(b0, b1, b2, a1, a2) {
    this.b0 = b0;
    this.b1 = b1;
    this.b2 = b2;
    this.a1 = a1;
    this.a2 = a2;
    this.z1 = 0.0;
    this.z2 = 0.0;
  }
  static highpass(cutoffHz, sr = SAMPLE_RATE) {
    const w0 = (2.0 * Math.PI * cutoffHz) / sr;
    const cosW = Math.cos(w0);
    const alpha = Math.sin(w0) / Math.SQRT2;
    const a0 = 1.0 + alpha;
    return new StatefulBiquad(
      (1.0 + cosW) / (2.0 * a0),
      -(1.0 + cosW) / a0,
      (1.0 + cosW) / (2.0 * a0),
      (-2.0 * cosW) / a0,
      (1.0 - alpha) / a0
    );
  }
  static lowpass(cutoffHz, sr = SAMPLE_RATE) {
    const w0 = (2.0 * Math.PI * cutoffHz) / sr;
    const cosW = Math.cos(w0);
    const alpha = Math.sin(w0) / Math.SQRT2;
    const a0 = 1.0 + alpha;
    return new StatefulBiquad(
      (1.0 - cosW) / (2.0 * a0),
      (1.0 - cosW) / a0,
      (1.0 - cosW) / (2.0 * a0),
      (-2.0 * cosW) / a0,
      (1.0 - alpha) / a0
    );
  }
  reset() {
    this.z1 = 0.0;
    this.z2 = 0.0;
  }
  process(inp, out) {
    const { b0, b1, b2, a1, a2 } = this;
    let { z1, z2 } = this;
    for (let i = 0; i < inp.length; i++) {
      const xi = inp[i];
      const yi = b0 * xi + z1;
      z1 = b1 * xi - a1 * yi + z2;
      z2 = b2 * xi - a2 * yi;
      out[i] = yi;
    }
    this.z1 = z1;
    this.z2 = z2;
  }
  freqResponse257() {
    const mag = new Float32Array(257);
    for (let k = 0; k < 257; k++) {
      const w = (2.0 * Math.PI * k) / FFT_N;
      const c1 = Math.cos(-w), s1 = Math.sin(-w);
      const c2 = Math.cos(-2 * w), s2 = Math.sin(-2 * w);
      const nRe = this.b0 + this.b1 * c1 + this.b2 * c2;
      const nIm = this.b1 * s1 + this.b2 * s2;
      const dRe = 1.0 + this.a1 * c1 + this.a2 * c2;
      const dIm = this.a1 * s1 + this.a2 * s2;
      const dMag = Math.max(1e-12, Math.hypot(dRe, dIm));
      mag[k] = Math.hypot(nRe, nIm) / dMag;
    }
    return mag;
  }
}

function pool64(vec257) {
  const out = new Array(64);
  const n = vec257.length;
  for (let i = 0; i < 64; i++) {
    const s = Math.floor((i * n) / 64);
    const e = Math.max(s + 1, Math.floor(((i + 1) * n) / 64));
    let sum = 0.0;
    for (let k = s; k < e; k++) sum += vec257[k];
    out[i] = Math.round((sum / (e - s)) * 10) / 10;
  }
  return out;
}

class BrowserDspFrontend {
  constructor() {
    this.hp1 = StatefulBiquad.highpass(85.0, SAMPLE_RATE);
    this.hp2 = StatefulBiquad.highpass(85.0, SAMPLE_RATE);
    this.lp = StatefulBiquad.lowpass(6400.0, SAMPLE_RATE);
    this.biquadMag = new Float32Array(257);
    const m1 = this.hp1.freqResponse257();
    const m2 = this.hp2.freqResponse257();
    const m3 = this.lp.freqResponse257();
    for (let k = 0; k < 257; k++) this.biquadMag[k] = Math.max(1e-3, m1[k] * m2[k] * m3[k]);

    let winSum = 0;
    for (let i = 0; i < FFT_N; i++) winSum += HANN_512[i];
    this.specPowerNorm = winSum * winSum * 0.25;
    this.noisePsd = new Float32Array(257).fill(1e-6);
    this.rawTail = new Float32Array(192);
    this.cleanTail = new Float32Array(192);
    this.rawEma = null;
    this.cleanEma = null;
    this.mode = "hpf";
  }

  reset() {
    this.hp1.reset();
    this.hp2.reset();
    this.lp.reset();
    this.noisePsd.fill(1e-6);
    this.rawTail.fill(0);
    this.cleanTail.fill(0);
    this.rawEma = null;
    this.cleanEma = null;
  }

  _hopFramesDb(wav, tail, prevEma) {
    const padded = new Float32Array(tail.length + wav.length);
    padded.set(tail, 0);
    padded.set(wav, tail.length);
    tail.set(padded.subarray(padded.length - 192));

    const frames = [];
    const buf = new Float32Array(FFT_N);
    const pow = new Float32Array(257);
    const db = new Float32Array(257);
    let ema = prevEma;
    for (let start = 0; start + FFT_N <= padded.length; start += 320) {
      for (let i = 0; i < FFT_N; i++) buf[i] = padded[start + i] * HANN_512[i];
      fft512Power(buf, pow);
      for (let k = 0; k < 257; k++) {
        const valDb = Math.max(-85, Math.min(0, 10.0 * Math.log10(Math.max(1e-9, pow[k] / this.specPowerNorm))));
        db[k] = valDb;
      }
      if (!ema) ema = new Float32Array(db);
      else for (let k = 0; k < 257; k++) ema[k] = 0.35 * ema[k] + 0.65 * db[k];
      frames.push(pool64(ema));
    }
    return { frames, nextEma: ema };
  }

  processChunk(raw) {
    const n = raw.length;
    const hpfOut = new Float32Array(n);
    const tmp = new Float32Array(n);
    this.hp1.process(raw, tmp);
    this.hp2.process(tmp, hpfOut);
    this.lp.process(hpfOut, hpfOut);

    // Estimate noise floor + spectral SNR for telemetry + filter mask
    const frameBuf = new Float32Array(FFT_N);
    const pow = new Float32Array(257);
    const gainSum = new Float32Array(257);
    let nSpec = 0;
    let snrAcc = 0;
    for (let s = 0; s + FFT_N <= n; s += 160) {
      for (let i = 0; i < FFT_N; i++) frameBuf[i] = hpfOut[s + i] * HANN_512[i];
      fft512Power(frameBuf, pow);
      let maxPost = 0;
      for (let k = 0; k < 257; k++) maxPost = Math.max(maxPost, pow[k] / this.noisePsd[k]);
      const speechPresent = maxPost >= 4.5;
      let sigP = 0, noiseP = 1e-10;
      for (let k = 0; k < 257; k++) {
        if (!speechPresent) {
          this.noisePsd[k] = 0.85 * this.noisePsd[k] + 0.15 * pow[k];
        } else if (pow[k] / this.noisePsd[k] < 2.0) {
          this.noisePsd[k] = Math.min(this.noisePsd[k] * 1.002, 0.98 * this.noisePsd[k] + 0.02 * pow[k]);
        }
        const post = Math.max(0, pow[k] / this.noisePsd[k] - 1.25);
        const g = Math.max(0.14, Math.min(1.0, post / (1.0 + post)));
        gainSum[k] += g;
        sigP += pow[k] * g * g;
        noiseP += this.noisePsd[k];
      }
      snrAcc += 10.0 * Math.log10(Math.max(1e-2, sigP / noiseP));
      nSpec++;
    }

    const totalGainDb = new Float32Array(257);
    const noiseDb = new Float32Array(257);
    const flatZero = new Array(64).fill(0.0);
    for (let k = 0; k < 257; k++) {
      const avgG = nSpec > 0 ? gainSum[k] / nSpec : 1.0;
      const gTot = Math.max(1e-3, this.biquadMag[k] * (this.mode === "full" ? avgG : 1.0));
      totalGainDb[k] = Math.max(-36, Math.min(0, 20.0 * Math.log10(gTot)));
      noiseDb[k] = Math.max(-85, Math.min(0, 10.0 * Math.log10(Math.max(1e-9, this.noisePsd[k] / this.specPowerNorm))));
    }

    const filterGain64 = this.mode === "raw" ? flatZero : pool64(totalGainDb);
    const removed64 = filterGain64.map((v) => Math.round(Math.max(0, -v) * 10) / 10);
    const cleanWav = this.mode === "raw" ? raw : hpfOut;

    const rRes = this._hopFramesDb(raw, this.rawTail, this.rawEma);
    this.rawEma = rRes.nextEma;
    const cRes = this._hopFramesDb(cleanWav, this.cleanTail, this.cleanEma);
    this.cleanEma = cRes.nextEma;
    const nFrames = Math.min(rRes.frames.length, cRes.frames.length);
    const frames = new Array(nFrames);
    for (let i = 0; i < nFrames; i++) {
      frames[i] = {
        raw_spec_db: rRes.frames[i],
        clean_spec_db: cRes.frames[i],
        filter_gain_db: filterGain64,
        removed_db: removed64,
      };
    }

    let rmsAcc = 0;
    for (let i = 0; i < cleanWav.length; i++) rmsAcc += cleanWav[i] * cleanWav[i];
    const cleanRms = Math.sqrt(rmsAcc / Math.max(1, cleanWav.length));
    const snrDb = nSpec > 0 ? Math.max(-10, Math.min(45, snrAcc / nSpec)) : 20.0;

    return {
      sttWav: cleanWav,
      vadWav: hpfOut,
      cleanRms,
      snrDb,
      viz: {
        raw_spec_db: nFrames > 0 ? rRes.frames[nFrames - 1] : new Array(64).fill(-85),
        clean_spec_db: nFrames > 0 ? cRes.frames[nFrames - 1] : new Array(64).fill(-85),
        filter_gain_db: filterGain64,
        noise_db: pool64(noiseDb),
        frames,
      },
    };
  }
}

class SileroVadSession {
  constructor(ort, session) {
    this.ort = ort;
    this.session = session;
    this.stateData = new Float32Array(2 * 1 * 128);
    this.context = new Float32Array(64);
    this.active = false;
    this.consecOnset = 0;
    this.srArr = BigInt64Array.from([BigInt(SAMPLE_RATE)]);
    this.pow = new Float32Array(257);
    this.frameBuf = new Float32Array(FFT_N);
  }

  reset() {
    this.stateData.fill(0);
    this.context.fill(0);
    this.active = false;
    this.consecOnset = 0;
  }

  _speechBandRatio(samples) {
    const n = Math.min(FFT_N, samples.length);
    this.frameBuf.fill(0);
    for (let i = 0; i < n; i++) this.frameBuf[i] = samples[i] * HANN_512[i];
    fft512Power(this.frameBuf, this.pow);
    let total = 0, speech = 0;
    for (let k = 0; k < 257; k++) {
      const hz = (k * SAMPLE_RATE) / FFT_N;
      if (hz >= 85 && hz <= 8000) total += this.pow[k];
      if (hz >= 85 && hz <= 3600) speech += this.pow[k];
    }
    return total > 1e-10 ? speech / total : 0.0;
  }

  async isSpeech(wav) {
    let maxProb = 0;
    let maxConsec = 0;
    const inpBuf = new Float32Array(576);
    for (let s = 0; s + 512 <= wav.length; s += 512) {
      inpBuf.set(this.context, 0);
      inpBuf.set(wav.subarray(s, s + 512), 64);
      const tInp = new this.ort.Tensor("float32", inpBuf, [1, 576]);
      const tState = new this.ort.Tensor("float32", this.stateData, [2, 1, 128]);
      const tSr = new this.ort.Tensor("int64", this.srArr, []);
      const res = await this.session.run({ input: tInp, state: tState, sr: tSr });
      maxProb = Math.max(maxProb, res.output.data[0]);
      this.stateData.set(res.stateN.data);
      this.context.set(wav.subarray(s + 448, s + 512));
      tInp.dispose();
      tState.dispose();
      tSr.dispose();
      res.output.dispose();
      res.stateN.dispose();

      if (maxProb >= 0.52) {
        this.consecOnset++;
        maxConsec = Math.max(maxConsec, this.consecOnset);
      } else {
        this.consecOnset = 0;
      }
    }
    if (this.active) {
      this.active = maxProb >= 0.35;
    } else {
      this.active = maxConsec >= 2 && this._speechBandRatio(wav) >= 0.35;
    }
    return this.active;
  }
}

class BrowserAmirHybrid {
  constructor(ort, sessions, cfg, pieces, melFbFlat, melWin400) {
    this.ort = ort;
    this.preSess = sessions.preSess;
    this.encSess = sessions.encSess;
    this.decSess = sessions.decSess;
    this.jointSess = sessions.jointSess;
    this.cfg = cfg;
    this.pieces = pieces;
    this.melFbFlat = melFbFlat;
    this.melWin400 = melWin400;
  }

  async createState() {
    const c = this.cfg;
    const tok = new this.ort.Tensor("int64", BigInt64Array.from([BigInt(c.blank_idx)]), [1, 1]);
    const h0 = new this.ort.Tensor("float32", new Float32Array(c.pred_hidden), [1, 1, c.pred_hidden]);
    const c0 = new this.ort.Tensor("float32", new Float32Array(c.pred_hidden), [1, 1, c.pred_hidden]);
    const res = await this.decSess.run({ token: tok, h_in: h0, c_in: c0 });
    const predProj = Float32Array.from(res.pred_proj.data);
    const predH = Float32Array.from(res.h_out.data);
    const predC = Float32Array.from(res.c_out.data);
    tok.dispose();
    h0.dispose();
    c0.dispose();
    res.pred_proj.dispose();
    res.h_out.dispose();
    res.c_out.dispose();
    return {
      wavBuf: new Float32Array(0),
      bufStart: 0,
      received: 0,
      nextFrame: 0,
      tokens: [],
      predProj,
      predH,
      predC,
      kCache: new Float32Array(c.n_layers * c.n_heads * c.left_ctx * c.d_k),
      vCache: new Float32Array(c.n_layers * c.n_heads * c.left_ctx * c.d_k),
      convCache: new Float32Array(c.n_layers * c.d_model * c.conv_cache_len),
      cacheLen: 0,
    };
  }

  async streamStep(chunk16k, state, { final = false, chunkFrames = 2 } = {}) {
    const c = this.cfg;
    const stepFrames = Math.max(1, Math.min(c.max_chunk, chunkFrames));
    if (!state) state = await this.createState();

    if (chunk16k && chunk16k.length > 0) {
      const next = new Float32Array(state.wavBuf.length + chunk16k.length);
      next.set(state.wavBuf, 0);
      next.set(chunk16k, state.wavBuf.length);
      state.wavBuf = next;
      state.received += chunk16k.length;
    }

    const totalFrames = Math.floor(state.received / 1280);
    let emitUntil = final ? totalFrames : Math.max(0, totalFrames - 1);
    if (!final) {
      emitUntil = state.nextFrame + Math.floor((emitUntil - state.nextFrame) / stepFrames) * stepFrames;
    }

    if (emitUntil > state.nextFrame || (final && state.wavBuf.length > 0)) {
      const { mel, nFrames, seqLen } = computeLogMelJs(
        state.wavBuf, this.melFbFlat, this.melWin400, c.preemph
      );
      const tMel = new this.ort.Tensor("float32", mel, [1, c.n_mels, nFrames]);
      const preRes = await this.preSess.run({ mel: tMel });
      tMel.dispose();

      const tSub = preRes.x_pre.dims[1];
      const encLen = Math.min(tSub, calcSubsamplingLength(seqLen));
      const xPreData = Float32Array.from(preRes.x_pre.data);
      preRes.x_pre.dispose();

      const bufStartFrame = Math.floor(state.bufStart / 1280);
      const localStart = Math.max(0, state.nextFrame - bufStartFrame);
      const localEnd = final ? encLen : Math.min(encLen, emitUntil - bufStartFrame);

      if (localEnd > localStart) {
        const encChunks = [];
        for (let s = localStart; s < localEnd; s += stepFrames) {
          const e = Math.min(s + stepFrames, localEnd);
          const m = e - s;
          const xSlice = xPreData.subarray(s * c.d_model, e * c.d_model);
          const tX = new this.ort.Tensor("float32", Float32Array.from(xSlice), [1, m, c.d_model]);
          const tK = new this.ort.Tensor("float32", state.kCache, [c.n_layers, c.n_heads, c.left_ctx, c.d_k]);
          const tV = new this.ort.Tensor("float32", state.vCache, [c.n_layers, c.n_heads, c.left_ctx, c.d_k]);
          const tConv = new this.ort.Tensor("float32", state.convCache, [c.n_layers, c.d_model, c.conv_cache_len]);
          const tLen = new this.ort.Tensor("int64", BigInt64Array.from([BigInt(state.cacheLen)]), [1]);

          const er = await this.encSess.run({
            x_pre: tX,
            k_cache: tK,
            v_cache: tV,
            conv_cache: tConv,
            cache_len: tLen,
          });
          encChunks.push(Float32Array.from(er.enc_proj.data));
          state.kCache.set(er.new_k_cache.data);
          state.vCache.set(er.new_v_cache.data);
          state.convCache.set(er.new_conv_cache.data);
          state.cacheLen = Number(er.new_cache_len.data[0]);

          tX.dispose();
          tK.dispose();
          tV.dispose();
          tConv.dispose();
          tLen.dispose();
          er.enc_proj.dispose();
          er.new_k_cache.dispose();
          er.new_v_cache.dispose();
          er.new_conv_cache.dispose();
          er.new_cache_len.dispose();
        }

        for (const chunkProj of encChunks) {
          const nOut = Math.floor(chunkProj.length / c.joint_hidden);
          for (let t = 0; t < nOut; t++) {
            const ef = Float32Array.from(
              chunkProj.subarray(t * c.joint_hidden, (t + 1) * c.joint_hidden)
            );
            for (let sym = 0; sym < 8; sym++) {
              const tEnc = new this.ort.Tensor("float32", ef, [1, c.joint_hidden]);
              const tPred = new this.ort.Tensor("float32", state.predProj, [1, c.joint_hidden]);
              const jr = await this.jointSess.run({ enc_frame: tEnc, pred_proj: tPred });
              const logits = jr.logits.data;
              let bestTok = 0;
              let bestVal = logits[0];
              for (let v = 1; v < logits.length; v++) {
                if (logits[v] > bestVal) {
                  bestVal = logits[v];
                  bestTok = v;
                }
              }
              tEnc.dispose();
              tPred.dispose();
              jr.logits.dispose();
              if (bestTok === c.blank_idx) break;

              state.tokens.push(bestTok);
              const tTok = new this.ort.Tensor("int64", BigInt64Array.from([BigInt(bestTok)]), [1, 1]);
              const tH = new this.ort.Tensor("float32", state.predH, [1, 1, c.pred_hidden]);
              const tC = new this.ort.Tensor("float32", state.predC, [1, 1, c.pred_hidden]);
              const dr = await this.decSess.run({ token: tTok, h_in: tH, c_in: tC });
              state.predProj.set(dr.pred_proj.data);
              state.predH.set(dr.h_out.data);
              state.predC.set(dr.c_out.data);
              tTok.dispose();
              tH.dispose();
              tC.dispose();
              dr.pred_proj.dispose();
              dr.h_out.dispose();
              dr.c_out.dispose();
            }
          }
        }
        state.nextFrame = bufStartFrame + localEnd;
      }

      const keepFrame = Math.max(0, state.nextFrame - 4);
      const keepSample = keepFrame * 1280;
      if (keepSample > state.bufStart) {
        const drop = keepSample - state.bufStart;
        state.wavBuf = state.wavBuf.slice(drop);
        state.bufStart = keepSample;
      }
    }

    return { text: decodePieces(state.tokens, this.pieces), state };
  }

  async finishStream(state, { chunkFrames = 2 } = {}) {
    if (!state) return { text: "", state: null };
    return this.streamStep(new Float32Array(0), state, { final: true, chunkFrames });
  }
}

async function fetchWithCacheAndProgress(url, cache, onBytes) {
  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      const buf = new Uint8Array(await hit.arrayBuffer());
      onBytes(buf.byteLength);
      return buf;
    }
  }
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);
  const cloned = resp.clone();
  let buf;
  if (resp.body && typeof resp.body.getReader === "function") {
    const reader = resp.body.getReader();
    const parts = [];
    let total = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      total += value.byteLength;
      onBytes(value.byteLength);
    }
    buf = new Uint8Array(total);
    let off = 0;
    for (const p of parts) {
      buf.set(p, off);
      off += p.byteLength;
    }
  } else {
    buf = new Uint8Array(await resp.arrayBuffer());
    onBytes(buf.byteLength);
  }
  if (cache) await cache.put(url, cloned);
  return buf;
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    BrowserAmirHybrid,
    BrowserDspFrontend,
    SileroVadSession,
    calcSubsamplingLength,
    computeLogMelJs,
    decodePieces,
    fft512Power,
  };
} else if (typeof self !== "undefined" && self.name === "wespeaker") {
  importScripts("./ort/ort.wasm.min.js", "./browser_speaker.js");
} else if (typeof self !== "undefined" && typeof importScripts === "function") {
  importScripts("./ort/ort.wasm.min.js");

  let ort = self.ort;
  let engine = null;
  let vad = null;
  let dsp = new BrowserDspFrontend();
  let pacePreset = "fast_160ms";
  let sttState = null;
  let preroll = [];
  let inSpeech = false;
  let silenceSamples = 0;
  let msgQueue = Promise.resolve();

  // PCM and controls share msgQueue, so the speaker worker has one request in flight.
  let speakerWorker = null;
  let voiceWindow = new Float32Array(0);
  let sinceMatch = 0;
  let speakerCount = 0;
  let speaker = null;

  function clearWindow() {
    voiceWindow = new Float32Array(0);
    sinceMatch = 0;
  }

  function speakerFields(final = false) {
    if (!speakerWorker) return { speaker_id: "Speaker 1", similarity: 1, num_speakers: 1, max_speakers: 1 };
    return {
      speaker_id: speaker?.speaker_id || (final ? "Speaker unknown" : "Speaker …"),
      similarity: speaker?.similarity ?? 0,
      num_speakers: speakerCount, max_speakers: 20,
    };
  }

  function disableSpeaker(error) {
    speakerWorker?.terminate();
    speakerWorker = null;
    clearWindow();
    speaker = null;
    speakerCount = 0;
    if (error) self.postMessage({ type: "speaker_error", error: String(error.message || error) });
  }

  async function speakerRequest(action, wav) {
    if (!speakerWorker) return;
    try {
      const result = await new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error("Speaker worker timeout")), action === "init" ? 60000 : 5000);
        speakerWorker.onmessage = ({ data }) => {
          clearTimeout(timer);
          if (data.error) reject(new Error(data.error));
          else resolve(data);
        };
        speakerWorker.onerror = event => {
          clearTimeout(timer);
          reject(new Error(event.message || "Speaker worker failed"));
        };
        speakerWorker.postMessage({ action, wav });
      });
      return result.decision;
    } catch (error) {
      disableSpeaker(error);
    }
  }

  async function configureSpeaker(model) {
    if (model !== "wespeaker") {
      disableSpeaker();
    } else if (!speakerWorker) {
      try {
        speakerWorker = new Worker("./browser_stt_worker.js", { name: "wespeaker" });
        await speakerRequest("init");
      } catch (error) {
        disableSpeaker(error);
      }
    }
  }

  async function matchSpeaker(wav) {
    if (!speakerWorker) return;
    const maxSamples = PACE_MAP[pacePreset].windowSamples;
    const combined = new Float32Array(voiceWindow.length + wav.length);
    combined.set(voiceWindow);
    combined.set(wav, voiceWindow.length);
    voiceWindow = combined.subarray(Math.max(0, combined.length - maxSamples));
    sinceMatch += wav.length;
    if (voiceWindow.length < 15360 || sinceMatch < 5120) return;
    sinceMatch = 0;
    return speakerRequest("match", voiceWindow);
  }

  async function initEngine({ baseUrl, pace_preset, stt_frontend, speaker_model }) {
    if (pace_preset && PACE_MAP[pace_preset]) pacePreset = pace_preset;
    if (stt_frontend) dsp.mode = stt_frontend;

    ort.env.wasm.wasmPaths = new URL("./ort/", self.location.href).href;
    const threads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 4) : 1;
    ort.env.wasm.numThreads = threads;
    ort.env.wasm.simd = true;

    const manResp = await fetch(`${baseUrl}/manifest.json`);
    if (!manResp.ok) throw new Error(`HTTP ${manResp.status} loading manifest.json`);
    const manifest = await manResp.json();
    const totalBytes = manifest.total_bytes || 1;
    let loadedBytes = 0;
    const reportProgress = (stage, delta) => {
      loadedBytes += delta;
      const pct = Math.min(99, Math.round((loadedBytes / totalBytes) * 100));
      self.postMessage({
        type: "progress",
        stage,
        pct,
        loadedMb: +(loadedBytes / (1024 * 1024)).toFixed(1),
        totalMb: +(totalBytes / (1024 * 1024)).toFixed(1),
      });
    };

    const cache = typeof caches !== "undefined"
      ? await caches.open(`persian-stt-${manifest.version || "v1"}`)
      : null;
    const get = (name) =>
      fetchWithCacheAndProgress(`${baseUrl}/${name}`, cache, (d) => reportProgress(`Downloading ${name}`, d));

    const [cfgBytes, tokBytes, fbBytes, winBytes, preBytes, decBytes, jointBytes, vadBytes] =
      await Promise.all([
        get("streaming_config.json"),
        get("tokens.json"),
        get("mel_fb.bin"),
        get("mel_window.bin"),
        get("pre_encode.onnx"),
        get("decoder_step.int8.onnx"),
        get("joint_step.onnx"),
        get("silero_vad.onnx"),
      ]);

    const encShardBufs = await Promise.all(manifest.encoder_parts.map((part) => get(part)));
    const encFull = new Uint8Array(manifest.encoder_bytes);
    let off = 0;
    for (const s of encShardBufs) {
      encFull.set(s, off);
      off += s.byteLength;
    }

    self.postMessage({
      type: "progress",
      stage: `Compiling ONNX WASM (${threads} thread${threads > 1 ? "s" : ""})…`,
      pct: 99,
      loadedMb: +(totalBytes / (1024 * 1024)).toFixed(1),
      totalMb: +(totalBytes / (1024 * 1024)).toFixed(1),
    });

    const cfg = JSON.parse(new TextDecoder().decode(cfgBytes));
    const pieces = JSON.parse(new TextDecoder().decode(tokBytes));
    const melFbFlat = new Float32Array(fbBytes.buffer, fbBytes.byteOffset, fbBytes.byteLength / 4);
    const melWin400 = new Float32Array(winBytes.buffer, winBytes.byteOffset, winBytes.byteLength / 4);

    const opt = { executionProviders: ["wasm"] };
    const [preSess, encSess, decSess, jointSess, vadSess] = await Promise.all([
      ort.InferenceSession.create(preBytes, opt),
      ort.InferenceSession.create(encFull, opt),
      ort.InferenceSession.create(decBytes, opt),
      ort.InferenceSession.create(jointBytes, opt),
      ort.InferenceSession.create(vadBytes, opt),
    ]);

    engine = new BrowserAmirHybrid(
      ort,
      { preSess, encSess, decSess, jointSess },
      cfg,
      pieces,
      melFbFlat,
      melWin400
    );
    vad = new SileroVadSession(ort, vadSess);
    if (speaker_model === "wespeaker") {
      self.postMessage({ type: "speaker_loading" });
      await configureSpeaker(speaker_model);
    }
    self.postMessage({ type: "ready", threads, stt_model_id: "amir_hybrid_onnx_int8" });
  }

  async function processPcmChunk(buffer) {
    if (!engine || !vad) return;
    const t0 = performance.now();
    const pcm16 = new Int16Array(buffer);
    const raw = new Float32Array(pcm16.length);
    for (let i = 0; i < pcm16.length; i++) raw[i] = pcm16[i] / 32768.0;

    const dRes = dsp.processChunk(raw);
    const isSpeech = await vad.isSpeech(dRes.vadWav);
    const pace = PACE_MAP[pacePreset] || PACE_MAP.fast_160ms;
    const base = {
      stt_model_id: "amir_hybrid_onnx_int8",
      pace_preset: pacePreset,
      rms: dRes.cleanRms,
      snr_db: dRes.snrDb,
      viz: dRes.viz,
      ...speakerFields(),
    };

    if (isSpeech) {
      const decision = await matchSpeaker(dRes.vadWav);
      if (decision) {
        if (speaker && speaker.speaker_id !== decision.speaker_id && sttState) {
          const previous = await engine.finishStream(sttState, { chunkFrames: pace.chunkFrames });
          self.postMessage({ ...base, type: "final", text: previous.text, boundary: true });
          sttState = null;
          voiceWindow = voiceWindow.slice(-15360);
        }
        speaker = decision;
        speakerCount = decision.num_speakers;
      }
      Object.assign(base, speakerFields());
      let feedWav = dRes.sttWav;
      if (preroll.length > 0) {
        let len = feedWav.length;
        for (const p of preroll) len += p.length;
        const cat = new Float32Array(len);
        let off = 0;
        for (const p of preroll) {
          cat.set(p, off);
          off += p.length;
        }
        cat.set(feedWav, off);
        feedWav = cat;
        preroll = [];
      }
      silenceSamples = 0;
      inSpeech = true;
      const step = await engine.streamStep(feedWav, sttState, { chunkFrames: pace.chunkFrames });
      sttState = step.state;
      self.postMessage({
        ...base,
        type: "partial",
        text: step.text,
        chunk_proc_ms: +(performance.now() - t0).toFixed(2),
      });
      return;
    }

    preroll.push(dRes.sttWav);
    if (preroll.length > PREROLL_CHUNKS) preroll.shift();

    if (inSpeech) {
      silenceSamples += raw.length;
      if (silenceSamples >= 7680 && voiceWindow.length) {
        clearWindow();
        await speakerRequest("pause");
      }
      if (silenceSamples >= pace.silenceEndSamples) {
        const fin = await engine.finishStream(sttState, { chunkFrames: pace.chunkFrames });
        sttState = null;
        inSpeech = false;
        silenceSamples = 0;
        self.postMessage({
          ...base,
          ...speakerFields(true),
          type: "final",
          text: fin.text,
          chunk_proc_ms: +(performance.now() - t0).toFixed(2),
        });
        speaker = null;
        return;
      }
      const step = await engine.streamStep(dRes.sttWav, sttState, { chunkFrames: pace.chunkFrames });
      sttState = step.state;
      self.postMessage({
        ...base,
        type: "partial",
        text: step.text,
        chunk_proc_ms: +(performance.now() - t0).toFixed(2),
      });
      return;
    }

    self.postMessage({
      ...base,
      type: "silence",
      text: "",
      chunk_proc_ms: +(performance.now() - t0).toFixed(2),
    });
  }

  async function finishAndReset(action) {
    const pace = PACE_MAP[pacePreset] || PACE_MAP.fast_160ms;
    if (sttState && engine) {
      const fin = await engine.finishStream(sttState, { chunkFrames: pace.chunkFrames });
      sttState = null;
      inSpeech = false;
      silenceSamples = 0;
      if (fin.text) {
        self.postMessage({
          type: "final",
          text: fin.text,
          ...speakerFields(true),
          stt_model_id: "amir_hybrid_onnx_int8",
        });
      }
    }
    clearWindow();
    speaker = null;
    preroll = [];
    await speakerRequest(action === "reset" ? "reset" : "pause");
    if (action === "reset") {
      speakerCount = 0;
      dsp.reset();
      if (vad) vad.reset();
      inSpeech = false;
      silenceSamples = 0;
      sttState = null;
      self.postMessage({ type: "reset", max_speakers: speakerWorker ? 20 : 1 });
    }
  }

  self.onmessage = (ev) => {
    const msg = ev.data || {};
    msgQueue = msgQueue
      .then(async () => {
        if (msg.action === "init") await initEngine(msg);
        else if (msg.action === "pcm16") await processPcmChunk(msg.buffer);
        else if (msg.action === "config") {
          if (msg.speaker_model && (msg.speaker_model === "wespeaker") !== Boolean(speakerWorker)) {
            await finishAndReset("finish");
            await configureSpeaker(msg.speaker_model);
          }
          if (msg.pace_preset && PACE_MAP[msg.pace_preset]) pacePreset = msg.pace_preset;
          if (msg.stt_frontend) dsp.mode = msg.stt_frontend;
          self.postMessage({
            type: "config",
            speaker_configured: Boolean(msg.speaker_model),
            stt_model_id: "amir_hybrid_onnx_int8",
            stt_frontend: dsp.mode,
            pace_preset: pacePreset,
            stt_chunk_ms: pacePreset === "accurate_560ms" ? 560 : pacePreset === "slow_240ms" ? 240 : 160,
          });
        } else if (msg.action === "finish" || msg.action === "reset") {
          await finishAndReset(msg.action);
        }
      })
      .catch((err) => {
        self.postMessage({ type: "error", error: String(err && err.message ? err.message : err) });
      });
  };
}
