"""Objective speaker verification & streaming diarization benchmark (tune vs unseen report split)."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torchaudio

from persian_stt.dsp import StreamingSpeechEnhancer
from persian_stt.speaker import (
    SherpaSpeakerEmbedder,
    SileroVoiceActivity,
    SpeakerEmbedder,
    StreamingSpeakerDiarizer,
)

ROOT = Path(__file__).resolve().parents[1]
CV_FA_DIR = Path("/home/amir/Downloads/persian_audio_1/fa")
DEEPMINE_DIR = Path("/home/amir/Downloads/SampleDeepMine/wav")
SPEAKER_DIR = ROOT / "checkpoints" / "speaker"
OUT_JSON = ROOT / "experiments" / "speaker_eval.json"

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 2560  # 160 ms
TARGET_RMS = 10.0 ** (-26.0 / 20.0)  # -26 dBFS
PAUSES_SEC = (0.0, 0.3, 0.8, 1.5)
K_VALUES = (1, 2, 4, 8, 12)

SPEAKER_MODEL_FILES = (
    "campplus.onnx",
    "wespeaker_en_voxceleb_resnet34_LM.onnx",
    "wespeaker_en_voxceleb_resnet293_LM.onnx",
    "3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx",
    "nemo_en_titanet_large.onnx",
)


@dataclass(frozen=True)
class TurnSegment:
    speaker_id: str
    start_sample: int
    end_sample: int


@dataclass
class ConversationData:
    k_speakers: int
    audio: torch.Tensor
    turns: list[TurnSegment]


def greedy_max_overlap_mapping(
    overlap_counts: dict[tuple[str, str], int],
) -> tuple[dict[str, str], dict[str, str]]:
    """Pure-Python 1-to-1 greedy assignment maximizing shared voiced samples."""
    ranked = sorted(
        ((cnt, t_spk, p_spk) for (t_spk, p_spk), cnt in overlap_counts.items() if cnt > 0),
        key=lambda x: (-x[0], x[1], x[2]),
    )
    pred_to_true: dict[str, str] = {}
    true_to_pred: dict[str, str] = {}
    for _cnt, t_spk, p_spk in ranked:
        if t_spk not in true_to_pred and p_spk not in pred_to_true:
            true_to_pred[t_spk] = p_spk
            pred_to_true[p_spk] = t_spk
    return pred_to_true, true_to_pred


def compute_conversation_metrics(
    turns: list[TurnSegment],
    chunk_predictions: list[tuple[int, int, str]],
    num_pred_speakers: int,
    *,
    sample_rate: int = SAMPLE_RATE,
) -> dict[str, float]:
    """Compute objective diarization metrics from decided chunk labels and turn spans."""
    true_speakers = sorted({t.speaker_id for t in turns})
    k_true = len(true_speakers)

    overlap_counts: dict[tuple[str, str], int] = defaultdict(int)
    turn_votes: list[Counter[str]] = [Counter() for _ in turns]
    turn_decided_chunks: list[list[tuple[int, int, str]]] = [[] for _ in turns]

    for c_start, c_end, pred in chunk_predictions:
        if not pred or pred == "Speaker …" or pred == "Speaker unknown":
            continue
        for idx, turn in enumerate(turns):
            ov = min(c_end, turn.end_sample) - max(c_start, turn.start_sample)
            if ov > 0:
                overlap_counts[(turn.speaker_id, pred)] += ov
                turn_votes[idx][pred] += ov
                turn_decided_chunks[idx].append((c_start, c_end, pred))

    pred_to_true, true_to_pred = greedy_max_overlap_mapping(overlap_counts)
    total_ov = sum(overlap_counts.values())
    correct_ov = sum(
        cnt for (t_spk, p_spk), cnt in overlap_counts.items() if pred_to_true.get(p_spk) == t_spk
    )
    speaker_acc = float(correct_ov / total_ov) if total_ov > 0 else 0.0

    turn_ok = 0
    seen_first_pred: dict[str, str] = {}
    return_total = 0
    return_hits = 0
    switch_latencies_ms: list[float] = []

    for idx, turn in enumerate(turns):
        votes = turn_votes[idx]
        maj_pred = votes.most_common(1)[0][0] if votes else None
        if maj_pred is not None and pred_to_true.get(maj_pred) == turn.speaker_id:
            turn_ok += 1

        if turn.speaker_id not in seen_first_pred:
            if maj_pred is not None:
                seen_first_pred[turn.speaker_id] = maj_pred
        else:
            return_total += 1
            if maj_pred is not None and (
                maj_pred == seen_first_pred[turn.speaker_id]
                or pred_to_true.get(maj_pred) == turn.speaker_id
            ):
                return_hits += 1

        if idx > 0 and turn.speaker_id != turns[idx - 1].speaker_id:
            mapped_pred = true_to_pred.get(turn.speaker_id)
            if mapped_pred is not None:
                for _cs, ce, p in turn_decided_chunks[idx]:
                    if p == mapped_pred:
                        lat_ms = max(0.0, 1000.0 * (ce - turn.start_sample) / float(sample_rate))
                        switch_latencies_ms.append(lat_ms)
                        break

    return {
        "speaker_accuracy": round(speaker_acc, 4),
        "count_error": float(abs(num_pred_speakers - k_true)),
        "false_new_speakers": float(max(0, num_pred_speakers - k_true)),
        "missed_speakers": float(len(set(true_speakers) - set(true_to_pred.keys()))),
        "turn_accuracy": round(turn_ok / max(1, len(turns)), 4),
        "return_recall": round(return_hits / return_total, 4) if return_total > 0 else 1.0,
        "switch_latency_ms": (
            round(sum(switch_latencies_ms) / len(switch_latencies_ms), 1)
            if switch_latencies_ms
            else 0.0
        ),
    }


class TimedCachedEmbedder:
    """Thread-safe exact-input cache around an ONNX SpeakerEmbedder with runtime timing."""

    def __init__(self, inner: SpeakerEmbedder) -> None:
        self.inner = inner
        self._cache: dict[bytes, torch.Tensor] = {}
        self.latencies_ms: list[float] = []

    def __call__(self, wav_16k: torch.Tensor) -> torch.Tensor:
        arr = wav_16k.detach().cpu().contiguous().float().numpy()
        key = hashlib.blake2b(arr.tobytes(), digest_size=16).digest()
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        t0 = time.perf_counter()
        emb = self.inner(wav_16k)
        self.latencies_ms.append(1000.0 * (time.perf_counter() - t0))
        self._cache[key] = emb
        return emb

    def p95_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        vals = sorted(self.latencies_ms)
        return round(vals[int(0.95 * (len(vals) - 1))], 2)


def _decode_resample_16k(path: Path) -> torch.Tensor | None:
    try:
        data, sr = sf.read(path, dtype="float32")
    except (OSError, RuntimeError, ValueError):
        return None
    w = torch.from_numpy(np.asarray(data, dtype=np.float32))
    if w.dim() == 2:
        w = w.mean(dim=-1)
    if sr != SAMPLE_RATE and w.numel() > 0:
        w = torchaudio.functional.resample(w, sr, SAMPLE_RATE)
    dur = w.numel() / SAMPLE_RATE
    if dur < 1.8 or dur > 14.0:
        return None
    rms = float(w.pow(2).mean().sqrt())
    if rms < 1e-4:
        return None
    peak = float(w.abs().max())
    gain = min(TARGET_RMS / rms, 0.90 / max(peak, 1e-6))
    return (w * gain).float()


def load_speaker_pools(seed: int = 42) -> tuple[dict[str, list[torch.Tensor]], dict[str, list[torch.Tensor]]]:
    """Load real Persian speakers from Common Voice fa + SampleDeepMine into disjoint halves."""
    speakers: dict[str, list[torch.Tensor]] = {}

    if CV_FA_DIR.exists():
        cv_paths: dict[str, list[Path]] = defaultdict(list)
        seen_paths: set[str] = set()
        for tsv_name in ("validated.tsv", "other.tsv"):
            tsv = CV_FA_DIR / tsv_name
            if not tsv.exists():
                continue
            with tsv.open(encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    rel = row.get("path", "")
                    cid = row.get("client_id", "")
                    if not rel or not cid or rel in seen_paths:
                        continue
                    clip_p = CV_FA_DIR / "clips" / rel
                    if clip_p.exists():
                        seen_paths.add(rel)
                        cv_paths[f"cv_{cid[:12]}"].append(clip_p)
        for spk_id, paths in sorted(cv_paths.items()):
            if len(paths) < 6:
                continue
            decoded: list[torch.Tensor] = []
            for p in paths[:16]:
                w = _decode_resample_16k(p)
                if w is not None:
                    decoded.append(w)
                if len(decoded) >= 10:
                    break
            if len(decoded) >= 6:
                speakers[spk_id] = decoded

    if DEEPMINE_DIR.exists():
        for spk_dir in sorted(d for d in DEEPMINE_DIR.iterdir() if d.is_dir()):
            decoded = []
            for wav_p in sorted(spk_dir.rglob("*.wav"))[:18]:
                w = _decode_resample_16k(wav_p)
                if w is not None:
                    decoded.append(w)
                if len(decoded) >= 10:
                    break
            if len(decoded) >= 6:
                speakers[f"dm_{spk_dir.name}"] = decoded

    keys = sorted(speakers.keys())
    random.Random(seed).shuffle(keys)
    mid = len(keys) // 2
    return {k: speakers[k] for k in keys[:mid]}, {k: speakers[k] for k in keys[mid:]}


def synthesize_conversations(
    pool: dict[str, list[torch.Tensor]],
    *,
    k_values: tuple[int, ...] = K_VALUES,
    convs_per_k: int = 3,
    seed: int = 100,
) -> list[ConversationData]:
    """Synthesize multi-turn 3-9 s conversations with mixed pauses and returning speakers."""
    rng = random.Random(seed)
    all_spk = sorted(pool.keys())
    conversations: list[ConversationData] = []
    for k in k_values:
        if k > len(all_spk):
            continue
        for c_idx in range(convs_per_k):
            chosen = rng.sample(all_spk, k)
            n_turns = max(12, min(20, max(12, k + 6)))
            # Ensure every chosen speaker speaks at least once, and multiple speakers return
            order = list(chosen)
            if k == 1:
                order = [chosen[0]] * 12
            else:
                while len(order) < n_turns:
                    cand = rng.choice(chosen)
                    if cand != order[-1]:
                        order.append(cand)
            clip_cursor = {s: 0 for s in chosen}
            parts: list[torch.Tensor] = []
            turns: list[TurnSegment] = []
            cursor = 0

            for t_idx, spk in enumerate(order):
                if t_idx > 0:
                    pause_s = PAUSES_SEC[(t_idx + c_idx) % len(PAUSES_SEC)]
                    n_pause = round(pause_s * SAMPLE_RATE)
                    if n_pause > 0:
                        parts.append(torch.zeros(n_pause, dtype=torch.float32))
                        cursor += n_pause

                spk_clips = pool[spk]
                c_pos = clip_cursor[spk]
                seg = spk_clips[c_pos % len(spk_clips)]
                clip_cursor[spk] = c_pos + 1
                # Join a second clip if short (< 3.0 s), capping at <= 8.5 s
                while seg.numel() < int(3.0 * SAMPLE_RATE) and len(spk_clips) > 1:
                    nxt = spk_clips[clip_cursor[spk] % len(spk_clips)]
                    clip_cursor[spk] += 1
                    seg = torch.cat([seg, nxt], dim=0)
                    if seg.numel() >= int(7.5 * SAMPLE_RATE):
                        break
                target_max = int(rng.uniform(4.5, 8.8) * SAMPLE_RATE)
                seg = seg[:target_max]
                parts.append(seg)
                turns.append(TurnSegment(speaker_id=spk, start_sample=cursor, end_sample=cursor + seg.numel()))
                cursor += seg.numel()

            # Trailing silence so the last turn flushes cleanly
            parts.append(torch.zeros(int(1.8 * SAMPLE_RATE), dtype=torch.float32))
            conversations.append(ConversationData(k_speakers=k, audio=torch.cat(parts), turns=turns))
    return conversations


def _pair_stats(
    clips_by_spk: dict[str, list[torch.Tensor]],
    embedder: SpeakerEmbedder,
    frontend: str,
) -> dict[str, float]:
    enh = StreamingSpeechEnhancer(sample_rate=SAMPLE_RATE, mode=frontend) if frontend != "raw" else None
    vecs: list[tuple[str, torch.Tensor]] = []
    lat_ms: list[float] = []
    for spk, clips in clips_by_spk.items():
        for w in clips[:4]:
            seg = w[: int(2.88 * SAMPLE_RATE)]
            if enh is not None:
                enh.reset()
                seg = enh.process_chunk(seg).clean_wav
            t0 = time.perf_counter()
            v = embedder(seg)
            lat_ms.append(1000.0 * (time.perf_counter() - t0))
            vecs.append((spk, v))

    same_sims: list[float] = []
    diff_sims: list[float] = []
    for i in range(len(vecs)):
        s_i, v_i = vecs[i]
        for j in range(i + 1, len(vecs)):
            s_j, v_j = vecs[j]
            sim = float(torch.dot(v_i, v_j))
            (same_sims if s_i == s_j else diff_sims).append(sim)

    same_arr = sorted(same_sims)
    diff_arr = sorted(diff_sims)
    # Empirical AUC via sampled/exact counts + EER threshold
    all_thrs = sorted({round(x, 3) for x in (same_arr + diff_arr)[:: max(1, len(diff_arr) // 80)]})
    best_key = (2.0, 2.0)
    best_eer = 1.0
    best_thr = 0.5
    for thr in all_thrs:
        far = sum(1 for d in diff_arr if d >= thr) / max(1, len(diff_arr))
        frr = sum(1 for s in same_arr if s < thr) / max(1, len(same_arr))
        err = 0.5 * (far + frr)
        key = (abs(far - frr), err)
        if key < best_key:
            best_key = key
            best_eer = err
            best_thr = thr
    same_mean = sum(same_arr) / max(1, len(same_arr))
    diff_mean = sum(diff_arr) / max(1, len(diff_arr))
    lat_s = sorted(lat_ms)
    return {
        "same_mean": round(same_mean, 4),
        "diff_mean": round(diff_mean, 4),
        "gap": round(same_mean - diff_mean, 4),
        "eer": round(best_eer, 4),
        "eer_threshold": round(best_thr, 3),
        "embed_ms_p95": round(lat_s[int(0.95 * (len(lat_s) - 1))], 2) if lat_s else 0.0,
    }


def precompute_frontend_streams(
    conversations: list[ConversationData],
    vad_path: Path,
    frontend: str,
) -> list[tuple[ConversationData, list[tuple[int, torch.Tensor, bool]]]]:
    """Run Stateful DSP + Silero VAD once per (conversation, frontend) for fast Phase B sweeps."""
    out: list[tuple[ConversationData, list[tuple[int, torch.Tensor, bool]]]] = []
    for conv in conversations:
        full_enh = StreamingSpeechEnhancer(sample_rate=SAMPLE_RATE, mode="full")
        spk_enh = (
            StreamingSpeechEnhancer(sample_rate=SAMPLE_RATE, mode=frontend)
            if frontend not in ("raw", "full")
            else None
        )
        vad = SileroVoiceActivity(str(vad_path))
        chunks: list[tuple[int, torch.Tensor, bool]] = []
        n_samples = conv.audio.numel()
        for start in range(0, n_samples, CHUNK_SAMPLES):
            raw = conv.audio[start : min(n_samples, start + CHUNK_SAMPLES)]
            if raw.numel() < CHUNK_SAMPLES:
                raw = torch.nn.functional.pad(raw, (0, CHUNK_SAMPLES - raw.numel()))
            vad_wav = full_enh.process_chunk(raw, include_viz=False).clean_wav
            spk_wav = (
                vad_wav
                if frontend == "full"
                else (spk_enh.process_chunk(raw, include_viz=False).clean_wav if spk_enh else raw)
            )
            chunks.append((start, spk_wav, bool(vad(vad_wav))))
        out.append((conv, chunks))
    return out


def run_streaming_eval(
    conversations: list[ConversationData],
    embedder: SpeakerEmbedder,
    vad_path: Path,
    cfg: dict[str, Any],
    *,
    precomputed: list[tuple[ConversationData, list[tuple[int, torch.Tensor, bool]]]] | None = None,
) -> dict[str, Any]:
    """Run full streaming pipeline over conversations and aggregate metrics per K and overall."""
    frontend = str(cfg["frontend"])
    cached = TimedCachedEmbedder(embedder) if not isinstance(embedder, TimedCachedEmbedder) else embedder
    by_k: dict[int, list[dict[str, float]]] = defaultdict(list)

    streams = (
        precomputed
        if precomputed is not None
        else precompute_frontend_streams(conversations, vad_path, frontend)
    )

    for conv, chunk_list in streams:
        diarizer = StreamingSpeakerDiarizer(
            cached,
            threshold=float(cfg["threshold"]),
            new_speaker_margin=float(cfg["new_speaker_margin"]),
            max_speakers=20,
            confirm_chunks=int(cfg["confirm_chunks"]),
            new_speaker_confirm_chunks=int(cfg["new_speaker_confirm_chunks"]),
            enforce_confirm_on_turn_start=True,
            min_speaker_sec=float(cfg["min_speaker_sec"]),
            speaker_window_sec=float(cfg["speaker_window_sec"]),
            silence_end_sec=1.28,
            speaker_hop_sec=0.32,
            speaker_reset_silence_sec=0.48,
            sample_rate=SAMPLE_RATE,
        )
        preds: list[tuple[int, int, str]] = []
        for start, spk_wav, is_speech in chunk_list:
            step = diarizer.process(spk_wav, is_speech)
            if step.decision is not None:
                preds.append((start, start + CHUNK_SAMPLES, step.decision.speaker_id))

        metrics = compute_conversation_metrics(conv.turns, preds, diarizer.num_speakers)
        by_k[conv.k_speakers].append(metrics)

    per_k_summary: dict[str, dict[str, float]] = {}
    all_rows: list[dict[str, float]] = []
    for k in sorted(by_k):
        rows = by_k[k]
        all_rows.extend(rows)
        per_k_summary[f"K={k}"] = {
            key: round(sum(r[key] for r in rows) / len(rows), 4) for key in rows[0]
        }

    overall = {key: round(sum(r[key] for r in all_rows) / len(all_rows), 4) for key in all_rows[0]}
    overall["embed_ms_p95"] = cached.p95_ms()
    return {"overall": overall, "by_k": per_k_summary}


def main() -> None:
    torch.set_num_threads(4)
    vad_path = SPEAKER_DIR / "silero_vad.onnx"
    assert vad_path.exists(), f"Missing {vad_path}"
    tune_pool, report_pool = load_speaker_pools(seed=42)
    print(f"Loaded Persian speaker pools: tune={len(tune_pool)}, report={len(report_pool)}", flush=True)

    # Phase A: Pre-screen all 5 ONNX speaker models on hpf (+ raw for fast <120 ms models)
    phase_a: dict[str, dict[str, Any]] = {}
    embedders: dict[str, SherpaSpeakerEmbedder] = {}
    for fname in SPEAKER_MODEL_FILES:
        mpath = SPEAKER_DIR / fname
        if not mpath.exists():
            continue
        emb = SherpaSpeakerEmbedder(str(mpath))
        embedders[fname] = emb
        hpf_stats = _pair_stats(tune_pool, emb, "hpf")
        phase_a[fname] = {"hpf": hpf_stats}
        print(f"[Phase A] {fname} (hpf): {hpf_stats}", flush=True)
        if hpf_stats["embed_ms_p95"] < 120.0:
            raw_stats = _pair_stats(tune_pool, emb, "raw")
            phase_a[fname]["raw"] = raw_stats
            print(f"[Phase A] {fname} (raw): {raw_stats}", flush=True)

    # Top 2 fast models (< 120 ms p95, always keeping campplus.onnx)
    fast_ranked = sorted(
        (m for m in phase_a if phase_a[m]["hpf"]["embed_ms_p95"] < 120.0),
        key=lambda m: phase_a[m]["hpf"]["eer"],
    )
    candidates = fast_ranked[:2]
    if "campplus.onnx" in phase_a and "campplus.onnx" not in candidates:
        candidates.append("campplus.onnx")
    print(f"Phase B streaming sweep candidates: {candidates}", flush=True)

    tune_convs = synthesize_conversations(tune_pool, k_values=K_VALUES, convs_per_k=3, seed=101)
    tune_streams = {"hpf": precompute_frontend_streams(tune_convs, vad_path, "hpf")}

    # Phase B: Streamlined streaming hyperparameter sweep on tune split
    best_obj = -1e9
    best_cfg: dict[str, Any] = {}
    phase_b_top: list[dict[str, Any]] = []
    cached_by_model = {m: TimedCachedEmbedder(embedders[m]) for m in candidates}

    for model_name in candidates:
        fe = "hpf"
        for win_s, min_s in ((1.92, 0.96), (2.24, 1.28)):
            for thr in (0.30, 0.34, 0.38, 0.42, 0.46):
                cfg = {
                    "model": model_name,
                    "frontend": fe,
                    "threshold": thr,
                    "new_speaker_margin": 0.06,
                    "speaker_window_sec": win_s,
                    "min_speaker_sec": min_s,
                    "confirm_chunks": 1,
                    "new_speaker_confirm_chunks": 2,
                }
                res = run_streaming_eval(
                    tune_convs,
                    cached_by_model[model_name],
                    vad_path,
                    cfg,
                    precomputed=tune_streams[fe],
                )
                ov = res["overall"]
                k1_false = res["by_k"]["K=1"]["false_new_speakers"]
                obj = ov["speaker_accuracy"] - 0.05 * ov["false_new_speakers"]
                if k1_false > 0.0 or ov["embed_ms_p95"] >= 120.0:
                    obj -= 0.50
                rec = {"config": cfg, "objective": round(obj, 4), "overall": ov, "k1_false": k1_false}
                phase_b_top.append(rec)
                if obj > best_obj:
                    best_obj = obj
                    best_cfg = cfg
                    print(
                        f"[Phase B new best obj={best_obj:.4f}] {cfg} -> {ov}",
                        flush=True,
                    )

    phase_b_top.sort(key=lambda r: r["objective"], reverse=True)

    # Phase C: One-shot unseen report evaluation (old baseline vs tuned winner)
    report_convs = synthesize_conversations(report_pool, k_values=K_VALUES, convs_per_k=3, seed=202)
    baseline_cfg = {
        "model": "campplus.onnx",
        "frontend": "full",
        "threshold": 0.44,
        "new_speaker_margin": 0.08,
        "speaker_window_sec": 2.88,
        "min_speaker_sec": 1.60,
        "confirm_chunks": 2,
        "new_speaker_confirm_chunks": 3,
    }
    report_baseline = run_streaming_eval(
        report_convs,
        embedders["campplus.onnx"],
        vad_path,
        baseline_cfg,
    )
    report_tuned = run_streaming_eval(
        report_convs,
        embedders[best_cfg["model"]],
        vad_path,
        best_cfg,
    )

    output = {
        "pools": {"tune_speakers": len(tune_pool), "report_speakers": len(report_pool)},
        "phase_a_prescreen": phase_a,
        "phase_b_candidates": candidates,
        "phase_b_top10": phase_b_top[:10],
        "selected_config": best_cfg,
        "report_baseline": {"config": baseline_cfg, **report_baseline},
        "report_tuned": {"config": best_cfg, **report_tuned},
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report -> {OUT_JSON}", flush=True)
    print("REPORT BASELINE:", json.dumps(report_baseline["overall"]), flush=True)
    print("REPORT TUNED   :", json.dumps(report_tuned["overall"]), flush=True)


if __name__ == "__main__":
    main()
