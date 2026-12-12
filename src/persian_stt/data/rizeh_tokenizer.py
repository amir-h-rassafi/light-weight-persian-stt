"""Bilingual SentencePiece BPE tokenizer (1,024 fa -> 1,280 fa+en) for Rizeh Hybrid."""

import re
import tempfile
from collections.abc import Iterable
from pathlib import Path

import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as sp_pb2

from persian_stt.data.normalizer import normalize_fa_en

DEFAULT_ENGLISH_SEED_TERMS: tuple[str, ...] = (
    "api", "app", "async", "audio", "backend", "batch", "benchmark", "branch", "browser",
    "budget", "build", "cache", "checkpoint", "chunk", "client", "cloud", "cluster",
    "code", "commit", "config", "container", "cpu", "cuda", "data", "database", "dataset",
    "debug", "decoder", "demo", "deploy", "device", "docker", "download", "embedding",
    "encoder", "endpoint", "english", "error", "eval", "feature", "file", "filter",
    "framework", "frontend", "function", "git", "github", "gpu", "gradient", "graph",
    "http", "huggingface", "input", "json", "kernel", "latency", "layer", "linux",
    "local", "log", "loss", "markdown", "mel", "memory", "metric", "mic", "mobile",
    "modal", "model", "module", "network", "node", "noise", "onnx", "output", "packet",
    "parameter", "persian", "pipeline", "port", "python", "pytorch", "quantization",
    "query", "real time", "realtime", "repo", "request", "response", "router", "runtime",
    "sample", "script", "server", "session", "signal", "snr", "speaker", "spectrogram",
    "speech", "split", "stage", "state", "step", "stream", "streaming", "stt", "switch",
    "sync", "system", "target", "tensor", "test", "text", "thread", "token", "tokenizer",
    "train", "training", "transcript", "transformer", "tts", "type", "ui", "unit",
    "upload", "url", "user", "uv", "vad", "validation", "version", "video", "voice",
    "vram", "web", "websocket", "weight", "wer", "cer", "worker", "yaml", "youtube",
    "zero shot", "zipformer", "fastapi", "starlette", "react", "typescript", "javascript",
)

_ASCII_EN_RE = re.compile(r"[^a-z0-9' ]+")


class RizehBilingualTokenizer:
    """SentencePiece BPE tokenizer whose RNN-T/CTC <blank> sits at index vocab_size."""

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        self.sp = spm.SentencePieceProcessor(model_file=str(self.model_path))

    @property
    def vocab_size(self) -> int:
        return int(self.sp.get_piece_size())

    @property
    def blank_id(self) -> int:
        return self.vocab_size

    @property
    def unk_id(self) -> int:
        return int(self.sp.unk_id())

    def encode(self, text: str, *, normalize: bool = True) -> list[int]:
        """Encode normalized text into non-blank SentencePiece IDs (< vocab_size)."""
        prepared = normalize_fa_en(text) if normalize else text
        if not prepared:
            return []
        return [int(i) for i in self.sp.encode(prepared, out_type=int)]

    def decode(self, token_ids: Iterable[int]) -> str:
        """Decode piece IDs, dropping blank (>= vocab_size) and invalid indices."""
        clean = [int(i) for i in token_ids if 0 <= int(i) < self.vocab_size]
        if not clean:
            return ""
        return str(self.sp.decode(clean)).strip()

    def ctc_decode(self, frame_token_ids: Iterable[int]) -> str:
        """Collapse repeated frame IDs, drop blanks, and decode."""
        collapsed: list[int] = []
        prev: int | None = None
        for raw_id in frame_token_ids:
            tid = int(raw_id)
            if tid != prev:
                if tid != self.blank_id:
                    collapsed.append(tid)
                prev = tid
        return self.decode(collapsed)


def _clean_english_line(text: str) -> str:
    lowered = text.lower().replace("’", "'").replace("`", "'")
    cleaned = _ASCII_EN_RE.sub(" ", lowered)
    return " ".join(cleaned.split())


def expand_rizeh_tokenizer_with_english(
    base_model_path: str | Path,
    out_model_path: str | Path,
    english_texts: Iterable[str] = (),
    *,
    num_new_tokens: int = 256,
) -> RizehBilingualTokenizer:
    """Append merge-consistent Latin English BPE pieces onto Rizeh's 1,024 Persian BPE model."""
    base_bytes = Path(base_model_path).read_bytes()
    base_mp = sp_pb2.ModelProto()
    base_mp.ParseFromString(base_bytes)

    existing = {p.piece for p in base_mp.pieces}
    lines = [_clean_english_line(t) for t in english_texts]
    lines.extend(_clean_english_line(t) for t in DEFAULT_ENGLISH_SEED_TERMS for _ in range(3))
    # Guarantee full a-z, 0-9, and apostrophe coverage regardless of corpus mix.
    lines.append("a b c d e f g h i j k l m n o p q r s t u v w x y z 0 1 2 3 4 5 6 7 8 9 don't it's")
    lines = [line for line in lines if line]

    # Reserve exact capacity so all single-char fallbacks and top BPE merges fit cleanly.
    target_en_vocab = num_new_tokens + 2
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_dir = Path(tmpdir)
        corpus = tmp_dir / "en.txt"
        corpus.write_text("\n".join(lines) + "\n", encoding="utf-8")
        en_prefix = tmp_dir / "en_bpe"
        spm.SentencePieceTrainer.Train(
            input=str(corpus),
            model_prefix=str(en_prefix),
            vocab_size=target_en_vocab,
            model_type="bpe",
            normalization_rule_name="nmt_nfkc_cf",
            character_coverage=1.0,
            unk_id=0,
            bos_id=-1,
            eos_id=-1,
            byte_fallback=False,
            add_dummy_prefix=True,
            hard_vocab_limit=False,
        )
        en_mp = sp_pb2.ModelProto()
        en_mp.ParseFromString(en_prefix.with_suffix(".model").read_bytes())

    novel = [p for p in en_mp.pieces if p.piece not in existing]
    singles = [p for p in novel if len(p.piece) == 1]
    merges = [p for p in novel if len(p.piece) > 1]
    # Keep merges in descending priority up to budget, then all single-character fallbacks.
    max_merges = max(0, num_new_tokens - len(singles))
    selected = merges[:max_merges] + singles
    selected = selected[:num_new_tokens]

    min_score = min((p.score for p in base_mp.pieces), default=-1022.0)
    for added, src_piece in enumerate(selected):
        new_piece = base_mp.pieces.add()
        new_piece.piece = src_piece.piece
        new_piece.score = float(min_score - 1.0 - added)
        new_piece.type = src_piece.type
        existing.add(src_piece.piece)

    if len(selected) < num_new_tokens:
        raise RuntimeError(
            f"Expected {num_new_tokens} new English BPE pieces, only gathered {len(selected)}"
        )

    base_mp.trainer_spec.vocab_size = len(base_mp.pieces)
    out_path = Path(out_model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(base_mp.SerializeToString())
    return RizehBilingualTokenizer(out_path)
