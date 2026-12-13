"""Token n-gram for shallow fusion. The caller must keep eval text out of the counts."""

from __future__ import annotations

import math


class TokenNgram:
    """Stupid-backoff n-gram over SentencePiece ids.

    A context with no count of the next token falls back to a shorter context.
    Each backoff step multiplies the probability by 0.4.
    """

    def __init__(
        self,
        sequences: list[list[int]],
        *,
        order: int = 3,
        delta: float = 0.1,
    ) -> None:
        if order < 1:
            raise ValueError("order must be at least 1")
        self.order = order
        self.delta = delta
        ctx_count: dict[tuple[int, ...], int] = {}
        joint: dict[tuple[int, ...], int] = {}
        vocab: set[int] = set()
        for seq in sequences:
            for i, raw in enumerate(seq):
                tok = int(raw)
                vocab.add(tok)
                for n in range(1, order + 1):
                    ctx = tuple(int(t) for t in seq[max(0, i - (n - 1)) : i])
                    ctx_count[ctx] = ctx_count.get(ctx, 0) + 1
                    key = ctx + (tok,)
                    joint[key] = joint.get(key, 0) + 1
        self._ctx = ctx_count
        self._joint = joint
        self.vocab_n = max(len(vocab), 1)

    def logprob(self, context: tuple[int, ...], token: int) -> float:
        """Return log P(token | context). Always finite and at most 0."""
        ctx = tuple(int(t) for t in context)[-(self.order - 1) :]
        tok = int(token)
        steps = 0
        while True:
            total = self._ctx.get(ctx, 0)
            hit = self._joint.get(ctx + (tok,), 0)
            if total > 0 and (hit > 0 or ctx == ()):
                prob = (hit + self.delta) / (total + self.delta * self.vocab_n)
                return math.log(prob) + steps * math.log(0.4)
            if ctx == ():
                return math.log(1.0 / self.vocab_n) + steps * math.log(0.4)
            ctx = ctx[1:]
            steps += 1
