"""Token n-gram used to rescore RNN-T beams. Eval text must stay out of the counts."""

import math

from persian_stt.evaluation.ngram import TokenNgram


def test_seen_continuation_beats_an_unseen_token() -> None:
    lm = TokenNgram([[1, 2, 3], [1, 2, 3], [1, 2, 4]], order=3)
    assert lm.logprob((1, 2), 3) > lm.logprob((1, 2), 9)
    assert lm.logprob((), 1) > lm.logprob((), 9)


def test_logprob_is_finite_and_not_positive() -> None:
    lm = TokenNgram([[7, 8]], order=2, delta=0.1)
    for ctx, tok in (((), 7), ((7,), 8), ((7, 8), 1), ((), 3)):
        value = lm.logprob(ctx, tok)
        assert math.isfinite(value)
        assert value <= 0.0
