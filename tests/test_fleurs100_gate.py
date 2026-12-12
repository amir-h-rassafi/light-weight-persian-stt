"""The amir_hybrid pass line is normalized WER under 7% on 100 FLEURS clips."""

from persian_stt.evaluation import FLEURS100_WER_LIMIT, fleurs100_gate


def test_fleurs100_gate_is_strictly_under_seven_on_one_hundred_clips() -> None:
    assert FLEURS100_WER_LIMIT == 7.0
    assert fleurs100_gate(6.99)["pass"] is True
    assert fleurs100_gate(7.0)["pass"] is False
    assert fleurs100_gate(6.5, n=99)["pass"] is False
    assert fleurs100_gate(22.40)["pass"] is False
