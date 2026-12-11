"""VTT cue boundaries preserve subtitle text and reject incomplete cues."""

import importlib.util
from pathlib import Path


def test_multiline_persian_cues_keep_audio_offsets():
    path = Path(__file__).resolve().parents[1] / 'scripts' / 'sample_farsi_asr.py'
    spec = importlib.util.spec_from_file_location('sample_farsi_asr', path)
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    vtt = '''WEBVTT
Language: fa

NOTE ignored comment block
00:00:01.000 --> 00:00:03.500
این نباید بماند

cue-1
00:01:02.050 --> 00:01:04.500 align:start
<i>سلام</i>
دنیای امروز

00:01:04.500 --> 00:01:04.900
خیلی کوتاه
'''
    assert list(loader.cues(vtt)) == [(62.05, 64.5, 'سلام دنیای امروز')]
