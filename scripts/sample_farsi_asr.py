"""Sample aligned audio from pinned farsi-asr YouTube archives without extracting them."""

import argparse
import html
import io
import random
import re
import tarfile
from pathlib import Path, PurePosixPath

import soundfile as sf
import torch
import torchaudio

from persian_stt.data import is_valid_utterance, normalize_fa_en

TIMING = re.compile(r'((?:\d{2,}:)?\d{2}:\d{2}\.\d{3})\s+-->\s+((?:\d{2,}:)?\d{2}:\d{2}\.\d{3})')


def _seconds(stamp: str) -> float:
    return sum(float(part) * 60**i for i, part in enumerate(reversed(stamp.split(':'))))


def cues(vtt: str):
    """Yield start, end, and normalized text for Persian subtitle cues."""
    for block in re.split(r'\n\s*\n', vtt.replace('\r\n', '\n')):
        lines = block.splitlines()
        if lines and lines[0].startswith(('NOTE', 'STYLE', 'REGION')):
            continue
        for i, line in enumerate(lines[:2]):
            match = TIMING.match(line.strip())
            if not match:
                continue
            start, end = map(_seconds, match.groups())
            text = normalize_fa_en(html.unescape(re.sub(r'<[^>]*>', '', ' '.join(lines[i + 1:]))))
            if text and 1.5 <= end - start <= 20:
                yield start, end, text
            break


def archive_samples(archive: Path, rng: random.Random, per_video: int):
    with tarfile.open(archive, 'r:gz') as tar:
        files = {m.name: m for m in tar.getmembers() if m.isfile()}
        for name, member in sorted(files.items()):
            if not name.endswith(('.fa.vtt', '.fa-IR.vtt')):
                continue
            folder = PurePosixPath(name).parent
            audio = files.get(str(folder / f'{folder.name}.opus'))
            if audio is None:
                continue
            subtitles = list(cues(tar.extractfile(member).read().decode('utf-8-sig')))
            if not subtitles:
                continue
            rng.shuffle(subtitles)
            with sf.SoundFile(io.BytesIO(tar.extractfile(audio).read())) as sound:
                resample = torchaudio.transforms.Resample(sound.samplerate, 16000)
                kept = 0
                for start, end, text in subtitles:
                    first, last = (round(t * sound.samplerate) for t in (start, end))
                    if last > len(sound):
                        continue
                    sound.seek(first)
                    samples = sound.read(last - first, always_2d=True, dtype='float32')
                    if len(samples) != last - first:
                        continue
                    wav = resample(torch.from_numpy(samples).mean(dim=1))
                    if not is_valid_utterance(wav, text):
                        continue
                    yield {'id': f'{folder.name}:{round(start * 1000)}', 'video_id': folder.name,
                           'channel_id': folder.parent.name, 'start_seconds': start,
                           'text': text, 'wav_16k': wav, 'archive': archive.name}
                    kept += 1
                    if kept == per_video:
                        break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', nargs='+', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--limit', type=int, default=100)
    parser.add_argument('--per-video', type=int, default=6)
    args = parser.parse_args()
    if args.limit < 1 or args.per_video < 1:
        parser.error('limit and per-video must be positive')
    torch.set_num_threads(4)
    rng = random.Random(42)
    samples = {}
    for archive in sorted(args.archives):
        for row in archive_samples(archive, rng, args.per_video):
            samples.setdefault(row['id'], row)
    if not samples:
        raise ValueError('No intact Persian subtitle cues found')
    rows = list(samples.values())
    rng.shuffle(rows)
    rows = rows[:args.limit]
    torch.save(rows, args.out)
    print(f'Saved {len(rows)} clips from {len({r["video_id"] for r in rows})} videos and '
          f'{len({r["channel_id"] for r in rows})} channels', flush=True)


if __name__ == '__main__':
    main()
