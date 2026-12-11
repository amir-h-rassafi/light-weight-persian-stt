"""Prove audio-dependent learning on a few intact clips before spending on full training."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from persian_stt.data import train_bilingual_tokenizer
from persian_stt.evaluation import compute_wer_cer
from persian_stt.models import build_model
from persian_stt.training import TrainConfig, collate_ctc_batch, train_loop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=Path, required=True, help='Trusted local list of wav_16k/text dicts')
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--count', type=int, default=2)
    parser.add_argument('--out-dir', type=Path, default=Path('checkpoints/overfit_v2'))
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    # The old smoke cache cut clips at exactly 6 s; exclude those poisoned examples.
    clips = [c for c in torch.load(args.samples, weights_only=True)
             if 0 < c['wav_16k'].numel() < 16000 * 6][:args.count]
    if len(clips) < 2:
        raise ValueError('Need at least two intact clips with different transcripts')
    if len({c['text'] for c in clips}) < 2:
        raise ValueError('Need distinct transcripts to rule out a constant-output model')
    # Equal duration removes the length cue that fooled the original smoke experiment.
    n = max(c['wav_16k'].numel() for c in clips)
    clips = [{**c, 'wav_16k': F.pad(c['wav_16k'], (0, n - c['wav_16k'].numel()))} for c in clips]
    tok = train_bilingual_tokenizer([c['text'] for c in clips], args.out_dir / 'tokenizer', 512)
    model = build_model('v2_streaming_ctc', tok)
    batch = collate_ctc_batch(clips, tok)
    def batches():
        while True:
            yield batch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    summary = train_loop(model, batches(), TrainConfig(
        steps=args.steps, lr=3e-4, warmup_steps=20, augment=False,
        log_every=25, save_every=args.steps, out_dir=str(args.out_dir),
    ), device, eval_sample=clips[0])
    predictions = []
    for clip in clips:
        _, state = model.stream_step(clip['wav_16k'])
        text, _ = model.finish_stream(state)
        predictions.append(text)
    scores = compute_wer_cer([c['text'] for c in clips], predictions)
    report = {**summary, **scores, 'predictions': predictions, 'references': [c['text'] for c in clips],
              'scope': 'training-set memorization only; not held-out accuracy'}
    (args.out_dir / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if scores['wer_norm'] >= 5:
        raise SystemExit('FAIL: streaming training-set WER must be below 5% before a long run')


if __name__ == '__main__':
    main()
