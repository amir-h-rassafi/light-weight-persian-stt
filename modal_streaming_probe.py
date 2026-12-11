"""One bounded v2 experiment: independent train/dev data, loss diagnostics, streaming WER.

No retries; 30 min GPU timeout and 15 min CPU preparation timeout. At published
2026-12-11 rates, requested compute is capped around $1.19 (before image build,
storage and egress), leaving substantial margin under the authorized $3 total.
"""
import itertools
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
image = (
    modal.Image.debian_slim(python_version='3.12')
    .pip_install('torch>=2.4.0', 'torchaudio>=2.4.0', 'safetensors>=0.4.0',
                 'huggingface-hub>=0.25.0', 'pyyaml>=6.0', 'numpy>=1.26.0,<2.3.0',
                 'datasets>=3.0.0', 'soundfile>=0.12.0', 'sentencepiece>=0.2.0',
                 'tensorboard>=2.17.0', 'jiwer>=3.0.0')
    .env({'PYTHONPATH': '/app/src'})
    .add_local_dir(ROOT / 'src', remote_path='/app/src')
)
app = modal.App('persian-stt-streaming-v2-probe', image=image)
volume = modal.Volume.from_name('persian-stt-streaming-v2-probe', create_if_missing=True)
MOUNT = '/vol'


@app.function(cpu=2, memory=4096, timeout=900, retries=0, max_containers=1,
              volumes={MOUNT: volume})
def prepare():
    import torch

    from persian_stt.data import iter_utterances, train_bilingual_tokenizer, transcript_hash
    root = Path(MOUNT)
    if (root / 'data.pt').exists():
        return 'Using existing v2 data cache'
    def short_clips(split, count):
        clips = []
        for clip in iter_utterances('fleurs_fa_ir', split=split):
            if clip['wav_16k'].numel() <= 12 * 16000:
                clips.append(clip)
            if len(clips) >= count:
                break
        if len(clips) < (32 if split == 'train' else 12):
            raise ValueError(f'Not enough intact {split} clips: {len(clips)}')
        return clips
    dev = short_clips('validation', 24)
    banned = {transcript_hash(c['text']) for c in dev}
    train = [c for c in short_clips('train', 160) if transcript_hash(c['text']) not in banned][:128]
    tok = train_bilingual_tokenizer([c['text'] for c in train], root / 'tokenizer', 512)
    # Inspect the exact CTC constraint before paying for GPU time.
    for split, clips in [('train', train), ('dev', dev)]:
        for c in clips:
            ids = tok.encode(c['text'])
            frames = (c['wav_16k'].numel() + 1279) // 1280
            required = len(ids) + sum(a == b for a, b in itertools.pairwise(ids))
            if required > frames:
                raise ValueError(f'Impossible {split} alignment for {c["id"]}: {required}>{frames}')
    torch.save({'train': train, 'dev': dev}, root / 'data.pt')
    volume.commit()
    return f'Cached {len(train)} train / {len(dev)} dev clips; vocab={tok.vocab_size}'


@app.function(gpu='L40S', cpu=4, memory=16384, timeout=1800, retries=0,
              max_containers=1, volumes={MOUNT: volume})
def experiment():
    import json
    import random
    import time
    from importlib.metadata import version

    import torch

    from persian_stt.data import BilingualCTCTokenizer
    from persian_stt.evaluation import (
        add_gaussian_noise_snr,
        compute_wer_cer,
        measure_streaming_latency_and_rtf,
    )
    from persian_stt.models import build_model
    from persian_stt.training import TrainConfig, collate_ctc_batch, train_loop

    started = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    volume.reload()
    root = Path(MOUNT)
    # A second invocation must not silently spend another training budget.
    if (root / 'report.json').exists():
        return json.loads((root / 'report.json').read_text())
    data = torch.load(root / 'data.pt', weights_only=True)
    tok = BilingualCTCTokenizer(root / 'tokenizer.model')
    model = build_model('v2_streaming_ctc', tok).cuda()
    rng = random.Random(42)
    def batches():
        while True:
            order = list(data['train'])
            rng.shuffle(order)
            for start in range(0, len(order), 4):
                yield collate_ctc_batch(order[start:start + 4], tok)
    def score(clips, noise=False):
        preds, refs = [], []
        for i, clip in enumerate(clips):
            wav = clip['wav_16k']
            if noise:
                wav = add_gaussian_noise_snr(wav, 10, seed=i)
            state = None
            for packet in wav.split(2560):
                _, state = model.stream_step(packet, state)
            pred, _ = model.finish_stream(state)
            preds.append(pred)
            refs.append(clip['text'])
        return {**compute_wer_cer(refs, preds), 'n': len(clips),
                'empty_fraction': sum(not p for p in preds) / len(preds),
                'references': refs, 'predictions': preds}
    before = score(data['dev'])
    print('BEFORE', json.dumps({k: v for k, v in before.items()
                                if k not in ('predictions', 'references')}), flush=True)
    summary = train_loop(model, batches(), TrainConfig(
        steps=1000, batch_size=4, lr=3e-4, warmup_steps=100, augment=True,
        dynamic_chunk_prob=0.5, log_every=25, save_every=250, stop_on_empty=True,
        max_seconds=1200, out_dir=str(root / 'checkpoints'),
    ), device='cuda', precision='bf16', eval_sample=data['train'][0])
    volume.commit()
    stopped_on_empty = summary['stop_reason'] == 'empty_probe'
    after = None if stopped_on_empty else score(data['dev'])
    noisy = None if stopped_on_empty else score(data['dev'], noise=True)
    train_score = None if stopped_on_empty else score(data['train'][:16])
    latency = None if stopped_on_empty else measure_streaming_latency_and_rtf(
        model, data['dev'][0]['wav_16k'], chunk_ms=160
    )
    elapsed = time.monotonic() - started
    report = {
        'arch': model.spec.arch_id, 'parameters': sum(p.numel() for p in model.parameters()),
        'seed': 42, 'dataset': 'google/fleurs fa_ir', 'train_clips': len(data['train']),
        'heldout_split': 'validation', 'test_used': False, 'summary': summary,
        'before': before, 'after': after, 'noisy_10db': noisy, 'train_subset': train_score,
        'latency': latency, 'gpu_elapsed_seconds': round(elapsed, 2),
        'estimated_gpu_cpu_ram_usd': round(elapsed * (0.000553 + 4 * 0.0000131 + 16 * 0.00000222), 4),
        'target_wer_percent': 5.0, 'target_met': after is not None and after['wer_norm'] < 5,
        'versions': {p: version(p) for p in ['torch', 'torchaudio', 'datasets', 'sentencepiece']},
    }
    (root / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    volume.commit()
    print('RESULT', json.dumps(report, ensure_ascii=False), flush=True)
    return report


@app.local_entrypoint()
def run():
    import json
    print(prepare.remote(), flush=True)
    report = experiment.remote()
    dest = ROOT / 'experiments' / 'v2_modal_probe.json'
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(f'Saved {dest}; target_met={report["target_met"]}')
