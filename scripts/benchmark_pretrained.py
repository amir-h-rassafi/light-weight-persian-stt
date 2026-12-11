"""Compare compact streaming Zipformer and offline Whisper on cached public clips."""

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from persian_stt.data import decode_audio_16k
from persian_stt.evaluation import add_gaussian_noise_snr, compute_code_switch_metrics, compute_wer_cer


def load_zipformer(root: Path):
    import sherpa_onnx

    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(root / 'tokens.txt'), encoder=str(root / 'streaming/encoder.int4.onnx'),
        decoder=str(root / 'decoder.int8.onnx'), joiner=str(root / 'joiner.int8.onnx'),
        num_threads=4, decoding_method='modified_beam_search', max_active_paths=4,
    )

    def decode(wav):
        stream = recognizer.create_stream()
        for packet in wav.split(640):
            stream.accept_waveform(16000, packet.numpy())
            while recognizer.is_ready(stream):
                recognizer.decode_stream(stream)
        stream.accept_waveform(16000, np.zeros(8000, np.float32))
        stream.input_finished()
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        return recognizer.get_result(stream).strip()

    return lambda wavs: [decode(wav) for wav in wavs]


def load_whisper(root: Path):
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(root, local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        root, dtype=torch.float16, local_files_only=True,
    ).cuda().eval()

    @torch.inference_mode()
    def decode(wavs):
        inputs = processor.feature_extractor(
            [wav.numpy() for wav in wavs], sampling_rate=16000, return_tensors='pt',
            return_attention_mask=True,
        )
        predicted = model.generate(
            inputs.input_features.to('cuda', torch.float16),
            attention_mask=inputs.attention_mask.cuda(), language='fa', task='transcribe',
            num_beams=1, max_new_tokens=224,
        )
        return [text.strip() for text in processor.batch_decode(predicted, skip_special_tokens=True)]

    return decode


def load_deepmine(root: Path):
    """Read the Persian ASR partition, joining transcripts by recording path."""
    transcript = root / 'infos/lists/trans_FAR_ASR.lst'
    rows = []
    with transcript.open(encoding='utf-8-sig') as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            name, sep, rest = line.rstrip('\r\n').partition('\t')
            text = rest.split('\t', 1)[0].strip()
            if not sep or not text or not re.fullmatch(r'R\d+/S\d+/P\d+', name):
                raise ValueError(f'Invalid DeepMine transcript row {lineno}')
            path = root / 'wav' / f'{name}.wav'
            if path.is_file():
                rows.append({'id': name, 'text': text, 'wav_16k': decode_audio_16k(path)})
    return rows


def evaluate(decode, clips, *, batch_size, noisy=False, code_switch=False):
    refs, hyps = [], []
    duration = 0.0
    started = time.monotonic()
    for start in range(0, len(clips), batch_size):
        wavs = []
        for i, clip in enumerate(clips[start:start + batch_size], start):
            wav = clip['wav_16k']
            duration += wav.numel() / 16000
            wavs.append(add_gaussian_noise_snr(wav, 10, seed=i) if noisy else wav)
            refs.append(clip['text'])
        hyps.extend(decode(wavs))
        if len(hyps) < len(clips) and len(hyps) % 24 < batch_size:
            print(f'  scored {len(hyps)}/{len(clips)} clips', flush=True)
    if not refs:
        raise ValueError('No audio in benchmark input')
    result = {
        **compute_wer_cer(refs, hyps), 'clips': len(refs),
        'empty': sum(not text for text in hyps), 'rtf': round((time.monotonic() - started) / duration, 4),
    }
    if code_switch:
        result.update(compute_code_switch_metrics(refs, hyps))
    if all('channel_id' in clip for clip in clips):
        groups = defaultdict(list)
        for clip, ref, hyp in zip(clips, refs, hyps, strict=True):
            groups[clip['channel_id']].append((ref, hyp))
        result['by_channel'] = {}
        for channel, pairs in sorted(groups.items()):
            channel_refs, channel_hyps = zip(*pairs, strict=True)
            result['by_channel'][channel] = {
                'clips': len(pairs), **compute_wer_cer(channel_refs, channel_hyps),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('zipformer', 'whisper'), required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--fleurs', type=Path)
    parser.add_argument('--perle', type=Path)
    parser.add_argument('--farsi-asr', type=Path)
    parser.add_argument('--deepmine', type=Path, help='Local DeepMine directory with infos/ and wav/')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=1)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    torch.set_num_threads(4)
    sources = [
        ('fleurs_clean', args.fleurs, False, False),
        ('fleurs_gaussian_10db', args.fleurs, True, False),
        ('perle_code_switch', args.perle, False, True),
        ('farsi_asr_youtube', args.farsi_asr, False, False),
        ('deepmine_fa_asr', args.deepmine, False, False),
    ]
    if not any(path for _, path, _, _ in sources):
        parser.error('provide at least one dataset')
    decoder = load_zipformer(args.model_dir) if args.mode == 'zipformer' else load_whisper(args.model_dir)
    report = {'mode': args.mode, 'batch_size': args.batch_size, 'samples': {}}
    cached = {}
    for label, path, noisy, cs in sources:
        if path is None:
            continue
        if path not in cached:
            cached[path] = (load_deepmine(path) if label == 'deepmine_fa_asr'
                            else torch.load(path, weights_only=True))
        clips = cached[path]
        if not clips:
            raise ValueError(f'No audio clips in {path}')
        if not report['samples']:
            decoder([clips[0]['wav_16k']])  # Warm the runtime before scoring.
        report['samples'][label] = [c['id'] for c in clips]
        report[label] = evaluate(decoder, clips, batch_size=args.batch_size, noisy=noisy, code_switch=cs)
        args.out.write_text(json.dumps(report, indent=2) + '\n')
        print(label, report[label], flush=True)



if __name__ == '__main__':
    main()
