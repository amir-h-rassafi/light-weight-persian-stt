# Pretrained streaming evaluation

The acceptance targets are **under 5% normalized WER**, **750 ms p95**, and **2 s p99**. Keep the existing 60 MB model budget as the working limit. For live captioning, measure the time from the end of a spoken word to its stable display in the client. Measure endpoint-to-final time separately. Inference throughput and time from file start to first text do not measure either of these delays.

## Local baseline

[Shenava Rizeh v1.6](https://huggingface.co/Reza2kn/Shenava-Rizeh-v1.6-sherpa-onnx) is a Persian–English Zipformer2 RNN-T with a 320 ms streaming export. The tested package uses the INT4 encoder, INT8 decoder and joiner, and tokens, totaling **43.8 MB**. It ran in sherpa-onnx 2.0.4 on a Ryzen 7 8845HS CPU with four threads, beam 4, no external language model, and 40 ms PCM packets. The model is labeled GPL-3.0-or-later by the publisher. Treat it as a benchmark candidate while release licensing is open.

| Mode | FLEURS Persian clean WER | FLEURS with Gaussian noise at 10 dB WER |
| --- | ---: | ---: |
| Offline | 10.39% | 11.87% |
| Streaming | 11.57% | 13.65% |

The sample consists of the same 24 FLEURS validation clips used in the v2 Modal probe. Exposure during pretrained model development is unknown. All 24 hypotheses were nonempty. Clean streaming CER was 2.39%. The mean real-time factor was 0.064. These figures are a screening result and can change on a larger set or another device.

In packet replay, stable tokens appeared around **496 ms p95 and 1.38 s p99** after their estimated timestamps on FLEURS. The code-switching clips measured **494 ms p95 and 691 ms p99**. This measures when each final token first appeared without later revision, using the model’s own token timestamps and including packet compute and buffer time. It gives a rough estimate of engine delay. Absolute word timing, mic capture, endpoint detection, browser rendering and network delay require a live test.

On 24 public [Perle Persian–English clips](https://huggingface.co/datasets/Perle-ai/ASR_Code_Switch), streaming WER was **30.92%** and exact Latin English-term recall was **0%**. Spot checks found the model often wrote spoken English terms in Persian script, such as `feature` as `فیچر`. A product that requires Latin technical terms needs its own output convention, examples and scoring. See the [measured results](../experiments/rizeh_v16_local_probe.json).

The publisher's [Triple Threat leaderboard](https://reza2kn-persianasr-tripplethreat.hf.space/) reports 4.72% FLEURS WER with language-model decoding and a different scoring protocol. That configuration is distinct from the compact streaming export. The publisher's [main model card](https://huggingface.co/Reza2kn/Shenava-Rizeh-v1.6) lists language models of 43 MB and larger, which would exceed 60 MB combined with the tested export.

## How to pursue sub-5% WER

1. Freeze a test set that reflects the product's real audio, with speakers and sessions excluded from training and tuning. Report clean Persian, noise, code-switching and overlapping speakers separately. Decide whether Latin spelling is mandatory for English terms before scoring. Run a small public comparison for continuity with earlier experiments.
2. Measure a pretrained streaming candidate and a strong full-context teacher with the same references. [Taraneh-WMedium and WLarge](https://github.com/areffarhadi/persian-asr#results) are MIT teacher candidates. The project's published sub-5% read-speech results use its own normalization and degrade on conversational conditions. Their score on the product test set will determine whether the teacher needs domain adaptation first.
3. If a pretrained student is close, inspect its errors and try a small domain vocabulary or adaptation on separate audio. If the gap is acoustic, start with a trained streaming encoder and use high-quality teacher transcripts mixed with verified bilingual examples. An Apache-2.0 starting point is the [32M Rizeh 0.9 source checkpoint](https://huggingface.co/Reza2kn/Shenava-Rizeh-0.9). The card reports 10.56% WER at 480 ms lookahead on its Persian test, so it also requires validation and adaptation. Keep its native frontend and encoder instead of copying incompatible weights into v2.
4. If provisional text is acceptable and a larger local or hosted model is allowed, compare a live small decoder plus endpointed correction against a single-model solution. Report both live and final WER and both latency distributions. Count dropped words as deletions, including at packet boundaries and during noise or overlap.

The next useful input is target-device audio with verbatim transcripts. Start with 30–60 minutes across several speakers and quiet and noisy sessions, and hold entire speakers or sessions out for testing. Add typical technical English words and natural overlapping turns if those are in scope for the WER target. Use representative mic distances and rooms. A 24-clip public sample cannot validate the shipping thresholds.

## Farsi ASR YouTube corpus

The [collection repository](https://github.com/srezasm/farsi-asr-dataset) links to the [published audio and manually created subtitles](https://huggingface.co/datasets/farsi-asr/farsi-asr-dataset). The public benchmark uses dataset revision `59f14ee2ffce2f9e454d80f2b6d29016dd513492` and these three YouTube archives:

- `youtube/UCBJh-s0jj7f96NejSMu2HIg_002.tar.gz`
- `youtube/UCIJv7yd0QoyhCPpWzRXY1cQ_001.tar.gz`
- `youtube/UCZrqHYP33fcDNOilYX1ollQ_002.tar.gz`

Use `scripts/sample_farsi_asr.py <archives> --out <samples.pt>` to read Persian WebVTT cues and cut the corresponding 16 kHz mono audio. The sample uses seed 42, at most six accepted cues per video, and limits cue length to 1.5–20 seconds. It has 100 clips from 28 videos and three channels. Every row retains the source archive, video, channel, and cue start. This allows independent channel and video splits before training. Channel IDs are not verified speaker labels.

The larger comparison uses the first 100 accepted FLEURS Persian test clips, the same FLEURS clips with seeded 10 dB Gaussian noise, the first 100 accepted Perle Persian–English clips, and the subtitle sample. `scripts/benchmark_pretrained.py` accepts the cached row lists with `--fleurs`, `--perle`, and `--farsi-asr`, and reports the exact sampled IDs and repository-normalized scores. Install `sherpa-onnx` for `--mode zipformer` or `transformers` for `--mode whisper`. The Whisper mode uses a local checkpoint on CUDA.

The YouTube score measures agreement with timed subtitles. Subtitle omissions, paraphrases, cut words, and model errors can all count against WER. Use this corpus to build training data after verifying subtitle alignment and holding out whole channels or videos. For a release WER claim, independently transcribe a held-out subset and exclude it from training and label filtering. Previously published models may already have seen some public clips.

| Dataset (100 clips each) | Rizeh v1.6 streaming | Taraneh-WMedium offline |
| --- | ---: | ---: |
| FLEURS Persian test sample | 8.47% | 14.68% |
| FLEURS with 10 dB Gaussian noise | 11.79% | 17.33% |
| Perle Persian–English | 29.51% | 34.95% |
| Farsi ASR YouTube subtitles | 35.27% | 29.35% |

These are normalized WER scores under the same local scorer. Taraneh-WMedium used greedy decoding with the Persian prompt. Its reported 4.16% FLEURS result used the authors’ scoring protocol and is not directly comparable. The larger model did better against this YouTube subtitle sample. The gap is concentrated in the 64 clips from a channel covering crypto and technology, where it scored **39.24%** versus **48.95%** for Rizeh. On the 33 history-channel clips, Rizeh scored **13.15%** and Taraneh **14.37%**. The remaining channel contributed only three clips. See the [comparison and sample IDs](../experiments/public_pretrained_benchmark.json).

The requested corpus is worth using for adaptation. Start by checking subtitle boundaries and word accuracy on a small hand-transcribed sample from the weaker channels. Keep the cleaned subtitle text where it matches the audio, and discard or correct bad spans. Model agreement can help prioritize manual review. The teacher’s WER varies by domain, so using its transcript as truth across the entire corpus would discard or relabel useful speech too. Preserve Persian–English examples with Latin terms in the training mix if exact Latin spelling is required. None of the four measured conditions reached the 5% target.

## Gooyesh samples

The [Gooyesh catalog](https://asr-gooyesh.com/fa/portfolio/data/) links public samples of FarsSpon and DeepMine-SPL. The [FarsSpon product page](https://asr-gooyesh.com/fa/shop/%D8%AF%D8%A7%D8%AF%DA%AF%D8%A7%D9%86-farsspon/) lists 520 training hours, five development hours and five test hours. It describes recordings of colloquial prompts and says both speakers and sentences are distinct across those splits. This makes the full FarsSpon development and test partitions promising for testing informal Persian. The public demo contains five labeled WAVs from two speaker directories, totaling 19.76 seconds. Rizeh produced 10.53% normalized WER on the demo, which is too small to estimate performance on the full corpus.

The local SampleDeepMine package contains 977 WAVs. Its Persian ASR list joins exactly to 293 mono 16 kHz recordings, totaling 44.42 minutes, with eight distinct speaker IDs in the shipped metadata. The ASR partition consists of prompted read speech. The English and fixed-phrase speaker verification partitions are separate. Use the [DeepMine paper](https://www.isca-archive.org/odyssey_2018/zeinali18b_odyssey.html) when citing the dataset.

Run `scripts/benchmark_pretrained.py --deepmine /path/to/SampleDeepMine` with the same model and output arguments as above. The benchmark reads the first transcript text field from `trans_FAR_ASR.lst`, joins it to WAV paths, and uses repository-normalized WER. Keep its per-recording output local. The [DeepMine project page](https://data.deepmine.ir/) says full access requires a license agreement. No training or redistribution terms were supplied with the local sample. Confirm the applicable terms before using either full collection for training or publishing derived weights.

On the DeepMine sample, the published Rizeh streaming export scored **7.42% WER / 2.19% CER** and Taraneh-WMedium offline scored **13.39% WER / 2.63% CER** using the same normalized references. Neither produced an empty transcript. Rizeh’s WER varied from **3.58% to 12.47%** across the eight speakers, so a single-speaker pass below 5% would overstate the result. This sample is a useful repeatable read-speech check. The full speaker- and sentence-disjoint FarsSpon test split would give a stronger check of informal Persian, subject to access and applicable terms.

## Local Rizeh adaptation pilot

The pilot uses six shards from the Farsi ASR YouTube corpus at the revision listed above. There are 4,552 prepared clips (5.07 hours) across five training channels and 100 clips from two videos of a separate channel for evaluation. All six channels are also distinct from the earlier YouTube benchmark. The publisher's Persian tokenizer and length filter kept 4,517 training clips. The dataset uses timed subtitles, so the reported WER includes errors in subtitle wording and timing. DeepMine and FarsSpon were kept out of training.

The student starts from the 59.6M pretrained [Rizeh v1.6 TZF](https://huggingface.co/Reza2kn/Shenava-Rizeh-v1.6/tree/ba40e475ebb59484ef5ffbfdd7cb030848525e34). It keeps the model's frontend and Persian token inventory. The RNN-T loss trains the student at the native chunk size, and a frozen copy of the pretrained encoder supplies a full-context feature-matching loss with weight 0.1. The publisher's recipe keeps quantization-aware training and uses BF16 on CUDA. The pilot uses one pass, a peak learning rate of `1e-5`, 20 warmup updates, and a training batch limit of 24 audio seconds. A fixed held-out clip is decoded at startup and every 25 updates as an empty-output check. This diagnostic covers one clip and does not substitute for held-out WER. No paid cloud compute was used.

### Reproduce

The commands expect a local copy of the pinned publisher `training/` directory, the TZF file, and the [streaming ONNX exporter](https://huggingface.co/Reza2kn/Shenava-Rizeh-v1.6-sherpa-onnx/tree/e0041d673d4b2e240401e222fa74a4a2dabbe1d4). Link `upstream/training/icefall` to `egs/librispeech/ASR/zipformer` in [Icefall revision `8f442c6`](https://github.com/k2-fsa/icefall/tree/8f442c69965d17184ef81b85a75fd8526577814b). Use a CUDA build of PyTorch and torchaudio that includes `torchaudio.functional.rnnt_loss`. Export also requires `onnx`, `onnxruntime` and `onnx-ir`. Use sherpa-onnx 2.0.4 for scoring. Keep upstream code, weights and subtitle data local.

The six training and development archives are `UC36Lu8eWcnhmhfYrbMdQHNQ_003`, `UC48O1qqj9F1gYGvsjGvE2DA_001`, `UCD2KvhGhZbRqX_NaDH44KLA_002`, `UCPURVs56y2GkbAgicRCE3KQ_001`, `UCaHuW_EW_7hzUIcJtBrWjdQ_001`, and `UCxDS3mVo3HST02TQquSJvVQ_001`, each with a `.tar.gz` extension.

```bash
pilot=checkpoints/rizeh-training
python scripts/prepare_rizeh_adaptation.py "$pilot"/data-shards/youtube/*.tar.gz \
  --dev-channel UC36Lu8eWcnhmhfYrbMdQHNQ --out "$pilot/data"
python scripts/train_rizeh_adaptation.py --upstream "$pilot/upstream/training" \
  --tzf "$pilot/upstream/shenava-rizeh-v1.6.tzf" --data "$pilot/data" --out "$pilot/pilot"
python scripts/export_rizeh_adaptation.py --upstream "$pilot/upstream/training" \
  --exporter "$pilot/exporter" --tzf "$pilot/pilot/model.tzf" --out "$pilot/pilot-export"
python scripts/benchmark_pretrained.py --mode zipformer --model-dir "$pilot/pilot-export" \
  --farsi-asr "$pilot/data/dev.pt" --out "$pilot/pilot-dev.json"
```

Export and score the original TZF with the same pipeline as a control. The browser demo also has a separate [speech gate and speaker-matching path](live-mic.md). The file-level benchmark scores the streaming recognizer on complete labeled clips.
