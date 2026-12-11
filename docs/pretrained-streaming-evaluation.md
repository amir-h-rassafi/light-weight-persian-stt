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
