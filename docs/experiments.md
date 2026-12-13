# Experiment notes

## AmirHybrid v2

Lower word and character error rates (WER and CER) are better. Compare models on the same clips. All five runs below produced zero empty transcripts.

| Test set | Clips | WER | CER |
| --- | ---: | ---: | ---: |
| FLEURS Persian, PyTorch | 100 | 12.50% | 4.24% |
| FLEURS Persian, ONNX INT8 | 100 | 13.77% | 4.44% |
| FLEURS Persian, full filtered test | 839 | 11.83% | 3.86% |
| Common Voice 17 Persian, dev | 200 | 20.48% | 4.62% |
| DeepMine Persian sample | 293 | 13.57% | 4.26% |

The first 100 filtered FLEURS test clips form the project’s fixed benchmark. The current checkpoint misses the 7% milestone and the longer-term 5% goal. On those clips, beam search with four paths scored 12.62% WER. Greedy decoding remains the default.

[PyTorch results](../experiments/v2_modal_benchmark.json) · [ONNX](../experiments/amir_hybrid_onnx_eval.json) · [DeepMine](../experiments/amir_local_deepmine.json) · [Beam search](../experiments/v2_rescore_fleurs100.json)

## What changed across runs

| Experiment | Finding |
| --- | --- |
| Early CTC models | Both collapsed to blanks. The [49.5M streaming run](../experiments/v2_modal_local_eval.json) returned 24 empty transcripts on 24 validation clips. |
| [Rizeh v0](../experiments/v0_fleurs100.json) | The 31.6M hybrid scored 22.40% WER on FLEURS-100. Its weights initialized the wider v2 model. |
| [AmirHybrid v2](../experiments/amir_hybrid_report.json) | Six epochs lowered FLEURS-100 WER from 23.62% to 12.50%. |
| [Koochik v4](../experiments/v4_koochik_eval.json) | Increasing chunks from 160 to 560 ms lowered FLEURS-100 WER from 13.38% to 12.78%. English term recall stayed at 0% on the 560 ms code-switch test. |
| Whisper reference, 809M | One epoch of fine-tuning raised FLEURS-100 WER from 7.36% to 12.90%. |
