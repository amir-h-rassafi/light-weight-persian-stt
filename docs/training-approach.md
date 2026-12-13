# Training runs

## v2

AmirHybrid starts from the 31.6M Rizeh hybrid. The encoder widens from 256 to 384 channels, with new channels initialized to zero.

- **Data** — 3,013 FLEURS Persian training clips sampled four times each, plus 27,619 Common Voice 17 Persian training clips. Both use human transcripts.
- **Training** — Six epochs of 4,560 steps each on a Modal L40S. AdamW at `1e-5` minimizes RNN-T loss plus 0.3 × CTC loss.
- **Outcome** — Mean training loss fell from 7.57 to 4.03. The run cost about $3.24.

[Training script](../modal_amir_train.py) · [Config](../configs/amir_hybrid.yaml) · [Results](experiments.md)

## v4.0-koochik-hybrid

Koochik 0.9 gained 256 English tokens. Training used 600 steps for the output heads and 1,800 for the encoder and decoder. The mix included Common Voice, FLEURS, Persian Speech, Perle and spliced bilingual clips. Estimated cost was $0.56.

[Training script](../modal_koochik_train.py) · [Report](../experiments/v4_koochik_modal_report.json)

## v0-rizeh-cv17

The first release used 34,008 Common Voice 17 Persian clips (35.3 hours), with separate speakers for development and testing.

[Release](https://github.com/amir-h-rassafi/light-weight-persian-stt/releases/tag/v0) · [Report](../experiments/v3_rizeh_cv17_report.json)
