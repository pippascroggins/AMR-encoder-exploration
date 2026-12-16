[![LeaderBoard](https://img.shields.io/badge/DCASE-LeaderBoard-orange)](https://dcase.community/challenge2026/task-audio-moment-retrieval-from-long-audio-results)
[![Paper](https://img.shields.io/badge/Paper-DCASE-green)](https://dcase.community/documents/challenge2026/technical_reports/DCASE2026_Chunarkar_82_t6.pdf)
[![ClothoMoment](https://img.shields.io/badge/Features-Clotho--Moment-blue?logo=zenodo)](https://zenodo.org/records/20770460)
[![CASTELLA](https://img.shields.io/badge/Features-CASTELLA-blue?logo=zenodo)](https://zenodo.org/records/20772071)
[![Checkpoints](https://img.shields.io/badge/Model-Checkpoints-navy?logo=zenodo)](https://zenodo.org/records/21626882)
[![dcase2026_task6_baseline](https://img.shields.io/badge/GitHub-Baseline-black?logo=GitHub)](https://github.com/awkrail/dcase2026_task6_baseline)
[![Video_Presentation](https://img.shields.io/badge/Video-white?logo=google%20drive)](https://drive.google.com/file/d/17Kh-yZWQoHnkyK9VAxJxv0b5IYnZyDsy/view?usp=drive_link)
# Audio Moment Retrieval: Contrastive Alignment and BiMamba Encoders
Machine Listening final project- DCASE 2026 Task 6 (Audio Moment Retrieval from Long Audio) 

Team: Philippa Scroggins, Claire Hattaway

Modification implementations are based on Chunarkar et al.'s approach and employed using copy of the original repository found here: https://github.com/Snehitc/AMR-encoder-exploration.
## Chunarkar et al.'s Pipeline
![Figure](docs/AMR_pipeline.png)

### Changes to the pipeline
1. Contrastive alignment heads following the audio and text feature encoders.
2. A BiMamba temporal encoder, replacing the transformer encoder found in the AM-DETR block.

## Repository Structure
New additions are marked. The alignment folder contains related files for the contrastive alignment heads, while the BiMamba changes are reflected in the src folder, under ```src/bimamba.py``` and ```src/qd_detr_transformer.py```. Experimental runs are held in the notebooks folder.
```
├── notebooks/               ← Colab notebooks that ran every experiment
├── alignment/               ← NEW: contrastive alignment heads
│   ├── train_alignment.py    train BEATs/T5 projection heads on Clotho
│   ├── frame_check.py        
│   ├── export_aligned.py     apply the heads to the released features → BEATsAl / T5Al folders
│   ├── finetune_beats.py     not used in the report: contrastive fine-tuning of BEATs itself
│   └── heads/d512_fixT_crop_mlp.pt   the selected heads
├── feature_extraction/     ← NEW
│   ├── extract_beats.py      BEATs extraction that exactly reproduces the released features
│   └── beats_ft.py           top-k / LoRA options for finetune_beats.py
├── scripts/fetch_features.py ← NEW: fetch released features
├── src/                    ← AM-DETR training/eval code
│   ├── bimamba.py            NEW: bidirectional Mamba encoder
│   └── standalone_eval/      official task metric code
├── config.yml                       CASTELLA fine-tuning (Transformer)
├── config_pretraining.yml           Clotho-Moment pretraining (Transformer)
├── config_bimamba.yml               NEW: CASTELLA fine-tuning (BiMamba)
├── config_pretraining_bimamba.yml   NEW: Clotho-Moment pretraining (BiMamba)
├── data/                 
├── docs/feature_recipe.md            NEW: the verified BEATs/T5 extraction recipe and its evidence
└── features/, results_pretraining/   empty; filled at runtime
```

## Changes in ```src/```
| File | Change |
| :-: | :-: |
| ```src/bimamba.py``` | BiMamba Encoder implementation imported for full AM-DETR block. |
| ```src/qd_detr_transformer.py``` | New encoder_type option (transformer | bimamba). |
| ```config_bimamba.yml``` and ```config_pretraining_bimamba.yml``` | Additional configuration keys for Mamba implementation. |

## AM-DETR experiments (A1–A4)
| Notebook | Experiment | Notes |
| :-: | :-: | :-: |
| ```A1_run.ipynb``` | 	A1 baseline | M4 pretraining on Clotho-Moment, fine-tuning on CASTELLA × 3 seeds, and evaluation of each seed. |
| ```a2_aligned_transformer_gpu.ipynb``` | A2 | Builds the aligned features, generates configs that differ from A1 only in the input features plus a separate results_dir per seed, runs a 1-epoch smoke test, then pretrains, fine-tunes × 3, and evaluates on val/test. |
| ```A3_run.ipynb``` | A3 | Same as A1 with config_bimamba.yml (2 layers, d_state 16, concat merge). |
| ```a4_aligned_bimamba_gpu.ipynb``` | A4 | A2's inputs with A3's encoder settings pinned. STAGE (pretrain | finetune) and SEED set and run once per stage/seed. |
| ```a4_eval.ipynb``` | A4 (eval) | Scores each finished seed on val and test. |



## Dataset - _Extracted Features_
| Dataset | Link |
| :-: | :-: |
| CASTELLA | [CASTELLA dataset](https://zenodo.org/records/20772071) |
| Clotho-Moment | [Clotho-Moment dataset](https://zenodo.org/records/20770460) |
