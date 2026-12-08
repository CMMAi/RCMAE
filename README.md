# RCMAE: Self-Supervised Graph Pretraining for Label-Efficient Structural Analysis in Automated Reinforced Concrete Frame Design

[![Paper](https://img.shields.io/badge/Paper-CMES%202026-blue)](https://doi.org/10.32604/cmes.2026.092405)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

_Authors: I-Hsiang Chang, Kuang-Yao Li, Wei-Tze Chang, Yin-Nan Huang, Chuin-Shan Chen_

Official code of the paper **"Self-Supervised Graph Pretraining for Label-Efficient Structural
Analysis in Automated Reinforced Concrete Frame Design"**, _Computer Modeling in Engineering &
Sciences_ (2026), [doi:10.32604/cmes.2026.092405](https://doi.org/10.32604/cmes.2026.092405)
(open access).

Automated and generative design workflows require repeated structural analyses across large numbers of
candidate designs. In practice, each analysis task is often supported by a separate supervised surrogate
model whose training requires a large labeled dataset. This study introduces the Reinforced Concrete Masked
Autoencoder (RCMAE), a self-supervised graph-attention encoder pretrained by masked node reconstruction on
50,000 unlabeled mid-rise reinforced concrete (RC) moment-resisting frames. The pretrained encoder is
subsequently fine-tuned with lightweight task-specific heads for linear static analysis, nonlinear static
(pushover) analysis, natural period prediction, and nonlinear dynamic response prediction. Labels for the
downstream tasks are generated with the open-source finite element platform OpenSees.

Keywords: self-supervised learning, masked graph autoencoder, graph neural network, reinforced concrete
frame, transfer learning, structural analysis surrogate, design automation

![workflow](figures/method_workflow.png)

## Repository layout

| Path | Content |
|---|---|
| `DataGeneration/` | Design-space sampling, OpenSees model generation, static / pushover / modal analyses, conversion of a frame to a graph (`structure2graph_*.py`) |
| `Models/` | Graph-attention encoder, masked graph autoencoder (`GraphAutoEncoder`), decoder, losses |
| `Utils/` | Dataset loading, normalization, feature layout, training helpers, plotting |
| `train.py` | Pretraining of RCMAE (masked node reconstruction) |
| `train_dgi.py` | Deep Graph Infomax baseline (same encoder, data, split and schedule as `train.py`) |
| `run_d0.py`, `d0/` | Downstream fine-tuning and evaluation: linear static, nonlinear static, natural period |
| `run_dyn.py` | Downstream fine-tuning and evaluation: nonlinear dynamic response (story displacement histories) |
| `splits/` | Fixed frame-id splits (train pool / validation / test) of every downstream task |
| `tools/` | Downstream data building (corrected graphs, inverted-triangle static labels, dynamic data, period labels, splits, packaging), job-list generators, evaluation-only and probe tools (see [Data generation](#data-generation)) |
| `jobs/` | Slurm scripts and job lists of every pretraining and downstream run: configuration, split, training size, learning rates and seeds per line (`jobs/README.md`) |
| `labels/` | Natural-period labels (Tx / Ty / Ttheta by effective modal mass) and static label checks |
| `weights/M99_latent128/` | Pretrained main encoder (masking ratio 99 %, latent dimension 128, hidden size 96) |
| `Data/` | Sample frames of the four downstream tasks (see [Data](#data)) |
| `tests/` | Unit and integration tests (`pytest`) |
| `tests/fixtures/legacy_data/` | Graphs built with an earlier version of the graph conversion; used only as test fixtures, not for training or evaluation |

## Pretraining

The encoder is pretrained by masked node reconstruction: a fraction of the nodes (the masking ratio) is
masked, and the decoder reconstructs their member attributes from the visible part of the frame.

![pretraining](figures/pretrain_workflow.png)

```
python train.py --data_root <graph root> --dataset_name full --other_datasets full_2 --data_num 50000 \
    --masking fixed --mask_rate 0.99 --gnn_hidden_dim 96 --latent_dim 128 --head_num 4 \
    --decoder_hidden_dim 96 --_decoder_head_num 4 --batch_size 16 --epoch_num 300
```

The main encoder was trained with `jobs/fixC_high_mask.sh` (`MASK_RATE=0.99`, `TAG=M99`); the masking sweep
10-90 % with `jobs/pretrain_fix_masking_sweep_corrected.sh`, the latent sweep with `jobs/fixC_P2.sh` and the DGI
baseline with `jobs/fixC_DGI.sh`.
The arguments of the main encoder are stored in `weights/M99_latent128/training_args.json`. The folder also
holds the normalization constants (`norm_dict.json`), the loss history (`loss.json`, `lossCurve.png`) and
the training log (`record.log`).

## Downstream tasks

Every downstream number is produced with the fixed splits in `splits/`. Hyperparameters are chosen on the
validation set; the test set is predicted once, after training, with the weights of the epoch of lowest
validation loss.

### Linear and nonlinear static analysis

![static](figures/ds_static_workflow.png)

```
python run_d0.py --task static_linear    --static_labels tri --variant corrected \
    --encoder weights/M99_latent128 --config M99 --split 0 --n_train 100 --seeds 0 1 2 3 4 --lrs 0.003
python run_d0.py --task static_nonlinear --static_labels tri --variant corrected \
    --encoder weights/M99_latent128 --config M99 --split 0 --n_train 100 --seeds 0 1 2 3 4 --lrs 0.003
```

### Natural period prediction

![natural period](figures/ds_natural_period_workflow.png)

```
python run_d0.py --task natural_period --variant corrected \
    --encoder weights/M99_latent128 --config M99 --split 0 --n_train 100 --seeds 0 1 2 3 4 --lrs 0.003
```

### Nonlinear dynamic response prediction

![dynamic](figures/ds_graphlstm_workflow.png)

```
python run_dyn.py --data_root <dynamic data root> --split splits/dynamic/split0.json \
    --encoder weights/M99_latent128 --config M99 --n_train 100 --lrs 0.001 --seeds 0,1,2 --out results_dyn
```

Use `--encoder none --config scratch` to train the same architecture from scratch.
The data roots of `run_d0.py` are set with `--corrected_root` (or the environment variable
`D0_CORRECTED_ROOT`); `run_d0.py --help` lists all options.

## Results

Overall test R² against the masking ratio (scratch and DGI for comparison):

| Linear static | Nonlinear static |
|---|---|
| ![](figures/fig_masking_overall_lsa_c.png) | ![](figures/fig_masking_overall_nsa_c.png) |
| **Natural period** | **Nonlinear dynamic** |
| ![](figures/fig_masking_overall_np_c.png) | ![](figures/fig_masking_overall_dyn_c.png) |

Test R² against the number of labeled training frames:

| Linear static | Nonlinear static |
|---|---|
| ![](figures/fig_data_efficiency_lsa_c.png) | ![](figures/fig_data_efficiency_nsa_c.png) |
| **Natural period** | **Nonlinear dynamic** |
| ![](figures/fig_data_efficiency_np_c.png) | ![](figures/fig_graphlstm_efficiency_peak_c.png) |

## Data generation

1. **Frames and analyses** (`DataGeneration/`): `main*.py` sample a frame from the design space, write the
   structure, section and ETABS (`.e2k`) files, build the OpenSees model and run the analyses (`main_no_PH.py`:
   modal, without plastic hinges; `main_static.py`: static analyses through `OpenSees_static_ana.py`, with the
   displacement-controlled pushover in `OpenSees_pushover.py`; `main.py` and its parallel version
   `main_multithread.py`: frames with plastic hinges, modal and nonlinear dynamic analyses). The output folder (`tar_dir`), the ground-motion folder (`ground_motion_dir`) and the
   number of frames are set at the top of each `main*.py`. **`main*.py` delete and recreate `tar_dir` when they
   start.** The ground-motion records are not part of this repository.
2. **Graphs** (`DataGeneration/structure2graph_*.py`): convert an analysed frame folder into a PyTorch
   Geometric graph (73 node features, 11 edge features; pretraining / modal and static versions).
3. **Downstream packages** (`tools/`):

| Script | Output |
|---|---|
| `tools/transposed_lookup/regenerate.py` | Graphs with the exact member lookup (corrected graphs) from the raw frames, with checks against the earlier graphs (`old_621b6a0/` holds the earlier converter used for the checks) |
| `tools/d0_build_static_tri.py` | Linear / nonlinear static data with the inverted-triangle lateral load |
| `tools/d0_build_dynamic.py` | Nonlinear dynamic data (graph, story displacement histories, ground motion) |
| `tools/d0_make_period_labels.py` | `labels/natural_period_TxTyTtheta.csv` (Tx / Ty / Ttheta by effective modal mass) |
| `tools/d0_scan_pools.py`, `tools/d0_make_splits.py`, `tools/d0_make_holdout_splits.py`, `tools/d0_make_dynamic_split.py` | Pool manifests and the split files in `splits/` |
| `tools/d0_package_data.py` | Packages the downstream data roots read by `run_d0.py` |

Data paths in the scripts and job scripts are placeholders (`/path/to/...`); set them to the local data folders
before running (most scripts take them as command-line options or environment variables).

## Data

`Data/` holds 50 test frames (split 0) of each downstream task, so that the data format can be inspected
and the scripts can be tried. Each frame is one PyTorch Geometric graph (`.pt`) with the node features
and the analysis results of that frame.

| Folder | Task | Frames |
|---|---|---|
| `Data/d0_downstream/corrected/full_modal_no_PH`, `.../full_natural_period_test_no_PH` | Natural period | 50 |
| `Data/d0_downstream_static_tri/corrected/full_static_1_tri` | Linear static | 50 |
| `Data/d0_downstream_static_tri/corrected/full_ph_2_static_tri` | Nonlinear static | 50 |
| `Data/d0_dynamic/RC_fixed_100DBE_dynamic` | Nonlinear dynamic | 50 |

The split files reference the complete datasets, so the full evaluation needs the complete data.
The complete pretraining and downstream datasets are available from the corresponding authors upon
reasonable request.

## Tests

```
pytest
```

## Citation

If you use this code, the pretrained encoder or the data, please cite:

```bibtex
@article{chang2026rcmae,
  author  = {Chang, I-Hsiang and Li, Kuang-Yao and Chang, Wei-Tze and Huang, Yin-Nan and Chen, Chuin-Shan},
  title   = {Self-Supervised Graph Pretraining for Label-Efficient Structural Analysis in Automated Reinforced Concrete Frame Design},
  journal = {Computer Modeling in Engineering \& Sciences},
  year    = {2026},
  doi     = {10.32604/cmes.2026.092405},
  url     = {https://doi.org/10.32604/cmes.2026.092405}
}
```

The article is published online first; volume, issue and pages will be added when they are assigned.

## License

This repository is released under the MIT License (see `LICENSE`).
