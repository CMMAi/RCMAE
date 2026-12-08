# Slurm job scripts

All scripts run from the repository root on the HPC (`#SBATCH --chdir=.`), use the `myenv3.10`
conda environment and read the pretraining frames read-only from
`/path/to/datasets/graph_representation` (`full` + `full_2`, 50,000 frames).

- `sbatch_pre.sh` / `sbatch_post.sh` in the scripts are site commands of the cluster the runs were made on;
  on another cluster delete those lines (without them the scripts run unchanged).
- `$R` is the folder that holds the code and the pretraining run folders on the cluster. The encoder
  paths in the job lists (`$R/RCMAE_<name>/results/pretrain_*/<config>/full/*`) are the run folders the
  encoders were trained in; only the main encoder M99 is released (`weights/M99_latent128`), the other
  encoders are available from the corresponding authors.
- Every list in `jobs/d0_lists/` and `jobs/dyn_lists/` starts with comment lines that say what it runs and
  how it was submitted; the file prefix (`d3_`, `e7c_`, `e7lr_`, `e9split_`, ...) names the experiment
  group and `D0_OUT` in its submit line names the results folder of the group.

| Script | What it does |
|---|---|
| `pretrain_fix_masking_sweep.sh` | Masking-ratio sweep of the fixed pretraining (below) |
| `pretrain_fix_masking_sweep_corrected.sh` | The same masking-ratio sweep (0.1-0.9) on the corrected graphs -> `results/pretrain_fix_corr/M10` ... `M90` |
| `fixC_high_mask.sh` | Masking ratios 0.95 / 0.99 (M95, M99; M99 = main encoder, `weights/M99_latent128`) on the corrected graphs, same settings as the corrected masking sweep: `sbatch --export=ALL,MASK_RATE=0.99,TAG=M99 jobs/fixC_high_mask.sh` -> `results/pretrain_fix_corr/<TAG>` |
| `fix_P1b.sh` | P1b (capacity features dropped, rebar ratios added; node 49 / edge 7) with the fixed pretraining, mask 0.7, latent 128 -> `results/pretrain_fix_p1b/` |
| `fixC_P2.sh` | P2 latent-dimension sweep (latent 16 / 32 / 64, hidden 96) at the selected mask rate: `LATENT=16 MASK_RATE=<m*> sbatch jobs/fixC_P2.sh` |
| `fixC_DGI.sh` | Deep Graph Infomax baseline (`train_dgi.py`), same data, encoder and schedule as the masked pretraining |
| `fixC_M30_cont.sh`, `fixC_M30_cont_to.sh` | Continued pretraining of fixC_M30 from its checkpoint (600, then 1000 / 1500 / 1900 epochs) |
| `fixC_M30_datanum.sh`, `fixC_M30_100k.sh` | Pretraining-data scaling: 5,000 / 15,000 frames (same number of optimiser steps) and 100,000 frames |
| `fixC_P3.sh` | P3 plain graph-autoencoder baseline: fixed code, `--mask_rate 0.0` (no masking, all nodes reconstructed), corrected graphs -> `results/pretrain_fix_corr/P3` |
| `fixC_P4a.sh` / `fixC_P4b.sh` / `fixC_P4c.sh` | P4 OOD hold-out pretraining, corrected graphs, fixed code, latent 128: `--holdout story13` (13 stories) / `xbay5` (5 X bays) / `xspan1000` (X span 1000 cm) drops those frames before normalisation and the split (`Utils/holdout.py`) -> `results/pretrain_fix_corr/P4a`, `P4b`, `P4c`. `MASK_RATE` defaults to 0.7 as a placeholder: set it to m* chosen on downstream validation (`MASK_RATE=<m*> sbatch jobs/fixC_P4a.sh`); `fixC_P4.sh` is the same with the hold-out, tag and mask rate as variables |
| `d0_downstream.sh`, `d0_eval_ood15f.sh`, `d0_eval_ood15f_static.sh`, `d0_ridge_probe.sh`, `d0_ridge_probe_tri.sh` | Downstream runs of the static and period tasks, 15-story OOD evaluation, ridge probes (sections below) |
| `dyn_downstream.sh` | Downstream runs of the dynamic task (`run_dyn.py`), one line of a `jobs/dyn_lists/` list per array task |
| `static_tri_hpc.sh` | Inverted-triangle static labels with OpenSees (`tools/produce_tri.py`) |
| `mem_monitor.sh` | Node memory logger sourced by the pretraining scripts |

## `pretrain_fix_masking_sweep.sh`

- Slurm job array `--array=0-6%4`, job name `fix_M`, partition `v100-32g`, 1 GPU, 4 tasks, 1 day
  per task. At most 4 array tasks run at the same time, so 3 V100s stay free for other work.
- The array index picks the mask rate from `(0.1 0.3 0.5 0.6 0.7 0.8 0.9)`; each rate writes to its
  own folder `results/pretrain_fix/M10`, `M30`, ..., `M90`; `train.py` creates a new run folder
  `<ckpt_dir>/full/<time>__pid<pid>` inside it atomically and never reuses an existing one.
- Everything else follows the paper setting: `--masking fixed`, latent 128, hidden 96 (encoder and
  decoder), 2 GAT layers each, 4 heads, batch 16, lr 1e-3, 300 epochs, 70/20/10 split, noise rate
  0.1, MSE loss, `--post_analysis True`.
- Logs: `cout_fix_M_<jobid>_<index>.txt` / `cerr_fix_M_<jobid>_<index>.txt`. The first lines give the
  mask rate, the output folder and the git commit from `SOURCE_COMMIT.txt` (written when the code is
  copied to the HPC).
- Submit with `sbatch jobs/pretrain_fix_masking_sweep.sh`; a single rate can be rerun with
  `sbatch --array=4 jobs/pretrain_fix_masking_sweep.sh` (index 4 = 0.7).

The latent-dimension sweep (`fixC_P2.sh`) uses the masking ratio selected on the downstream validation sets.

## D0 downstream runs (`d0_downstream.sh`)

1. Data (once): unpack `d0_downstream.tar` (built by `tools/d0_package_data.py`) into
   `/path/to/datasets/` and check it:
   `cd .../d0_downstream && sha256sum -c --quiet MANIFEST.sha256`.
   The job reads `original/`, `corrected/`, `p1b_rebar/` from there (`D0_DATA` overrides the location).
2. Code: copy the repository (with `splits/` and `labels/`) and write `SOURCE_COMMIT.txt`
   (the run records store it). Shell scripts must have LF line endings on the HPC.
3. A job list has one run group per line:
   `task variant config encoder labels split n_train lrs seeds`
   (`encoder` = run folder, a glob whose last match is used, or `none` for scratch; `$R` is
   `/path/to/project`; lists and seeds comma-separated).
4. Submit, e.g. the period acceptance list (7 lines):
   `sbatch --array=0-6%3 --export=ALL,D0_LIST=jobs/d0_lists/period_accept.txt jobs/d0_downstream.sh`
   and the learning-rate search (6 lines x 3 lr x 5 seeds):
   `sbatch --array=0-5%3 --export=ALL,D0_LIST=jobs/d0_lists/period_lr_search.txt jobs/d0_downstream.sh`
5. Results: `results_d0/<task>/<labels>/<variant>/<config>/split<k>_seed<s>_n<n>_lr<lr>.json` plus the
   e* weights (`.pt`). Finished runs are skipped, so a failed array task can be resubmitted as is.

Input variants (the scratch line must use the same variant as the encoder it is compared with):

| variant | inputs | encoder |
|---|---|---|
| `original` | original graphs, 73 / 11 columns | encoders pretrained on the original graphs (e.g. `pretrain_fix/M70`) |
| `corrected` | corrected graphs (capacity columns re-generated), 73 / 11 | encoders from `pretrain_fix_corr/` |
| `p1b` | capacity columns dropped, reinforcement ratios appended, 49 / 7 | P1b encoders (`leg_P1b`); `run_d0.py` refuses a mismatch |

Direct call without Slurm (same arguments):
`python run_d0.py --task natural_period --variant p1b --encoder <run_dir|none> --config <name> --labels TxTyTtheta --split 0 --n_train 100 --seeds 0 1 2 3 4 --lrs 0.01`

Static tasks use the same job script (the labels column is ignored for them):
- acceptance and timing: `sbatch --array=0-7%3 --export=ALL,D0_LIST=jobs/d0_lists/static_timing.txt jobs/d0_downstream.sh`
- learning-rate search per variant (6 lines each, one lr per line):
  `jobs/d0_lists/{linear,nonlinear}_lr_search_{original,corrected,p1b}.txt`
- further lists: `python tools/d0_make_joblist.py --task ... --variant ... --config name=encoder ... --splits ... --n_train ... --lrs ... [--lr_per_line] --out jobs/d0_lists/<name>.txt`
- tables after the runs: `python tools/d0_summarize.py --root results_d0` (results.csv, selection.json,
  summary.csv / .md, paired.csv). Commit `selection.json` before looking at the test tables.

## 15-story OOD test of the period runs (`d0/ood15f.py`, evaluation only)

204 frames with 15 stories (pools and pretraining: 11-14), ids `<folder>/<modelN>`, data at
`/path/to/datasets/d0_ood_15F` (`D0_OOD15F_ROOT`; local copy
`/path/to/d0_data/ood_15F`). Never used for training, validation, lr or model
selection; inputs use the run's training constants (not clipped; the out-of-range fraction is recorded);
targets from the no-PH label table (checked against graph y: PH table 1e-4, no-PH table 1e-3).
- Existing runs, no retraining (run_d0 saves the selected epoch as `<record>.pt`):
  `sbatch --array=0-5%3 --export=ALL,D0_LIST=jobs/d0_lists/period_ood15f_eval.txt jobs/d0_eval_ood15f.sh`
  -> `results_d0_ood15f/<record path>.json` (records are not modified; the in-distribution test is re-predicted
  from the checkpoint as a check, `id_test_check`).
- New runs: add `--ood15f true` as the 10th field of a `d0_downstream.sh` line (or to `run_d0.py`); the record
  gains `ood15f` (provenance, out-of-range inputs) and `test_ood15f` (same metrics as `test`).
- Tables: `python tools/d0_summarize.py --root results_d0 --ood15f --ood15f_eval_root results_d0_ood15f`
  (main tables unchanged; extra `ood15f_results.csv`, `ood15f_summary.csv / .md` at the lr selected on validation).

## Ridge probe of frozen encoders (`d0_ridge_probe.sh`, `tools/d0_ridge_probe.py`)

The SGD linear probe (`run_d0.py --freeze_encoder true --hidden_dims 0`) depends on the scale of the
features and its head also receives the building topology. The ridge probe is the scale-free,
deterministic control: features (and targets) are standardised with the training frames' statistics,
closed-form ridge with an unpenalised intercept is fitted for a log grid of alpha (1e-6 ... 1e4), alpha is
chosen on the validation set only (period: validation macro R2; static: one alpha per target group),
and the test set is predicted once. Data, splits, labels, variants and encoder input normalisation are
the D0 code paths; the random-encoder baseline uses run_d0's scratch rule (input constants fitted on the
run's training frames) with 5 seeds.

- Feature sets, period (one row per frame): `topo` (span numbers x / y and floors = node columns 0-2),
  `topo6` (the 6 columns the D0 head receives), `latent` (mean-pooled node embeddings), `latent_topo`,
  `latent_topo6`. Static (one row per node, valid cells only): `pos_load` (node columns 0-5 + the 2 loads,
  no latent) and `latent_pos_load`. Topology-only sets are evaluated once per variant (config `topology`).
- Label efficiency: every encoder x feature set for n_train in {10, 25, 50, 100, 200, 400, 700} (period),
  {10, 25, 50, 100, 200, 400} (linear), {10, 25, 50, 100, 200, 350} (nonlinear), splits 0-2.
- Submit: `sbatch --array=0 jobs/d0_ridge_probe.sh` (period), `sbatch --array=1-2 jobs/d0_ridge_probe.sh`
  (static linear / nonlinear). Encoders: `$R/paper_encoders/mask{10..90}` (original),
  `$R/RCMAE_bugfix/results/pretrain_fix/M*/full/*` (original), `$R/RCMAE_bugfix_corr/results/pretrain_fix_corr/M*/full/*`
  (corrected), `$R/RCMAE_fix_corr/results/pretrain_leg/leg_*_corr/full/*` (corrected, config `legC_<name>`),
  `$R/RCMAE_fix_p1b/results/pretrain_leg/leg_P1b/full/*` (p1b). Missing encoders are skipped; resubmitting
  adds only the missing rows (encoder features are cached in `results_d0_probe/cache/`).
- Outputs: `results_d0_probe/<task>/probe.csv` (one row per config x variant x feature set x split x n_train
  x seed: chosen alpha, validation / test macro R2, per-target R2, degenerate / non-degenerate subsets,
  latent std and effective rank), `summary.md`, `probe_<task>.png`. Rebuild the table and figure with
  `python tools/d0_ridge_probe_summary.py --task <task> --out_root results_d0_probe`.
- Direct call: `python tools/d0_ridge_probe.py --task natural_period --encoder fix_M70=original='<run_dir or glob>' ...`
  (`NAME=VARIANT=PATH`; `--limit_eval k --splits 0 --n_train 10` for a smoke test).

## Static runs with the inverted-triangle labels (`--static_labels tri`)

Data: `d0_downstream_static_tri.tar` (`tools/d0_package_data.py --static_labels tri`), unpacked in
`/path/to/datasets/d0_downstream_static_tri/` (pools `static_*_tri` and the
15-story sets). Every job line carries `--static_labels tri` (10th field) and the job must point
`D0_DATA` at the tri package:
- lr search (same configs, n_train 50, lr 3e-4 / 1e-3 / 3e-3, 5 seeds as the v1 lists):
  `sbatch --array=0-5%3 --export=ALL,D0_DATA=/path/to/datasets/d0_downstream_static_tri,D0_LIST=jobs/d0_lists/linear_lr_search_original_tri.txt jobs/d0_downstream.sh`
  and likewise `{linear,nonlinear}_lr_search_{original,corrected,p1b}_tri.txt`.
- records: `results_d0/<task>/static_tri/<variant>/<config>/...`, record fields `labels =
  static_15_columns_tri`, `static_labels`, `pool` (v1 records unchanged).
- 15-story static OOD test from the saved checkpoints (evaluation only):
  `sbatch --array=0-5%3 --export=ALL,D0_LIST=jobs/d0_lists/static_tri_ood15f_eval.txt jobs/d0_eval_ood15f_static.sh`
  (or `--ood15f true` on a run_d0 line).
