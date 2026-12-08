# D0 split files

Fixed frame-id splits for the three downstream tasks (D0 protocol). Every downstream number is produced
from these files; the test sets are used only once, after training, at the epoch chosen on
validation.

## Pools

A frame id is the OpenSees raw folder name `modelN`; it is unique inside a task pool.
Graph file = `<graph_root>/<subfolder>/<id>/<graph_file>`, where `graph_root` is the original
graph root (`/path/to/graphs`), the corrected graph root
(`corrected_graphs/`) or their HPC copies (same layout). `pool.json` records the subfolder of
every id plus node / edge counts, spans (`bx`, `by`), stories (`st`), sha256 of the original and
corrected graph files and of the P1b sidecar.

| Task | Subfolders | Frames | Stories 11/12/13/14 | Sidecar pool (P1b) |
|---|---|---|---|---|
| `natural_period` | `full_modal_no_PH` (900) + `full_natural_period_test_no_PH` (100) | 1,000 | 246/260/240/254 | `full_modal_no_PH` |
| `static_linear` | `full_1_static` | 1,000 | 249/246/260/245 | `full_static_1` |
| `static_nonlinear` | `full_ph_2_static` | 500 | 113/135/130/122 | `full_ph_2_static` |

Not used (copies or subsets of the pools above): `full_modal_no_PH_full` (union of the two period
subfolders, identical content), `full_test_natural_period`, `full_test_1_static`,
`full_test_ph_2_static`, `full_test_ph_3_static`, `full_ph_2_new_static`.

`tools/d0_scan_pools.py` wrote the manifests and found no problem: every corrected graph has the
same nodes, edge_index and y as the original; every P1b sidecar belongs to its frame and has the
same edge order.

## Split files

`<task>/split_{0,1,2}.json`, written by `tools/d0_make_splits.py` (seed 20260929):

| Task | test | val | train_pool |
|---|---|---|---|
| `natural_period` | 200 | 100 | 700 |
| `static_linear` | 200 | 100 | 700 |
| `static_nonlinear` | 100 | 50 | 350 |

- The three test sets of a task are pairwise disjoint.
- Stratified by story count (`st`): test, val and every prefix of train_pool keep the pool's story mix.
- `train_pool` is ordered: the run with n training frames uses `train_pool[:n]`, so smaller
  training sets are nested in larger ones and val / test are the same for every n.
- `sha256` is computed over the three lists (`d0.splits.lists_sha256`); `d0.splits.load_split`
  refuses a file whose lists do not match it or overlap.
- `python tools/d0_make_splits.py --check` regenerates the lists and compares them with the files.

| File | sha256 (first 12) |
|---|---|
| natural_period/split_0 | 81d64a56ffd1 |
| natural_period/split_1 | af316954f500 |
| natural_period/split_2 | 37994ebb8c8f |
| static_linear/split_0 | 5972a59d2d91 |
| static_linear/split_1 | 5b0114a1d716 |
| static_linear/split_2 | 2002ad3a0bd5 |
| static_nonlinear/split_0 | 79a769c9f664 |
| static_nonlinear/split_1 | 0cd40984b5ac |
| static_nonlinear/split_2 | afffb3ce36b3 |

## P4 OOD hold-out splits

`<task>/geometry.json` (from the graph files, `tools/d0_make_holdout_splits.py --scan`) records per
frame: stories `st` = `grid_num[2]` = `x[:, 2]`, X / Y bays `bx` / `by` = `grid_num[0/1]`, and the X / Y
span `xspan` / `yspan` (cm) = the nonzero `x_n`/`x_p` (columns 10, 21) and `y_n`/`y_p` (32, 43) face
lengths. Every frame has one span per direction. `st` matches the e2k STORY lines (1F = base) and
`xspan` the e2k X grid spacing (checked on sample frames).

`<task>/holdout_<group>/split_{0,1,2}.json` are derived from the base split files (never modified):
test / val / train_pool = the base lists minus the held-out frames (order kept, so train_pool
prefixes stay nested), plus `ood_test` = every held-out frame of the pool. `run_d0.py --holdout
<group>` reads them and writes records with an extra `test_ood` block under
`<variant>/holdout_<group>/<config>/`; `tools/d0_summarize.py` skips those unless `--holdout <group>`.

| Group | Rule | natural_period train_pool / val / ID-test / OOD (k=0) | static_linear | static_nonlinear |
|---|---|---|---|---|
| `story13` | st == 13 | 532 / 76 / 152 / 240 | 518 / 74 / 148 / 260 | 259 / 37 / 74 / 130 |
| `xbay5` | bx == 5 | 529 / 82 / 146 / 243 | 532 / 74 / 158 / 236 | 233 / 33 / 69 / 165 |
| `xspan1000` | xspan == 1000 | 467 / 71 / 134 / 328 | 466 / 72 / 131 / 331 | 237 / 31 / 70 / 162 |

`python tools/d0_make_holdout_splits.py` prints the counts for all three splits; `--check` compares
regenerated lists with the files.

## Inverted-triangle static labels (`--static_labels tri`)

The static labels were recomputed with an inverted-triangle lateral load (level force ∝ w·h at each
diaphragm master node). Linear: no gravity, same total x_load / y_load as v1. Nonlinear: gravity
(tributary 0.10) + beam-hinge fix + displacement-controlled pushover to a roof drift θ ~ U[0.5 %, 2 %];
x_load / y_load = the actual lateral forces at the target. Same frames and designs as v1; only y and
(nonlinear) the loads changed. The v1 pools, split files and records are unchanged; `run_d0.py
--static_labels tri` (default `v1`) reads the pools below.

| Pool | Subfolder | Frames | Stories 11/12/13/14 (15) | Sidecar pool (P1b) |
|---|---|---|---|---|
| `static_linear_tri` | `full_static_1_tri` | 1,000 (all) | same as v1 | `full_static_1` (v1 sidecars, checked) |
| `static_nonlinear_tri` | `full_ph_2_static_tri` | 446 valid of 500 | see pool.json | `full_ph_2_static` (v1 sidecars, checked) |
| `static_linear_tri_ood15f` | `ood15F_static_linear_tri` | 200 (15 stories) | evaluation only | `ood15F_static_linear_tri` |
| `static_nonlinear_tri_ood15f` | `ood15F_static_nonlinear_tri` | 150 valid (15 stories) | evaluation only | `ood15F_static_nonlinear_tri` |

Valid nonlinear frames: `tools/static_tri_check_push.py` (pushover.json ok and λ finite, 0 < λ < 10,
V/W < 0.5, controlled roof displacement = target within 1e-6, other-direction drift < 5 %); the graph
set equals the valid set (`<pool>/valid.json`). The 15-story nonlinear set has ids `modelN` and
`modelN_retryR` (a retry is a NEW random frame that replaced a failed attempt, not a rerun).

Data (`tools/d0_build_static_tri.py`): corrected = the produced graphs (bug-branch converter, exact
lookup); original = the same graph with x / edge_attr / edge_index of the original (transposed) lookup,
from the v1 original graph of the frame, and for every frame (pool and 15-story) also regenerated with
`structure2graph_static` at 621b6a0 and required to be identical; y and loads equal the corrected graph.
Per frame the produced graph equals the v1 corrected graph in x / edge_attr / edge_index (same frame).

Split files `static_linear_tri/split_{0,1,2}.json`, `static_nonlinear_tri/split_{0,1,2}.json`: same rule,
seed 20260929 and story stratification (`tools/d0_make_splits.py --static_labels tri`).

| Pool | test | val | train_pool | sha256 (first 12) k = 0 / 1 / 2 |
|---|---|---|---|---|
| `static_linear_tri` | 200 | 100 | 700 | 5972a59d2d91 / 5b0114a1d716 / 2002ad3a0bd5 (= v1 lists: same frames, strata, seed) |
| `static_nonlinear_tri` | 100 | 50 | 296 | 17820625ac8b / 57505b596ed0 / eca5cd97a718 |

Hold-out files `<pool>/holdout_<group>/` and `geometry.json` as for v1 (`tools/d0_make_holdout_splits.py
--static_labels tri`); the geometry equals the v1 geometry of the same frames.

| Group | static_linear_tri train_pool / val / ID-test / OOD (k=0) | static_nonlinear_tri |
|---|---|---|
| `story13` | 518 / 74 / 148 / 260 | 222 / 38 / 75 / 111 |
| `xbay5` | 532 / 74 / 158 / 236 | 202 / 32 / 66 / 146 |
| `xspan1000` | 466 / 72 / 131 / 331 | 195 / 36 / 69 / 146 |

Checker: `tools/d0_check_static.py --static_labels tri` (summary `labels/static_tri_check_summary.json`):
every pool and 15-story set, original and corrected: the 11 dropped columns are exactly zero, the topology
mask equals y != 0 cell by cell, every aligned edge matches its source node's face, 26 stored / 15 target
columns, original and corrected share edge_index, y and loads.
