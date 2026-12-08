"""D0 downstream runner.

One invocation = one task, one input variant, one encoder (or scratch), one split, one n_train,
and a list of seeds x learning rates. Data are loaded and normalised once; finished runs (their
record file exists) are skipped, so an interrupted job can simply be resubmitted.

The test set is predicted exactly once per run, after training, with the weights of the epoch of
lowest whole-validation-set loss. Nothing about the test set is computed during training.

Examples
  # pretrained encoder, original graphs, D0 labels, split 0, 100 training frames, 5 seeds
  python run_d0.py --task natural_period --variant original --encoder <run_dir> --config fix_M70 \
      --split 0 --n_train 100 --seeds 0 1 2 3 4 --lrs 0.01
  # scratch on the P1b inputs (compare with a P1b encoder)
  python run_d0.py --task natural_period --variant p1b --encoder none --config scratch ...

  # P4 OOD hold-out: train / val without the 13-story frames, then test on the
  # in-distribution test frames and, separately, on every 13-story frame of the pool
  python run_d0.py --task natural_period --variant corrected --encoder <P4a run_dir> --config fixC_P4a \
      --holdout story13 --split 0 --n_train 100

  # 15-story OOD test set (evaluation only): after training and epoch selection on the normal
  # validation set, the selected model is also evaluated on the 204 15-story frames; the record
  # gains the blocks "ood15f" (provenance, out-of-range inputs) and "test_ood15f" (metrics)
  python run_d0.py --task natural_period --variant original --encoder <run_dir> --config fix_M70       --split 0 --n_train 100 --ood15f true [--ood15f_root <dir>]
  # (existing runs with a saved checkpoint: tools/d0_eval_ood15f.py, no retraining)

  # static labels, inverted-triangle version (default v1 = the original static labels): pools
  # static_linear_tri / static_nonlinear_tri, split files splits/<task>_tri/, records under
  # <out_root>/<task>/static_tri/...; the data roots must hold the tri package (d0_downstream_static_tri)
  python run_d0.py --task static_linear --static_labels tri --variant corrected --encoder none --config scratch \
      --split 0 --n_train 50 --lrs 0.001 [--ood15f true]
  # --ood15f true with --static_labels tri: also evaluate once on the 15-story static OOD set
  # (read from the same data roots; tools/d0_eval_ood15f_static.py does it from saved checkpoints)

  # LP-FT (Kumar et al., ICLR 2022): 200 epochs head-only on the frozen encoder at lpft_lr, then full
  # fine-tuning at the run lr with a fresh optimizer / scheduler; selection over both stages
  python run_d0.py --task natural_period --variant corrected --encoder <run_dir> --config fixC_M30 \
      --n_train 10 --epochs 2000 --lrs 0.001 --lpft_epochs 200 --lpft_lr 0.03
  # discriminative lr: encoder group at lr * 0.1, head at lr (also combinable with --lpft_epochs)
  python run_d0.py ... --config fixC_M30 --lrs 0.001 --encoder_lr_mult 0.1
  # either option appends a tag to the config name (fixC_M30_lpft200_lplr0.03, fixC_M30_elr0.1), so the
  # records live in their own config folder and the summaries never mix them with plain runs.
  # LP-FT is refused for scratch (--encoder none) and with --freeze_encoder true.

Data roots default to the environment variables D0_GRAPH_ROOT, D0_CORRECTED_ROOT, D0_REBAR_ROOT.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("OMP_NUM_THREADS", "4")

from d0 import data as D  # noqa: E402
from d0 import holdout as H  # noqa: E402
from d0 import metrics as M  # noqa: E402
from d0 import models as MD  # noqa: E402
from d0 import normalization as N  # noqa: E402
from d0 import ood15f as O15  # noqa: E402
from d0 import ood15f_static as OS15  # noqa: E402
from d0 import pools  # noqa: E402
from d0 import record as R  # noqa: E402
from d0 import splits as S  # noqa: E402
from d0 import static as ST  # noqa: E402
from d0 import trainer as T  # noqa: E402
from d0 import variants as V  # noqa: E402
from Utils.training import check_output_root, str2bool  # noqa: E402

TASK_DEFAULTS = {  # paper recipe
    "natural_period": {"lr": 1e-2, "batch_size": 16, "epochs": 200, "hidden_dims": [16], "n_train": 100,
                       "patience": 10, "min_lr": 1e-4},
    "static_linear": {"lr": 1e-3, "batch_size": 8, "epochs": 1000, "hidden_dims": [32], "n_train": 50,
                      "patience": 100, "min_lr": 1e-6},
    "static_nonlinear": {"lr": 1e-3, "batch_size": 1, "epochs": 1000, "hidden_dims": [32], "n_train": 50,
                         "patience": 100, "min_lr": 1e-6},
}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=list(TASK_DEFAULTS))
    ap.add_argument("--variant", required=True, choices=list(V.VARIANTS))
    ap.add_argument("--encoder", required=True, help="pretraining run folder (model.pt, norm_dict.json, "
                    "training_args.json) or 'none' for scratch")
    ap.add_argument("--config", required=True, help="name of this configuration in the results tree")
    ap.add_argument("--labels", default="TxTyTtheta", choices=list(D.PERIOD_LABEL_SETS), help="period label set")
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--n_train", type=int, default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--lrs", type=float, nargs="+", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--eval_batch_size", type=int, default=64)
    ap.add_argument("--hidden_dims", type=int, nargs="+", default=None,
                    help="head hidden sizes; a single 0 means no hidden layer (a linear head, for linear probing)")
    ap.add_argument("--freeze_encoder", type=str2bool, default=False, help="linear probe")
    ap.add_argument("--sch_factor", type=float, default=0.5)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--min_lr", type=float, default=None)
    ap.add_argument("--edge_fix", type=str2bool, default=True,
                    help="static: map the 13 edge columns to the 11 pretraining columns; false = legacy truncation")
    ap.add_argument("--early_stop", type=int, default=0, help="stop after this many epochs without a new best (0 = off)")
    ap.add_argument("--scratch_input_norm", default="train", choices=["train", "json"],
                    help="scratch input constants: fitted on the training frames (default) or read from --input_norm_json")
    ap.add_argument("--input_norm_json", default=None)
    for k, v in MD.DEFAULT_ARCH.items():  # scratch architecture (pretrained runs read training_args.json)
        ap.add_argument(f"--{k}", type=str2bool if isinstance(v, bool) else type(v), default=v)
    ap.add_argument("--graph_root", default=os.environ.get("D0_GRAPH_ROOT", "/path/to/graphs"))
    ap.add_argument("--corrected_root", default=os.environ.get("D0_CORRECTED_ROOT",
                    "/path/to/corrected_graphs"))
    ap.add_argument("--rebar_root", default=os.environ.get("D0_REBAR_ROOT",
                    "/path/to/rebar_sidecars"))
    ap.add_argument("--out_root", default="results_d0")
    ap.add_argument("--save_ckpt", type=str2bool, default=True)
    ap.add_argument("--data_on_gpu", type=str2bool, default=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--holdout", default="none", choices=H.CHOICES,
                    help="P4 OOD hold-out group: read splits/<task>/holdout_<group>/split_<k>.json (train / val / "
                         "test without the held-out frames) and also evaluate once on its ood_test frames; "
                         "records go to <variant>/holdout_<group>/<config>/")
    ap.add_argument("--ood15f", type=str2bool, default=False,
                    help="natural_period, or a static task with --static_labels tri: also evaluate the selected model "
                         "once on the 15-story OOD test set (period: 204 frames; static: the tri 15-story set; never "
                         "used for training / validation / selection); adds test_ood15f")
    ap.add_argument("--static_labels", default="v1", choices=list(pools.STATIC_LABEL_VERSIONS),
                    help="static tasks: label version. v1 = original static labels (default, unchanged); tri = "
                         "inverted-triangle lateral load (pools <task>_tri, records under <task>/static_tri/)")
    ap.add_argument("--ood15f_root", default=None,
                    help=f"OOD-15F data root (default $D0_OOD15F_ROOT, else {O15.LOCAL_ROOT})")
    ap.add_argument("--limit_eval", type=int, default=0, help="SMOKE TESTS ONLY: use the first k val / test frames")
    ap.add_argument("--lpft_epochs", type=int, default=0,
                    help="LP-FT: first K epochs train the head only on the frozen encoder, then everything is "
                         "fine-tuned for the remaining epochs (fresh optimizer and scheduler); 0 = off")
    ap.add_argument("--lpft_lr", type=float, default=None, help="LP-FT stage-1 (head-only) lr; default = the run lr")
    ap.add_argument("--encoder_lr_mult", type=float, default=1.0,
                    help="discriminative lr: encoder parameters in their own param group at lr * m (head at lr); "
                         "1.0 = off")
    ap.add_argument("--head_position", type=str2bool, default=True,
                    help="give the head the 6 position columns directly (default, original design); false = the "
                         "head sees the encoder output only (+ load for static), as in MAE's downstream heads; "
                         "the encoder input is unchanged")
    ap.add_argument("--head_latent", type=str2bool, default=True,
                    help="false = the head sees the position columns (+ load for static) only, no encoder output: "
                         "the position-only baseline (E6); needs --freeze_encoder true and --head_position true")
    a = ap.parse_args(argv)
    if not a.head_latent and (not a.freeze_encoder or not a.head_position):
        ap.error("--head_latent false needs --freeze_encoder true and --head_position true")
    d = TASK_DEFAULTS[a.task]
    a.n_train = a.n_train or d["n_train"]
    a.lrs = a.lrs or [d["lr"]]
    a.epochs = a.epochs or d["epochs"]
    a.batch_size = a.batch_size or d["batch_size"]
    if a.hidden_dims is None:
        a.hidden_dims = d["hidden_dims"]
    elif a.hidden_dims == [0]:
        a.hidden_dims = []  # linear head
    a.patience = d["patience"] if a.patience is None else a.patience
    a.min_lr = d["min_lr"] if a.min_lr is None else a.min_lr
    if a.task not in pools.STATIC_TASKS and a.static_labels != "v1":
        ap.error("--static_labels applies to the static tasks only")
    a.pool = pools.static_pool(a.task, a.static_labels)
    if a.ood15f and a.task != "natural_period" and a.static_labels == "v1":
        ap.error("--ood15f: the static 15-story OOD sets exist for --static_labels tri only")
    if a.ood15f_root is None:
        a.ood15f_root = O15.default_root()
    check_finetune_args(ap, a)
    return a


def finetune_tag(a):
    """Config suffix of the opt-in fine-tuning options ('' for the plain recipe)."""
    tag = ""
    if getattr(a, "lpft_epochs", 0):
        tag += f"_lpft{a.lpft_epochs}" + ("" if a.lpft_lr is None else f"_lplr{a.lpft_lr:g}")
    if getattr(a, "encoder_lr_mult", 1.0) != 1.0:
        tag += f"_elr{a.encoder_lr_mult:g}"
    if not getattr(a, "head_position", True):
        tag += "_nohp"
    if not getattr(a, "head_latent", True):
        tag += "_nolat"
    return tag


def check_finetune_args(ap, a):
    """LP-FT / discriminative-lr switches; with the defaults nothing (paths, records) changes."""
    if a.lpft_epochs < 0:
        ap.error("--lpft_epochs must be >= 0")
    if a.lpft_epochs:
        if a.encoder.lower() == "none":
            ap.error("--lpft_epochs: LP-FT on a scratch (randomly initialised) encoder is a frozen-random probe "
                     "followed by scratch training; refused (use plain scratch with the same --epochs as the control)")
        if a.freeze_encoder:
            ap.error("--lpft_epochs needs a trainable encoder (stage 2 fine-tunes it); drop --freeze_encoder true")
        if a.lpft_epochs >= a.epochs:
            ap.error(f"--lpft_epochs {a.lpft_epochs} leaves no stage-2 epoch (--epochs {a.epochs})")
    elif a.lpft_lr is not None:
        ap.error("--lpft_lr given without --lpft_epochs")
    if a.lpft_lr is not None and a.lpft_lr <= 0:
        ap.error("--lpft_lr must be > 0")
    if a.encoder_lr_mult <= 0:
        ap.error("--encoder_lr_mult must be > 0")
    if a.encoder_lr_mult != 1.0 and a.freeze_encoder:
        ap.error("--encoder_lr_mult with --freeze_encoder true: the encoder has no trainable parameter")
    tag = finetune_tag(a)
    if tag:  # own config folder / record config, so summaries never mix these runs with plain ones
        a.config_base = a.config
        a.config = a.config + tag


def log(msg):
    print(f"{time.strftime('%m/%d %H:%M:%S')} {msg}", flush=True)


def run_path(a, seed, lr):
    kind = a.labels if a.task == "natural_period" else ("static" if a.edge_fix else "static_legacyedge")
    if a.task != "natural_period" and getattr(a, "static_labels", "v1") != "v1":
        kind = kind.replace("static", f"static_{a.static_labels}", 1)
    name = f"split{a.split}_seed{seed}_n{a.n_train}_lr{lr:g}.json"
    if getattr(a, "holdout", "none") != "none":
        return os.path.join(a.out_root, a.task, kind, a.variant, f"holdout_{a.holdout}", a.config, name)
    return os.path.join(a.out_root, a.task, kind, a.variant, a.config, name)


def resolve_encoder(a, device):
    """(arch, input constants, rho constants or None, state_dict or None, encoder info)."""
    if a.encoder.lower() == "none":
        arch = {k: getattr(a, k) for k in MD.DEFAULT_ARCH}
        return arch, None, None, None, {"encoder": None, "layout": "scratch"}
    arch, ta, nd = MD.read_encoder_dir(a.encoder)
    layout = MD.encoder_layout(ta)
    want = "p1b" if a.variant == "p1b" else "full"
    if layout != want:
        raise SystemExit(f"encoder {a.encoder} was pretrained with the {layout} layout; variant {a.variant} needs {want}")
    consts = N.read_norm_dict({k: v for k, v in nd.items() if k in N.INPUT_KEYS})
    rho = None
    if a.variant == "p1b":
        rho = {k: float(nd[k][1] if isinstance(nd.get(k), list) else nd.get(k, dflt))
               for k, dflt in (("rho_col", 4.5), ("rho_beam", 1.5))}
    data_root = str(ta.get("data_root", ""))
    if a.variant == "corrected" and "corrected" not in data_root:
        log(f"WARNING: variant corrected but the encoder's data_root is {data_root!r}")
    if a.variant == "original" and "corrected" in data_root:
        log(f"WARNING: variant original but the encoder's data_root is {data_root!r}")
    state = MD.load_state_dict(a.encoder, device)
    info = {"encoder": os.path.abspath(a.encoder), "encoder_md5": R.md5_file(os.path.join(a.encoder, "model.pt")),
            "layout": layout, "pretrain_data_root": data_root, "pretrain_mask_rate": ta.get("mask_rate"),
            "pretrain_masking": ta.get("masking", ta.get("_masking_impl", "legacy"))}
    return arch, consts, rho, state, info


def scratch_input_constants(a, frames, tr):
    """Scratch: input constants from the training frames only (or a given norm_dict)."""
    rho = None
    if a.scratch_input_norm == "json":
        with open(a.input_norm_json, encoding="utf-8") as f:
            nd = json.load(f)
        consts = N.read_norm_dict({k: v for k, v in nd.items() if k in N.INPUT_KEYS})
        if a.variant == "p1b":
            rho = {k: float(nd[k][1] if isinstance(nd[k], list) else nd[k]) for k in N.RHO_KEYS}
    else:
        consts = N.fit_input_constants(frames[f].x for f in tr)
        if a.variant == "p1b":
            rho = N.fit_rho_constants(frames[f].side for f in tr)
    return consts, rho


def check_dims_and_move(a, ds, device):
    node_dim, edge_dim = ds["train"][0].x.shape[1], ds["train"][0].edge_attr.shape[1]
    if (node_dim, edge_dim) != V.DIMS[a.variant]:
        raise RuntimeError(f"variant {a.variant}: inputs are {node_dim}/{edge_dim}, expected {V.DIMS[a.variant]}")
    if a.data_on_gpu and device != "cpu":
        ds = {k: [g.to(device) for g in v] for k, v in ds.items()}
    return ds, node_dim, edge_dim


def eval_ids(a, split):
    tr = S.train_ids(split, a.n_train)
    va, te = list(split["val"]), list(split["test"])
    if a.limit_eval:
        va, te = va[: a.limit_eval], te[: a.limit_eval]
    return tr, va, te


def ood_ids(a, split):
    """P4: the held-out (OOD) test frames; [] for the normal splits."""
    ood = list(split.get("ood_test", []))
    if a.limit_eval:
        ood = ood[: a.limit_eval]
    return ood


def load_run_split(a):
    pool = getattr(a, "pool", a.task)
    if a.holdout == "none":
        return S.load_split(pool, a.split)
    return H.load_holdout_split(pool, a.holdout, a.split)


def roots_of(a):
    return {"original": a.graph_root, "corrected": a.corrected_root, "rebar": a.rebar_root}


def period_step(model, b):
    return model(b.x, b.edge_index, b.edge_attr, b.batch, b.ptr), b.yg, None


def prepare_period(a, split, device):
    tr, va, te = eval_ids(a, split)
    ood = ood_ids(a, split)
    frames = D.load_frames(a.task, tr + va + te + ood, a.variant, roots_of(a), log=log)
    targets = D.period_targets(frames, a.labels)
    names = D.PERIOD_LABEL_SETS[a.labels]
    groups = {n: [k] for k, n in enumerate(names)}
    arch, consts, rho, state, enc = resolve_encoder(a, device)
    if consts is None:
        consts, rho = scratch_input_constants(a, frames, tr)
    Ytr = np.stack([targets[f].numpy() for f in tr])
    scales, per_group = N.fit_target_scales(Ytr, groups)
    parts = (("train", tr), ("val", va), ("test", te)) + ((("test_ood", ood),) if ood else ())
    ds = {k: D.build_graph_dataset(frames, ids, targets, consts, a.variant, rho, scales) for k, ids in parts}
    labels = D.read_label_csv()
    degenerate = np.array([labels[f]["degenerate"] == "True" for f in te])
    ood_subsets = {"degenerate": np.array([labels[f]["degenerate"] == "True" for f in ood])} if ood else {}
    del frames
    extra15, ood15f_meta, ood15f_subsets = {}, None, {}
    if a.ood15f:  # evaluation only: built with the training constants, after they are fixed
        o = O15.prepare(a.ood15f_root, a.variant, a.labels, consts, rho, scales, pool_ids=tr + va + te + ood, log=log)
        extra15 = {"test_ood15f": o["ds"]}
        ood15f_meta, ood15f_subsets = o["meta"], o["subsets"]
        log(f"OOD-15F: {len(o['keys'])} frames, node cells over the training constants "
            f"{ood15f_meta['input_out_of_range']['node_frac_over']:.4%}")
    ds.update(extra15)
    ds, node_dim, edge_dim = check_dims_and_move(a, ds, device)
    build = lambda gae: MD.build_period_model(gae, arch, a.hidden_dims, len(names), a.freeze_encoder, device,  # noqa: E731
                                              head_position=a.head_position, head_latent=a.head_latent)
    ids = {"train": tr, "val": va, "test": te, **({"test_ood": ood} if ood else {})}
    return dict(ids=ids, ds=ds, groups=groups, names=names, scales=scales,
                per_group=per_group, consts=consts, rho=rho, arch=arch, state=state, enc=enc,
                node_dim=node_dim, edge_dim=edge_dim, test_subsets={"degenerate": degenerate},
                ood_subsets=ood_subsets, step=period_step, build_model=build, extra={},
                ood15f_meta=ood15f_meta, ood15f_subsets=ood15f_subsets)


def prepare_static(a, split, device):
    tr, va, te = eval_ids(a, split)
    ood = ood_ids(a, split)
    frames = ST.load_static_frames(getattr(a, "pool", a.task), tr + va + te + ood, a.variant, roots_of(a),
                                   edge_fix=a.edge_fix, log=log)
    arch, consts, rho, state, enc = resolve_encoder(a, device)
    if consts is None:
        consts, rho = scratch_input_constants(a, frames, tr)
    Ytr, Mtr = ST.stack_train_targets(frames, tr)
    scales, per_group = N.fit_target_scales(Ytr, ST.GROUPS, mask=Mtr)
    load_scale = ST.fit_load_scale(frames, tr)
    parts = (("train", tr), ("val", va), ("test", te)) + ((("test_ood", ood),) if ood else ())
    ds = {k: ST.build_static_dataset(frames, ids, consts, a.variant, rho, scales, load_scale) for k, ids in parts}
    n_te = sum(int(frames[f].x.shape[0]) for f in te)
    excl = ST.exclusion_fractions([frames[f].mask for f in te], n_te)
    extra = {"load_scale_kgf": load_scale, "units": ST.UNITS, "test_exclusion": excl,
             "edge_fix": a.edge_fix, "kept_columns": ST.KEPT_COLS}
    if ood:
        n_ood = sum(int(frames[f].x.shape[0]) for f in ood)
        extra["test_ood_exclusion"] = ST.exclusion_fractions([frames[f].mask for f in ood], n_ood)
    del frames
    ood15f_meta = None
    if a.ood15f:  # static tri 15-story OOD set: evaluation only, built with the fixed training constants
        o = OS15.prepare(a.pool, a.variant, roots_of(a), consts, rho, scales, load_scale, edge_fix=a.edge_fix,
                         log=log)
        ds["test_ood15f"] = o["ds"]
        ood15f_meta = o["meta"]
        log(f"OOD-15F static: {len(o['keys'])} frames, node cells over the training constants "
            f"{ood15f_meta['input_out_of_range']['node_frac_over']:.4%}")
    ds, node_dim, edge_dim = check_dims_and_move(a, ds, device)
    build = lambda gae: ST.build_static_model(gae, arch, a.hidden_dims, a.freeze_encoder, device,  # noqa: E731
                                              head_position=a.head_position, head_latent=a.head_latent)
    ids = {"train": tr, "val": va, "test": te, **({"test_ood": ood} if ood else {})}
    return dict(ids=ids, ds=ds, groups=ST.GROUPS, names=ST.KEPT_NAMES, scales=scales,
                per_group=per_group, consts=consts, rho=rho, arch=arch, state=state, enc=enc,
                node_dim=node_dim, edge_dim=edge_dim, test_subsets={}, ood_subsets={}, step=ST.static_step,
                build_model=build, extra=extra, ood15f_meta=ood15f_meta, ood15f_subsets={})


def physical_metrics(pred_n, target_n, scales, groups, names, mask=None, subsets=None):
    s = np.asarray(scales)
    y = target_n.numpy() * s[None, :]
    p = pred_n.numpy() * s[None, :]
    m = None if mask is None else mask.numpy()
    out = M.evaluate(y, p, groups, s, mask=m, column_names=names)
    for name, sel in (subsets or {}).items():
        for tag, rows in ((name, sel), (f"non_{name}", ~sel)):
            if rows.sum() >= 2:
                out[f"subset:{tag}"] = M.evaluate(y[rows], p[rows], groups, s, mask=None if m is None else m[rows],
                                                  column_names=names)
                out[f"subset:{tag}"]["n_frames"] = int(rows.sum())
    return out


def evaluate_test_once(model, test_data, step, a, device, P, subsets_key="test_subsets"):
    """The only place the test sets (in-distribution test and, for P4, the OOD test) are touched."""
    pt, tt, mt = T.predict_all(model, test_data, step, a.eval_batch_size, device)
    return physical_metrics(pt, tt, P["scales"], P["groups"], P["names"], mt, P.get(subsets_key, {}))


def finetune_kwargs(a):
    """fit() keywords of the opt-in options; {} for the plain recipe (call unchanged)."""
    kw = {}
    if getattr(a, "lpft_epochs", 0):
        kw.update(lpft_epochs=a.lpft_epochs, lpft_lr=a.lpft_lr)
    if getattr(a, "encoder_lr_mult", 1.0) != 1.0:
        kw["encoder_lr_mult"] = a.encoder_lr_mult
    return kw


def finetune_record(a, res, lr):
    """Record block of the opt-in options (only written when one is on)."""
    lp = res["optimizer_info"].get("lpft")
    return {"config_base": a.config_base, "tag": finetune_tag(a),
            "lpft_epochs": a.lpft_epochs, "lpft_lr": (lp["lpft_lr"] if lp else None),
            "lpft_lr_source": (None if not lp else ("run lr" if a.lpft_lr is None else "--lpft_lr")),
            "stage2_lr": lr, "encoder_lr_mult": a.encoder_lr_mult, "best_stage": res.get("best_stage"),
            "params_per_stage": ({"stage1": lp["stage1"], "stage2": lp["stage2"]} if lp else None),
            "early_stop_scope": "stage 2 only" if lp else None,
            "head_position": getattr(a, "head_position", True), "head_latent": getattr(a, "head_latent", True)}


def run_one(a, P, seed, lr, device):
    T.set_seed(seed)
    gae = MD.build_autoencoder(P["node_dim"], P["edge_dim"], P["arch"], device, P["state"])
    model = P["build_model"](gae)
    res = T.fit(model, P["ds"]["train"], P["ds"]["val"], P["step"], epochs=a.epochs, lr=lr, batch_size=a.batch_size,
                eval_batch_size=a.eval_batch_size, device=device, seed=seed, groups=P["groups"],
                sch_factor=a.sch_factor, patience=a.patience, min_lr=a.min_lr, early_stop=a.early_stop, log=log,
                **finetune_kwargs(a))
    model.load_state_dict(res["best_state"])
    pv, tv, mv = T.predict_all(model, P["ds"]["val"], P["step"], a.eval_batch_size, device)
    val = physical_metrics(pv, tv, P["scales"], P["groups"], P["names"], mv)
    t0 = time.time()
    test = evaluate_test_once(model, P["ds"]["test"], P["step"], a, device, P)
    if "test_ood" in P["ds"]:
        test["_ood"] = evaluate_test_once(model, P["ds"]["test_ood"], P["step"], a, device, P, "ood_subsets")
    if "test_ood15f" in P["ds"]:
        test["_ood15f"] = evaluate_test_once(model, P["ds"]["test_ood15f"], P["step"], a, device, P, "ood15f_subsets")
    return model, res, val, test, (time.time() - t0) / 60


def main(argv=None):
    a = parse_args(argv)
    check_output_root(a.out_root, os.path.dirname(os.path.abspath(__file__)))
    device = ("cuda:0" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    split = load_run_split(a)
    todo = [(s, lr) for lr in a.lrs for s in a.seeds if not os.path.exists(run_path(a, s, lr))]
    if not todo:
        log("all runs finished")
        return
    log(f"{a.task} {a.variant} {a.config} split {a.split} n {a.n_train}: {len(todo)} runs to do on {device}")
    P = prepare_period(a, split, device) if a.task == "natural_period" else prepare_static(a, split, device)
    env = R.environment()
    for seed, lr in todo:
        path = run_path(a, seed, lr)
        if os.path.exists(path):
            continue
        log(f"run seed {seed} lr {lr:g}")
        model, res, val, test, test_min = run_one(a, P, seed, lr, device)
        test_ood = test.pop("_ood", None)
        test_ood15f = test.pop("_ood15f", None)
        rec = {
            "protocol": "D0", "smoke_limit_eval": a.limit_eval or None,
            "task": a.task, "config": a.config, "variant": a.variant,
            "labels": a.labels if a.task == "natural_period" else ST.labels_tag(getattr(a, "static_labels", "v1")),
            "target_names": P["names"],
            "target_groups": P["groups"], **P["extra"],
            "seed": seed, "lr": lr, "split": a.split, "split_sha256": split["sha256"], "n_train": a.n_train,
            "ids_sha256": {k: R.ids_sha256(v) for k, v in P["ids"].items()},
            "sizes": {k: len(v) for k, v in P["ids"].items()},
            "encoder": P["enc"], "arch": P["arch"], "freeze_encoder": a.freeze_encoder,
            "recipe": {"epochs": a.epochs, "batch_size": a.batch_size, "eval_batch_size": a.eval_batch_size,
                       "hidden_dims": a.hidden_dims, "sch_factor": a.sch_factor, "patience": a.patience,
                       "min_lr": a.min_lr, "early_stop": a.early_stop, "loss": "MSE on normalised targets, valid cells only",
                       "selection": "argmin whole-validation-set MSE, earliest on ties"},
            "normalization": {"input": P["consts"], "input_source": "encoder norm_dict" if P["state"] is not None
                              else f"scratch:{a.scratch_input_norm}", "rho": P["rho"],
                              "target_scales": {g: P["per_group"][g] for g in P["groups"]},
                              "target_source": f"max |y| over the valid cells of the {a.n_train} training frames"},
            "optimizer": res["optimizer_info"], "env": env,
            "history": res["history"], "best_epoch": res["best_epoch"],
            "val": val, "test": test, "wall_min": {"train": res["wall_min"], "test_eval": test_min},
        }
        if a.task != "natural_period" and a.static_labels != "v1":  # extra fields only; v1 records unchanged
            rec["static_labels"] = a.static_labels
            rec["pool"] = a.pool
        if finetune_tag(a):  # LP-FT / discriminative lr: extra fields only; the plain record is unchanged
            rec["finetune"] = finetune_record(a, res, lr)
        if a.holdout != "none":  # P4: extra fields only; the normal record is unchanged
            rec["holdout"] = {**split["holdout"], "ood_sha256": split["ood_sha256"]}
            rec["test_ood"] = test_ood
        if a.ood15f:  # 15-story OOD test: extra fields only; the normal record is unchanged
            rec["ood15f"] = P["ood15f_meta"]
            rec["test_ood15f"] = test_ood15f
        R.write_json_atomic(path, rec)
        if a.save_ckpt:
            torch.save({"model": res["best_state"], "epoch": res["best_epoch"]}, path[:-5] + ".pt")
        log(f"done seed {seed} lr {lr:g}: best_ep {res['best_epoch']} val macroR2 {val['macro_R2']:.4f} "
            f"test macroR2 {test['macro_R2']:.4f} overall {test['overall_R2']:.4f} ({res['wall_min']:.2f} min)"
            + (f" | OOD {a.holdout} macroR2 {test_ood['macro_R2']:.4f}" if test_ood else "")
            + (f" | OOD-15F macroR2 {test_ood15f['macro_R2']:.4f}" if test_ood15f else "")
            + (f" | best stage {res['best_stage']}" if res.get("best_stage") else ""))


if __name__ == "__main__":
    main()
