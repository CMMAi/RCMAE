"""Closed-form ridge probe of frozen encoders (D0 downstream evaluation, linear-probe control).

Why: the SGD linear probe (run_d0.py --freeze_encoder true --hidden_dims 0) conflates the quality of a
representation with the scale of its features (the paper's legacy encoders give nearly constant
embeddings, std ~4e-5, that still carry information once standardised), and its head also sees the
building topology, which alone predicts much of the period. This probe is scale free (features are
standardised with the training rows' statistics), deterministic (closed-form ridge, alpha chosen on
the validation set only), and reports topology-only baselines next to the latent features.

Data, splits, labels, input variants (original / corrected / p1b), encoder loading and input
normalisation are the D0 code paths of run_d0.py (pretrained: the encoder's norm_dict; random encoder:
constants fitted on the n training frames of each run, as run_d0 does for scratch).

Feature sets
  natural_period (one row per frame)
    topo     building topology = node columns 0-2 of the first node (x / y span numbers, floors)
    topo6    the 6 columns the D0 head receives (first node's columns 0-5; 3-5 = its grid position)
    latent   mean-pooled node embeddings
    latent_topo, latent_topo6
  static_linear / static_nonlinear (one row per node; targets and validity mask of d0/static.py)
    pos_load         the node's 6 position columns + the frame's 2 load values (no latent)
    latent_pos_load  node embedding + the same 8 values
  The topology-only sets (topo, topo6, pos_load) do not depend on the encoder; they are evaluated
  once per variant under config "topology".

Probe: features and targets standardised with the training rows' mean / std; ridge with an
unpenalised intercept for every alpha of a log grid; alpha chosen by validation macro R2 (period:
one alpha for all targets; static: one alpha per target group, by that group's validation R2); the
test set is predicted once with the chosen alpha. Metrics are d0.metrics.evaluate in physical units
(macro R2 over target groups, per-target R2; period also on the degenerate / non-degenerate test
subsets as run_d0 reports them).

Outputs (<out_root>/<task>/): probe.csv (one row per config x variant x feature set x split x n_train
x seed), summary.md, probe_<task>.png; feature caches under <out_root>/cache/ (one file per
pretrained encoder; random encoders are re-extracted per input-normalisation constants and cached
for the period task only).

Examples
  python tools/d0_ridge_probe.py --task natural_period \
      --encoder paper_M70=original=<run_dir> --encoder fix_M70=original='<root>/M70/full/*' \
      --random_seeds 0 1 2 3 4
  python tools/d0_ridge_probe.py --task natural_period --summarize_only
An encoder argument is NAME=VARIANT=PATH; PATH may be a glob, the last match holding a model.pt is
used and a pattern without such a match is skipped with a warning (encoders still training).
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("OMP_NUM_THREADS", "4")

import run_d0  # noqa: E402
from d0 import data as D  # noqa: E402
from d0 import metrics as M  # noqa: E402
from d0 import models as MD  # noqa: E402
from d0 import normalization as N  # noqa: E402
from d0 import pools  # noqa: E402
from d0 import record as R  # noqa: E402
from d0 import ridge as RG  # noqa: E402
from d0 import splits as S  # noqa: E402
from d0 import static as ST  # noqa: E402
from d0 import trainer as T  # noqa: E402
from d0 import variants as V  # noqa: E402
from Utils.training import check_output_root, str2bool  # noqa: E402

TOPO_COLS = [0, 1, 2]           # x_span_number, y_span_number, floor_number (first node)
TOPO6_COLS = [0, 1, 2, 3, 4, 5]  # what the D0 period head receives (position_dim = 6)
POS_COLS = [0, 1, 2, 3, 4, 5]    # static head: the node's own 6 position columns

PERIOD_SETS = ["topo", "topo6", "latent", "latent_topo", "latent_topo6"]
STATIC_SETS = ["pos_load", "latent_pos_load"]
TOPOLOGY_ONLY = {"topo", "topo6", "pos_load"}
N_TRAIN = {"natural_period": [10, 25, 50, 100, 200, 400, 700],
           "static_linear": [10, 25, 50, 100, 200, 400],
           "static_nonlinear": [10, 25, 50, 100, 200, 350]}


def log(msg):
    print(f"{time.strftime('%m/%d %H:%M:%S')} {msg}", flush=True)


def is_period(task):
    return task == "natural_period"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=list(N_TRAIN))
    ap.add_argument("--encoder", action="append", default=[], help="NAME=VARIANT=PATH (PATH may be a glob)")
    ap.add_argument("--random_seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--random_variants", nargs="*", default=None,
                    help="variants for the random-encoder baseline (default: the variants of the --encoder list)")
    ap.add_argument("--topology", type=str2bool, default=True, help="evaluate the topology-only sets per variant")
    ap.add_argument("--labels", default="TxTyTtheta", choices=list(D.PERIOD_LABEL_SETS))
    ap.add_argument("--static_labels", default="v1", choices=list(pools.STATIC_LABEL_VERSIONS),
                    help="static tasks: label version (v1 = original pools; tri = inverted-triangle pools, "
                         "static_<task>_tri splits and data layout, as run_d0.py --static_labels)")
    ap.add_argument("--splits", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n_train", type=int, nargs="+", default=None)
    ap.add_argument("--feature_sets", nargs="+", default=None)
    ap.add_argument("--alphas", type=float, nargs="+", default=RG.DEFAULT_ALPHAS)
    ap.add_argument("--scratch_input_norm", default="train", choices=["train", "json"],
                    help="random encoder input constants: fitted on the training frames (run_d0 default) or a norm_dict")
    ap.add_argument("--input_norm_json", default=None)
    ap.add_argument("--edge_fix", type=str2bool, default=True)
    ap.add_argument("--feat_dtype", default="float64", choices=["float64", "float32"],
                    help="encoder forward precision for feature extraction")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--graph_root", default=os.environ.get("D0_GRAPH_ROOT", "/path/to/graphs"))
    ap.add_argument("--corrected_root", default=os.environ.get("D0_CORRECTED_ROOT",
                    "/path/to/corrected_graphs"))
    ap.add_argument("--rebar_root", default=os.environ.get("D0_REBAR_ROOT",
                    "/path/to/rebar_sidecars"))
    ap.add_argument("--out_root", default="results_d0_probe")
    ap.add_argument("--cache", type=str2bool, default=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit_eval", type=int, default=0, help="SMOKE TESTS ONLY: first k val / test frames")
    ap.add_argument("--summarize_only", action="store_true")
    a = ap.parse_args(argv)
    if a.task not in pools.STATIC_TASKS and a.static_labels != "v1":
        ap.error("--static_labels applies to the static tasks only")
    a.pool = pools.static_pool(a.task, a.static_labels)
    a.n_train_default = a.n_train is None
    a.n_train = a.n_train or N_TRAIN[a.task]
    a.feature_sets = a.feature_sets or (PERIOD_SETS if is_period(a.task) else STATIC_SETS)
    allowed = PERIOD_SETS if is_period(a.task) else STATIC_SETS
    bad = [f for f in a.feature_sets if f not in allowed]
    if bad:
        raise SystemExit(f"unknown feature sets for {a.task}: {bad}")
    a.encoders = [parse_encoder_spec(s) for s in a.encoder]
    return a


def parse_encoder_spec(s):
    parts = s.split("=", 2)
    if len(parts) != 3 or parts[1] not in V.VARIANTS:
        raise SystemExit(f"--encoder must be NAME=VARIANT=PATH with VARIANT in {V.VARIANTS}: {s!r}")
    return {"name": parts[0], "variant": parts[1], "pattern": parts[2]}


def resolve_encoder_path(pattern):
    """Last glob match that holds a model.pt (as jobs/d0_downstream.sh), or None."""
    hits = sorted(glob.glob(os.path.expandvars(pattern)))
    hits = [h.rstrip("/\\") for h in hits if os.path.isfile(os.path.join(h, "model.pt"))]
    return hits[-1] if hits else None


def roots_of(a):
    return {"original": a.graph_root, "corrected": a.corrected_root, "rebar": a.rebar_root}


def group_of(config):
    return "random" if config.startswith("random") else config.split("_")[0]


# ----------------------------------------------------------------------------------------- splits

def split_ids(a, k):
    sp = S.load_split(a.pool, k)
    va, te = list(sp["val"]), list(sp["test"])
    if a.limit_eval:
        va, te = va[: a.limit_eval], te[: a.limit_eval]
    return sp, va, te


def cap_default_n_train(a, splits):
    """Default n list only: values above the smallest train pool (static_nonlinear tri: 446 frames ->
    296 train) are replaced by that pool size, so the "all training data" point is kept. The v1 pools
    hold every default n, so their lists are unchanged; an explicit --n_train is never altered."""
    if not getattr(a, "n_train_default", False):
        return
    cap = min(len(sp["train_pool"]) for sp, _, _ in splits.values())
    if max(a.n_train) > cap:
        a.n_train = sorted({min(n, cap) for n in a.n_train})
        log(f"default n_train capped at the train pool size {cap}: {a.n_train}")


def needed_ids(a, splits):
    """All frames any run of this invocation touches (train_pool[:max n] + val + test per split)."""
    nmax = max(a.n_train)
    want = []
    for k, (sp, va, te) in splits.items():
        want += S.train_ids(sp, nmax) + va + te
    return list(dict.fromkeys(want))


# ------------------------------------------------------------------------------- frames / targets

def load_frames(a, ids, variant):
    if is_period(a.task):
        return D.load_frames(a.task, ids, variant, roots_of(a), log=log)
    return ST.load_static_frames(a.pool, ids, variant, roots_of(a), edge_fix=a.edge_fix, log=log)


# ---------------------------------------------------------------------------- feature extraction

def _model_inputs(fr, variant, consts, rho):
    return V.model_inputs(fr.x, fr.edge_attr, variant, consts, rho, fr.side)


@torch.no_grad()
def extract(a, frames, ids, variant, arch, consts, rho, state, device, seed=None):
    """Encoder features of the given frames, encoder in eval mode, no grad.
    period: {"ids", "latent" [F, D] float64, "topo6" [F, 6]}
    static: {"ids", "offsets" [F+1], "latent" [Nn, D] float32 minus "ref" (float64 offset; shift-free
             storage keeps the relative precision of near-constant features), "pos" [Nn, 6]}"""
    from torch_geometric.data import Batch, Data

    dt = torch.float64 if a.feat_dtype == "float64" else torch.float32
    if seed is not None:
        T.set_seed(seed)
    fr0 = frames[ids[0]]
    x0, e0 = _model_inputs(fr0, variant, consts, rho)
    gae = MD.build_autoencoder(x0.shape[1], e0.shape[1], arch, device, state)
    enc = gae.graphLatentEncoder.to(dtype=dt).eval()
    lat, top, pos, offs = [], [], [], [0]
    for s in range(0, len(ids), a.batch_size):
        chunk = []
        for fid in ids[s: s + a.batch_size]:
            x, e = _model_inputs(frames[fid], variant, consts, rho)
            if (x.shape[1], e.shape[1]) != V.DIMS[variant]:
                raise RuntimeError(f"variant {variant}: inputs {x.shape[1]}/{e.shape[1]}, expected {V.DIMS[variant]}")
            chunk.append(Data(x=x.to(dt), edge_index=frames[fid].edge_index, edge_attr=e.to(dt)))
        b = Batch.from_data_list(chunk).to(device)
        z, _, _ = enc(b.x, b.edge_index, b.edge_attr, b.batch)
        z = z.double()
        if is_period(a.task):
            from torch_geometric.nn import global_mean_pool
            lat.append(global_mean_pool(z, b.batch).cpu())
            top.append(b.x[b.ptr[:-1]][:, TOPO6_COLS].double().cpu())
        else:
            lat.append(z.cpu())
            pos.append(b.x[:, POS_COLS].double().cpu())
            start = offs[-1]
            offs += [start + int(c) for c in torch.cumsum(b.ptr[1:] - b.ptr[:-1], 0).cpu()]
    del gae, enc
    if is_period(a.task):
        return {"ids": list(ids), "latent": torch.cat(lat), "topo6": torch.cat(top)}
    L = torch.cat(lat)
    ref = L[: offs[1]].mean(0)
    return {"ids": list(ids), "offsets": torch.tensor(offs), "latent": (L - ref).float(), "ref": ref,
            "pos": torch.cat(pos)}


def topology_features(a, frames, ids):
    """Encoder-free features from the raw inputs (standardisation makes the input scaling irrelevant):
    period: first node's columns 0-5; static: every node's columns 0-5."""
    if is_period(a.task):
        return {"ids": list(ids), "latent": None,
                "topo6": torch.stack([frames[f].x[0, TOPO6_COLS].double() for f in ids])}
    offs = [0]
    for f in ids:
        offs.append(offs[-1] + int(frames[f].x.shape[0]))
    return {"ids": list(ids), "offsets": torch.tensor(offs), "latent": None, "ref": None,
            "pos": torch.cat([frames[f].x[:, POS_COLS].double() for f in ids])}


def cache_key(*parts):
    return hashlib.md5(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def cached_extract(a, path, frames, ids, *args, **kw):
    if a.cache and path and os.path.exists(path):
        c = torch.load(path, weights_only=False)
        if c["ids"] == list(ids):
            log(f"features from cache {path}")
            return c
    c = extract(a, frames, ids, *args, **kw)
    if a.cache and path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(c, path + ".tmp")
        os.replace(path + ".tmp", path)
    return c


# ------------------------------------------------------------------------------ design matrices

def _rows(feats, ids):
    pos = {f: i for i, f in enumerate(feats["ids"])}
    return [pos[f] for f in ids]


def period_matrix(feats, ids, fset):
    r = _rows(feats, ids)
    parts = []
    if fset.startswith("latent"):
        parts.append(feats["latent"][r])
    if fset.endswith("topo6"):
        parts.append(feats["topo6"][r][:, TOPO6_COLS])
    elif fset.endswith("topo"):
        parts.append(feats["topo6"][r][:, TOPO_COLS])
    return torch.cat(parts, 1).double()


def static_matrix(feats, frames, ids, fset):
    o = feats["offsets"]
    pos = {f: i for i, f in enumerate(feats["ids"])}
    parts = []
    for f in ids:
        i = pos[f]
        sl = slice(int(o[i]), int(o[i + 1]))
        n = sl.stop - sl.start
        p = [feats["pos"][sl].double(), frames[f].load.double().expand(n, 2)]
        if fset.startswith("latent"):
            p.insert(0, feats["latent"][sl].double())
        parts.append(torch.cat(p, 1))
    return torch.cat(parts, 0)


def static_targets(frames, ids):
    return (torch.cat([frames[f].y for f in ids]).double().numpy(),
            torch.cat([frames[f].mask for f in ids]).numpy())


# --------------------------------------------------------------------------------------- probe

def fit_select(F_tr, Y_tr, F_va, Y_va, alphas, groups, scales, mask_tr=None, mask_va=None, per_group=False,
               names=None):
    """Fit the ridge path on the training rows and choose alpha on the validation rows ONLY.
    per_group False: one alpha by validation macro R2; True: one alpha per target group by that
    group's validation R2. Returns the fitted probe (no test data is involved here)."""
    fs = RG.Standardiser(F_tr)
    ys = RG.Standardiser(Y_tr, mask_tr)
    W, b = RG.ridge_path(fs.transform(F_tr), ys.transform(Y_tr), alphas, mask_tr)
    P = ys.inverse(RG.predict(fs.transform(F_va), W, b)).numpy()  # [A, n_va, C] physical
    evals = [M.evaluate(Y_va, P[i], groups, scales, mask=mask_va, column_names=names) for i in range(len(alphas))]
    C = W.shape[2]
    Wsel, bsel = torch.zeros(W.shape[1], C, dtype=torch.float64), torch.zeros(C, dtype=torch.float64)
    chosen = {}
    if per_group:
        for g, cols in groups.items():
            i = RG.select_alpha(alphas, [e[f"R2_{g}"] for e in evals])
            chosen[g] = i
            Wsel[:, cols], bsel[cols] = W[i][:, cols], b[i][cols]
        Pva = np.zeros_like(P[0])
        for g, cols in groups.items():
            Pva[:, cols] = P[chosen[g]][:, cols]
        val = M.evaluate(Y_va, Pva, groups, scales, mask=mask_va, column_names=names)
    else:
        i = RG.select_alpha(alphas, [e["macro_R2"] for e in evals])
        chosen = {g: i for g in groups}
        Wsel, bsel = W[i], b[i]
        val = evals[i]
    return {"fs": fs, "ys": ys, "W": Wsel, "b": bsel, "alpha_idx": chosen,
            "alpha": {g: float(alphas[i]) for g, i in chosen.items()}, "val": val,
            "val_curve": [e["macro_R2"] for e in evals]}


def probe_predict(probe, F):
    return probe["ys"].inverse(RG.predict(probe["fs"].transform(F), probe["W"], probe["b"])).numpy()


# --------------------------------------------------------------------------------- evaluation

def evaluate_period(a, feats, ids3, targets, labels, fsets, n):
    """ids3 = (train, val, test). Yields (feature set, row fields)."""
    tr, va, te = ids3
    names = D.PERIOD_LABEL_SETS[a.labels]
    groups = {nm: [k] for k, nm in enumerate(names)}
    Y = {k: np.stack([targets[f].numpy() for f in ids]).astype(np.float64) for k, ids in zip("tvs", ids3)}
    scales, _ = N.fit_target_scales(Y["t"], groups)
    degenerate = np.array([labels[f]["degenerate"] == "True" for f in te])
    for fset in fsets:
        F = {k: period_matrix(feats, ids, fset) for k, ids in zip("tvs", ids3)}
        pr = fit_select(F["t"], Y["t"], F["v"], Y["v"], a.alphas, groups, scales, names=names)
        Pte = probe_predict(pr, F["s"])   # the only test prediction
        s = np.asarray(scales)
        test = run_d0.physical_metrics(torch.as_tensor(Pte / s), torch.as_tensor(Y["s"] / s), scales, groups, names,
                                       None, {"degenerate": degenerate})
        row = common_fields(a, pr, F["t"], test, n, (tr, va, te))
        for nm in names:
            row[f"test_R2_{nm}"] = test[f"R2_{nm}"]
        row["alpha"] = pr["alpha"][names[0]]
        i = pr["alpha_idx"][names[0]]
        row["alpha_at_edge"] = i in (0, len(a.alphas) - 1)
        for tag in ("degenerate", "non_degenerate"):
            sub = test.get(f"subset:{tag}")
            row[f"test_{tag}_macro_R2"] = sub["macro_R2"] if sub else float("nan")
            row[f"n_test_{tag}"] = sub["n_frames"] if sub else int((degenerate if tag == "degenerate" else ~degenerate).sum())
        if feats.get("latent") is not None:
            row.update(latent_diag(feats["latent"][_rows(feats, tr)]))
        yield fset, row


def evaluate_static(a, feats, frames, ids3, fsets, n):
    tr, va, te = ids3
    names, groups = ST.KEPT_NAMES, ST.GROUPS
    Ytr, Mtr = static_targets(frames, tr)
    Yva, Mva = static_targets(frames, va)
    Yte, Mte = static_targets(frames, te)
    scales, _ = N.fit_target_scales(Ytr, groups, mask=Mtr)
    for fset in fsets:
        Ftr = static_matrix(feats, frames, tr, fset)
        Fva = static_matrix(feats, frames, va, fset)
        pr = fit_select(Ftr, Ytr, Fva, Yva, a.alphas, groups, scales, Mtr, Mva, per_group=True, names=names)
        del Fva
        Pte = probe_predict(pr, static_matrix(feats, frames, te, fset))   # the only test prediction
        test = M.evaluate(Yte, Pte, groups, scales, mask=Mte, column_names=names)
        row = common_fields(a, pr, Ftr, test, n, ids3)
        for g in groups:
            row[f"test_R2_{g}"] = test[f"R2_{g}"]
            row[f"alpha_{g}"] = pr["alpha"][g]
        row["alpha_at_edge"] = any(i in (0, len(a.alphas) - 1) for i in pr["alpha_idx"].values())
        row["n_train_nodes"] = int(Ftr.shape[0])
        if fset.startswith("latent"):
            o, pos = feats["offsets"], {f: i for i, f in enumerate(feats["ids"])}
            rows = torch.cat([torch.arange(int(o[pos[f]]), int(o[pos[f] + 1])) for f in tr])
            row.update(latent_diag(feats["latent"][rows].double()))
        del Ftr
        yield fset, row


def common_fields(a, pr, F_tr, test, n, ids3):
    return {"n_train": n, "n_val": len(ids3[1]), "n_test": len(ids3[2]), "n_features": int(F_tr.shape[1]),
            "n_dropped_const": pr["fs"].n_dropped, "val_macro_R2": pr["val"]["macro_R2"],
            "test_macro_R2": test["macro_R2"], "test_overall_R2": test["overall_R2"], "test_NRMSE": test["NRMSE"],
            "feat_eff_rank_std": RG.feature_diagnostics(F_tr)["eff_rank_std"] if F_tr.shape[0] <= 20000 else float("nan")}


def latent_diag(L):
    d = RG.feature_diagnostics(L)
    return {"latent_dim": int(L.shape[1]), "latent_std_mean": d["std_mean"], "latent_eff_rank": d["eff_rank"],
            "latent_eff_rank_std": d["eff_rank_std"], "latent_num_rank": d["num_rank"]}


# ------------------------------------------------------------------------------------------ csv

def fieldnames(task, labels):
    head = ["task", "variant", "config", "group", "seed", "feature_set", "split", "n_train", "n_val", "n_test",
            "n_features", "n_dropped_const"]
    if is_period(task):
        names = D.PERIOD_LABEL_SETS[labels]
        alpha = ["alpha", "alpha_at_edge"]
        test = [f"test_R2_{nm}" for nm in names] + ["test_degenerate_macro_R2", "test_non_degenerate_macro_R2",
                                                    "n_test_degenerate", "n_test_non_degenerate"]
    else:
        alpha = [f"alpha_{g}" for g in ST.GROUPS] + ["alpha_at_edge"]
        test = [f"test_R2_{g}" for g in ST.GROUPS] + ["n_train_nodes"]
    return head + alpha + ["val_macro_R2", "test_macro_R2", "test_overall_R2", "test_NRMSE"] + test + [
        "feat_eff_rank_std", "latent_dim", "latent_std_mean", "latent_eff_rank", "latent_eff_rank_std",
        "latent_num_rank", "input_norm", "encoder", "encoder_md5", "ckpt_epoch", "pretrain_mask_rate",
        "pretrain_masking", "split_sha256", "commit"]


def row_key(r):
    return (r["variant"], r["config"], str(r["seed"]), r["feature_set"], str(r["split"]), str(r["n_train"]))


class Sink:
    def __init__(self, path, fields):
        self.path, self.fields = path, fields
        self.done = set()
        if os.path.exists(path):
            with open(path, encoding="utf-8", newline="") as f:
                rd = csv.DictReader(f)
                if rd.fieldnames != fields:
                    raise SystemExit(f"{path} has a different header; move it away to start a new table")
                self.done = {row_key(r) for r in rd}

    def has(self, **k):
        return row_key({kk: k[kk] for kk in ("variant", "config", "seed", "feature_set", "split", "n_train")}) in self.done

    def write(self, rows):
        if not rows:
            return
        new = not os.path.exists(self.path)
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.fields, extrasaction="ignore")
            if new:
                w.writeheader()
            for r in rows:
                w.writerow({k: fmt(v) for k, v in r.items()})
                self.done.add(row_key({k: str(v) for k, v in r.items()}))


def fmt(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    return v


# --------------------------------------------------------------------------------- the driver

def run_block(a, sink, meta, feats, frames, targets, labels, splits, fsets, n_list):
    """Evaluate one feature table over splits x n_train x feature sets; writes the rows."""
    rows = []
    for k, (sp, va, te) in splits.items():
        for n in n_list:
            todo = [f for f in fsets if not sink.has(variant=meta["variant"], config=meta["config"],
                                                     seed=meta["seed"], feature_set=f, split=k, n_train=n)]
            if not todo:
                continue
            ids3 = (S.train_ids(sp, n), va, te)
            gen = (evaluate_period(a, feats, ids3, targets, labels, todo, n) if is_period(a.task)
                   else evaluate_static(a, feats, frames, ids3, todo, n))
            for fset, row in gen:
                row.update(meta, task=a.task, feature_set=fset, split=k, split_sha256=sp["sha256"])
                rows.append(row)
                al = (f"{row['alpha']:.3g}" if "alpha" in row else
                      "/".join(f"{row[f'alpha_{g}']:.3g}" for g in ST.GROUPS))
                log(f"{meta['variant']:9s} {meta['config']:14s} seed {meta['seed']!s:2s} split {k} n {n:4d} "
                    f"{fset:16s} alpha {al:8s} val {row['val_macro_R2']:.4f} test {row['test_macro_R2']:.4f}")
    sink.write(rows)


def ckpt_epoch(path):
    try:
        ck = torch.load(os.path.join(path, "model.pt"), map_location="cpu", weights_only=False)
        return ck.get("epoch") if isinstance(ck, dict) else None
    except Exception:
        return None


def main(argv=None):
    a = parse_args(argv)
    out = os.path.join(a.out_root, a.task)
    check_output_root(a.out_root, ROOT)
    if a.summarize_only:
        summarize(a)
        return
    device = ("cuda:0" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    commit = R.git_commit()
    sink = Sink(os.path.join(out, "probe.csv"), fieldnames(a.task, a.labels))
    splits = {k: split_ids(a, k) for k in a.splits}
    cap_default_n_train(a, splits)
    ids_all = needed_ids(a, splits)
    tp_sets = [f for f in a.feature_sets if f in TOPOLOGY_ONLY]
    lat_sets = [f for f in a.feature_sets if f not in TOPOLOGY_ONLY]
    encs = []
    for e in a.encoders:
        p = resolve_encoder_path(e["pattern"])
        if p is None:
            log(f"SKIP {e['name']}: no run folder with model.pt matches {e['pattern']}")
            continue
        encs.append(dict(e, path=p))
    rvars = a.random_variants if a.random_variants is not None else sorted({e["variant"] for e in a.encoders})
    variants = list(dict.fromkeys([e["variant"] for e in encs] + list(rvars))) or ["original"]  # topology only
    labels = D.read_label_csv() if is_period(a.task) else None
    log(f"{a.task}: {len(ids_all)} frames, splits {a.splits}, n {a.n_train}, variants {variants}, "
        f"{len(encs)} encoders, random seeds {a.random_seeds} on {rvars}, device {device}")
    for variant in variants:
        frames = load_frames(a, ids_all, variant)
        targets = D.period_targets(frames, a.labels) if is_period(a.task) else None
        base = {"variant": variant, "commit": commit}
        if a.topology and tp_sets:
            feats = topology_features(a, frames, ids_all)
            run_block(a, sink, dict(base, config="topology", group="topology", seed="", input_norm="raw"),
                      feats, frames, targets, labels, splits, tp_sets, a.n_train)
        for e in (e for e in encs if e["variant"] == variant):
            if lat_sets and all(sink.has(variant=variant, config=e["name"], seed="", feature_set=f, split=k, n_train=n)
                                for f in lat_sets for k in a.splits for n in a.n_train):
                log(f"{e['name']}: all rows present")
                continue
            try:
                arch, consts, rho, state, info = run_d0.resolve_encoder(SimpleNamespace(encoder=e["path"],
                                                                                        variant=variant), device)
            except SystemExit as err:
                log(f"SKIP {e['name']}: {err}")
                continue
            meta = dict(base, config=e["name"], group=group_of(e["name"]), seed="", input_norm="encoder norm_dict",
                        encoder=e["path"], encoder_md5=info["encoder_md5"], ckpt_epoch=ckpt_epoch(e["path"]),
                        pretrain_mask_rate=info.get("pretrain_mask_rate"), pretrain_masking=info.get("pretrain_masking"))
            log(f"{e['name']}: {e['path']} (epoch {meta['ckpt_epoch']}, mask {meta['pretrain_mask_rate']})")
            kparts = [a.task, variant, info["encoder_md5"], consts, rho, a.feat_dtype, a.edge_fix,
                      R.ids_sha256(ids_all)]
            if a.pool != a.task:  # tri graphs differ from v1; v1 cache keys stay as they were
                kparts.append(a.pool)
            key = cache_key(*kparts)
            path = os.path.join(a.out_root, "cache", a.task, variant, f"{e['name']}__{key}.pt")
            feats = cached_extract(a, path, frames, ids_all, variant, arch, consts, rho, state, device)
            del state
            run_block(a, sink, meta, feats, frames, targets, labels, splits, lat_sets, a.n_train)
            del feats
        if variant in rvars and lat_sets:
            run_random(a, sink, base, frames, targets, labels, splits, lat_sets, device)
        del frames
    summarize(a)


def run_random(a, sink, base, frames, targets, labels, splits, lat_sets, device):
    """Randomly initialised encoder (run_d0 scratch: DEFAULT_ARCH, T.set_seed(seed) before building),
    input constants per run as run_d0 fits them for scratch (training frames of that run)."""
    variant = base["variant"]
    arch = dict(MD.DEFAULT_ARCH)
    for seed in a.random_seeds:
        for k, (sp, va, te) in splits.items():
            by_key = {}
            for n in a.n_train:
                if all(sink.has(variant=variant, config="random", seed=seed, feature_set=f, split=k, n_train=n)
                       for f in lat_sets):
                    continue
                tr = S.train_ids(sp, n)
                ns = SimpleNamespace(scratch_input_norm=a.scratch_input_norm, input_norm_json=a.input_norm_json,
                                     variant=variant)
                consts, rho = run_d0.scratch_input_constants(ns, frames, tr)
                by_key.setdefault(cache_key(consts, rho), (consts, rho, []))[2].append(n)
            for key, (consts, rho, ns_) in by_key.items():
                ids = list(dict.fromkeys(S.train_ids(sp, max(ns_)) + va + te))
                path = None
                if is_period(a.task):
                    ck = cache_key(a.task, variant, "random", seed, consts, rho, a.feat_dtype, R.ids_sha256(ids))
                    path = os.path.join(a.out_root, "cache", a.task, variant, f"random_s{seed}__{ck}.pt")
                feats = cached_extract(a, path, frames, ids, variant, arch, consts, rho, None, device, seed=seed)
                meta = dict(base, config="random", group="random", seed=seed,
                            input_norm=f"scratch:{a.scratch_input_norm}")
                run_block(a, sink, meta, feats, frames, targets, labels, {k: (sp, va, te)}, lat_sets, ns_)
                del feats


# ------------------------------------------------------------------------------------ summary

def summarize(a):
    """Table + figure in a torch-free subprocess (matplotlib uses numpy.linalg; see the summary file)."""
    import subprocess
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "d0_ridge_probe_summary.py")
    r = subprocess.run([sys.executable, script, "--task", a.task, "--out_root", a.out_root])
    if r.returncode != 0:
        log(f"summary failed (exit {r.returncode}); rerun {script} by hand")


if __name__ == "__main__":
    main()
