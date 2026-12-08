"""15-story out-of-distribution test set for the natural-period task (evaluation only).

Pretraining and every downstream pool hold 11-14 story frames. This set holds 204 frames with
15 stories from two raw folders (RC_fixed_100DBE_dynamic: 98, full_100DBE_515_dynamic: 106; one
frame, full_100DBE_515_dynamic/model503, has no graph and is excluded by the builder). It is
NEVER used for training, validation, lr selection or model selection: run_d0.py evaluates the
already selected model on it once, after the in-distribution test, and
tools/d0_eval_ood15f.py does the same from a saved checkpoint.

Layout (read-only):
  <root>/original/<folder>/<modelN>/structure_graph_NodeAsNode.pt
  <root>/corrected/<folder>/<modelN>/structure_graph_NodeAsNode.pt
  <root>/p1b_rebar/<folder>/<modelN>/rebar.pt          (meta.dataset = folder, meta.model = modelN)
  <root>/labels/natural_period_ood15F_TxTyTtheta.csv           (no-PH modal rerun; REPORTED target)
  <root>/labels/natural_period_ood15F_TxTyTtheta_PHreport.csv  (archived PH reports; cross-check only)
  <root>/splits/pool.json                                       (manifest)
  root: --ood15f_root, else $D0_OOD15F_ROOT, else LOCAL_ROOT (cluster copy: HPC_ROOT).

Frame ids are "<folder>/<modelN>" (the CSV column `key`, not `id`): modelN repeats between the
two folders and with the period pool, so a bare modelN is ambiguous. The "/" also keeps every OOD
id disjoint from the pool ids (bare modelN) by construction; the runner asserts it anyway.

Targets: the no-PH CSV, i.e. the same modelling as the period pool labels (the pool graphs were
generated from no-PH modal runs). The stored graph y of these frames comes from the PH reports,
so the per-frame consistency checks are: PH CSV vs graph y, rel. 1e-4 (the usual D0 check), and
no-PH CSV vs graph y, rel. 1e-3 (largest observed difference 0.047 %).

Normalisation: the training constants of the run (encoder norm_dict or the scratch train fit),
never refitted and never clipped. 15 stories push some inputs past the training maxima (story
index up to 16, column length up to 5210 > 4870); out_of_range() records how much.
"""
import csv
import hashlib
import json
import os

import numpy as np
import torch

from d0 import data as D
from d0 import normalization as N
from d0 import pools
from d0 import variants as V

NAME = "ood15f"
TASK = "natural_period"
MANIFEST_TASK = "natural_period_ood_15F"
SUBFOLDERS = ("RC_fixed_100DBE_dynamic", "full_100DBE_515_dynamic")
GRAPH_FILE = "structure_graph_NodeAsNode.pt"
N_FRAMES = 204
LOCAL_ROOT = "/path/to/d0_data/ood_15F"
HPC_ROOT = "/path/to/datasets/d0_ood_15F"
LABEL_CSV = "labels/natural_period_ood15F_TxTyTtheta.csv"
LABEL_CSV_PH = "labels/natural_period_ood15F_TxTyTtheta_PHreport.csv"
MANIFEST = "splits/pool.json"
RTOL_PH = 1e-4
RTOL_NOPH = 1e-3
TARGET_NOTE = ("no-PH CSV (same modelling as the period pool); graph y = PH reports, checked against the "
               f"PH CSV at rtol {RTOL_PH:g} and against the no-PH CSV at rtol {RTOL_NOPH:g}")


def default_root():
    return os.environ.get("D0_OOD15F_ROOT", LOCAL_ROOT)


# ---------------------------------------------------------------- ids
def make_key(folder, model):
    return f"{folder}/{model}"


def split_key(key):
    """'<folder>/<modelN>' -> (folder, modelN); anything else is an error."""
    parts = str(key).split("/")
    if len(parts) != 2 or parts[0] not in SUBFOLDERS:
        raise ValueError(f"OOD-15F frame id must be '<folder>/<modelN>' with folder in {SUBFOLDERS}, got {key!r}")
    pools.id_number(parts[1])
    return parts[0], parts[1]


def sort_keys(keys):
    def k(key):
        f, m = split_key(key)
        return SUBFOLDERS.index(f), pools.id_number(m)
    return sorted(keys, key=k)


def keys_sha256(keys):
    return hashlib.sha256(json.dumps(list(keys), separators=(",", ":")).encode("utf-8")).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- manifest / paths
def load_manifest(root):
    p = os.path.join(str(root), MANIFEST)
    with open(p, encoding="utf-8") as f:
        man = json.load(f)
    if man.get("task") != MANIFEST_TASK:
        raise ValueError(f"{p} belongs to {man.get('task')!r}, expected {MANIFEST_TASK}")
    return man


def manifest_keys(man):
    keys = list(man["frames"])
    for key in keys:
        f, m = split_key(key)
        rec = man["frames"][key]
        if rec.get("subfolder", f) != f or rec.get("id", m) != m:
            raise ValueError(f"manifest entry {key} says {rec.get('subfolder')}/{rec.get('id')}")
    if len(keys) != N_FRAMES or len(set(keys)) != len(keys):
        raise ValueError(f"OOD-15F manifest has {len(keys)} frames ({len(set(keys))} distinct), expected {N_FRAMES}")
    return sort_keys(keys)


def graph_path(root, variant, key):
    f, m = split_key(key)
    sub = "corrected" if variant == "corrected" else "original"  # p1b is built from the original graphs
    if variant not in V.VARIANTS:
        raise ValueError(f"variant must be one of {V.VARIANTS}")
    return os.path.join(str(root), sub, f, m, GRAPH_FILE)


def sidecar_path(root, key):
    f, m = split_key(key)
    return os.path.join(str(root), "p1b_rebar", f, m, "rebar.pt")


# ---------------------------------------------------------------- frames
def load_sidecar(root, key, n_nodes, edge_index):
    """Same identity checks as d0.variants.load_sidecar, with meta.dataset = the frame's folder."""
    f, m = split_key(key)
    p = sidecar_path(root, key)
    if not os.path.exists(p):
        raise FileNotFoundError(f"no P1b sidecar for OOD-15F {key}: {p}")
    side = torch.load(p, weights_only=False)
    meta = side["meta"]
    e = int(edge_index.shape[1])
    if meta["model"] != m or meta["dataset"] != f:
        raise ValueError(f"sidecar {p} belongs to {meta['dataset']}/{meta['model']}")
    if (meta["num_nodes"], meta["num_edges"]) != (n_nodes, e):
        raise ValueError(f"sidecar {p}: N/E {meta['num_nodes']}/{meta['num_edges']} != graph {n_nodes}/{e}")
    if meta["edge_index_sha256"] != V.edge_index_sha256(edge_index):
        raise ValueError(f"sidecar {p}: edge order differs from the graph")
    re_, rf = side["rebar_edge"], side["rebar_face"]
    if tuple(re_.shape) != (e, 3) or tuple(rf.shape) != (n_nodes, 18):
        raise ValueError(f"sidecar {p}: unexpected shapes")
    return re_.float(), rf.float()


def load_frame(root, key, variant):
    """D0 Frame (fid = key) with the same checks as d0.data.load_frame."""
    p = graph_path(root, variant, key)
    g = torch.load(p, weights_only=False)
    if g.x.shape[1] != 73 or g.edge_attr.shape[1] != 11:
        raise ValueError(f"{p}: expected 73 / 11 columns, got {g.x.shape[1]} / {g.edge_attr.shape[1]}")
    y = g.y[:, :3]
    if not torch.allclose(y, y[:1].expand_as(y)):
        raise ValueError(f"{p}: periods differ across nodes")
    side = load_sidecar(root, key, int(g.x.shape[0]), g.edge_index) if variant == "p1b" else None
    return D.Frame(key, g.x.float().clone(), g.edge_index.clone(), g.edge_attr.float().clone(),
                   y[0].float().clone(), side)


def load_frames(root, keys, variant, log=None):
    out = {}
    for k, key in enumerate(keys):
        out[key] = load_frame(root, key, variant)
        if log and (k + 1) % 100 == 0:
            log(f"OOD-15F: loaded {k + 1}/{len(keys)} frames")
    return out


# ---------------------------------------------------------------- labels
def read_labels(path):
    """{key: row} keyed by the CSV column `key` ('<folder>/<modelN>'), NOT `id` (which repeats)."""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        key = r["key"]
        fo, m = split_key(key)
        if r.get("subfolder", fo) != fo or r.get("id", m) != m:
            raise ValueError(f"{path}: row {key} has subfolder/id {r.get('subfolder')}/{r.get('id')}")
        if key in out:
            raise ValueError(f"{path}: duplicate key {key}")
        out[key] = r
    return out


def _check_perm(key, t, graph_y, rtol, what):
    a, b = torch.sort(t).values, torch.sort(graph_y).values
    if not torch.allclose(a, b, rtol=rtol, atol=0):
        raise ValueError(f"OOD-15F {key}: {what} {t.tolist()} is not a permutation of graph periods "
                         f"{graph_y.tolist()} (rtol {rtol:g})")
    return float(((a - b).abs() / b.abs()).max())


def targets(frames, label_set, rows, rows_ph):
    """({key: tensor [3]} reported targets from the no-PH table, check summary).
    Every frame is checked against its graph y: PH table at RTOL_PH, no-PH table at RTOL_NOPH."""
    names = D.PERIOD_LABEL_SETS[label_set]
    out, dev_ph, dev_noph, dev_tables = {}, 0.0, 0.0, 0.0
    for key, fr in frames.items():
        if key not in rows or key not in rows_ph:
            raise KeyError(f"OOD-15F {key}: missing from the label tables")
        t = torch.tensor([float(rows[key][k]) for k in names], dtype=torch.float32)
        t_ph = torch.tensor([float(rows_ph[key][k]) for k in names], dtype=torch.float32)
        dev_ph = max(dev_ph, _check_perm(key, t_ph, fr.y_graph, RTOL_PH, "PH label table"))
        dev_noph = max(dev_noph, _check_perm(key, t, fr.y_graph, RTOL_NOPH, "no-PH label table"))
        dev_tables = max(dev_tables, float(((t - t_ph).abs() / t_ph.abs()).max()))
        out[key] = t
    return out, {"max_rel_dev_PH_vs_graph": dev_ph, "max_rel_dev_noPH_vs_graph": dev_noph,
                 "max_rel_dev_noPH_vs_PH": dev_tables}


# ---------------------------------------------------------------- out-of-range record
def out_of_range(frames, keys, consts, variant, rho=None):
    """How far the OOD inputs go past the training constants (values are NOT clipped).
    Per input group: fraction of node cells with |raw| > constant (= normalised |v| > 1) and the
    largest normalised |v|; the same for the 11 edge columns and, for p1b, the rho ratios."""
    groups, cnt_all, n_all = {}, 0, 0
    frames_any = 0
    edge_cnt, edge_n, edge_max = 0, 0, 0.0
    es = torch.tensor([float(consts[k]) for k in N.EDGE_KEYS], dtype=torch.float64)
    for k in N.INPUT_KEYS:
        groups[k] = {"constant": float(consts[k]), "n_over": 0, "n_cells": 0, "max_norm_abs": 0.0}
    for key in keys:
        fr = frames[key]
        x = fr.x.double().abs()
        any_over = False
        for k, cols in N.NODE_COLS.items():
            v = x[:, cols] / float(consts[k])
            n_over = int((v > 1).sum())
            g = groups[k]
            g["n_over"] += n_over
            g["n_cells"] += int(v.numel())
            g["max_norm_abs"] = max(g["max_norm_abs"], float(v.max()))
            cnt_all += n_over
            n_all += int(v.numel())
            any_over = any_over or n_over > 0
        e = fr.edge_attr.double().abs() / es[None, :]
        edge_cnt += int((e > 1).sum())
        edge_n += int(e.numel())
        edge_max = max(edge_max, float(e.max()))
        any_over = any_over or bool((e > 1).any())
        frames_any += int(any_over)
    for g in groups.values():
        g["frac_over"] = g["n_over"] / g["n_cells"] if g["n_cells"] else 0.0
    out = {"note": "fraction of input cells beyond the training constants (normalised |v| > 1); not clipped",
           "node_frac_over": cnt_all / max(n_all, 1), "edge_frac_over": edge_cnt / max(edge_n, 1),
           "edge_max_norm_abs": edge_max, "frames_with_any_over": frames_any, "n_frames": len(keys),
           "groups": groups}
    if variant == "p1b" and rho is not None:
        rr = {}
        for name, sel in (("rho_col", slice(0, 1)), ("rho_beam", slice(1, 3))):
            n_over, n, mx = 0, 0, 0.0
            for key in keys:
                re_ = frames[key].side[0][:, sel].double().abs() / float(rho[name])
                n_over += int((re_ > 1).sum())
                n += int(re_.numel())
                mx = max(mx, float(re_.max()))
            rr[name] = {"constant": float(rho[name]), "frac_over": n_over / max(n, 1), "max_norm_abs": mx}
        out["rho_edge"] = rr
    return out


# ---------------------------------------------------------------- one-call preparation
def prepare(root, variant, label_set, consts, rho, target_scales, pool_ids=(), frames=None, log=None):
    """Everything the runner / the eval-only tool needs to evaluate one model on the OOD-15F set:
    dict(ds, keys, subsets, meta). `consts`, `rho`, `target_scales` are the run's training constants.
    `pool_ids`: the ids of the run's train / val / test frames (asserted disjoint)."""
    man = load_manifest(root)
    keys = manifest_keys(man)
    clash = set(keys) & set(pool_ids)
    if clash:
        raise RuntimeError(f"OOD-15F ids overlap the run's pool ids: {sorted(clash)[:5]}")
    if frames is None:
        frames = load_frames(root, keys, variant, log=log)
    lab = os.path.join(str(root), LABEL_CSV)
    lab_ph = os.path.join(str(root), LABEL_CSV_PH)
    rows, rows_ph = read_labels(lab), read_labels(lab_ph)
    if set(rows) != set(keys) or set(rows_ph) != set(keys):
        raise ValueError("OOD-15F label tables and manifest list different frames")
    tg, checks = targets(frames, label_set, rows, rows_ph)
    ds = D.build_graph_dataset(frames, keys, tg, consts, variant, rho, target_scales)
    subsets = {"degenerate": np.array([rows[k]["degenerate"] == "True" for k in keys]),
               SUBFOLDERS[0]: np.array([split_key(k)[0] == SUBFOLDERS[0] for k in keys])}
    Y = np.stack([tg[k].numpy() for k in keys]).astype(np.float64)
    s = np.asarray(target_scales, dtype=np.float64)
    meta = {
        "name": NAME, "root": os.path.abspath(str(root)), "id_scheme": "<folder>/<modelN> (label CSV column 'key')",
        "n_frames": len(keys), "n_per_folder": {f: sum(split_key(k)[0] == f for k in keys) for f in SUBFOLDERS},
        "ids_sha256": keys_sha256(keys), "manifest_sha256": file_sha256(os.path.join(str(root), MANIFEST)),
        "labels": LABEL_CSV, "labels_sha256": file_sha256(lab), "labels_check": LABEL_CSV_PH,
        "labels_check_sha256": file_sha256(lab_ph), "target_note": TARGET_NOTE, "label_checks": checks,
        "target_frac_over_train_scale": float((np.abs(Y) > s[None, :]).mean()),
        "target_max_over_train_scale": float((np.abs(Y) / s[None, :]).max()),
        "input_out_of_range": out_of_range(frames, keys, consts, variant, rho),
        "subsets": {"degenerate": int(subsets["degenerate"].sum()), SUBFOLDERS[0]: int(subsets[SUBFOLDERS[0]].sum())},
        "use": "evaluation only; never used for training, validation, lr or model selection",
    }
    return {"ds": ds, "keys": keys, "subsets": subsets, "meta": meta}
