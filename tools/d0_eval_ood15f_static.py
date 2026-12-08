"""Evaluate finished static D0 runs (--static_labels tri) on their 15-story OOD test set from the
saved checkpoints (no retraining; see d0/ood15f_static.py). The static counterpart of
tools/d0_eval_ood15f.py (natural period), which is unchanged.

run_d0.py saves the selected epoch's weights next to every record as <record>.pt. The record holds
the arch, head sizes, variant, edge alignment flag, target names / groups and the training constants
(input constants, rho, target scales, load_scale_kgf). This tool rebuilds the model, loads the
weights and evaluates once on the 15-story set of the record's pool with those constants. Records
are never modified: each result goes to <out_root>/<record path relative to --root>, protocol
"D0-ood15f-static-eval".

Check (default on, --verify_id_test): the in-distribution test set of the record's split is
predicted again from the checkpoint and its metrics are compared with record["test"].

usage:
  python tools/d0_eval_ood15f_static.py --root results_d0 --out_root results_d0_ood15f_static \
      [--glob 'static_linear/static_tri/*/*/split0_*.json'] [--device auto]
Data roots: --graph_root / --corrected_root / --rebar_root or D0_GRAPH_ROOT / D0_CORRECTED_ROOT /
D0_REBAR_ROOT, pointing at the tri package (d0_downstream_static_tri).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("OMP_NUM_THREADS", "4")

import run_d0  # noqa: E402
from d0 import holdout as H  # noqa: E402
from d0 import models as MD  # noqa: E402
from d0 import ood15f_static as OS15  # noqa: E402
from d0 import pools  # noqa: E402
from d0 import record as R  # noqa: E402
from d0 import splits as S  # noqa: E402
from d0 import static as ST  # noqa: E402
from d0 import trainer as T  # noqa: E402
from d0 import variants as V  # noqa: E402
from Utils.training import check_output_root, str2bool  # noqa: E402

PROTOCOL = "D0-ood15f-static-eval"
KEYS = ("task", "labels", "static_labels", "pool", "variant", "config", "split", "n_train", "lr", "seed",
        "freeze_encoder")


def log(msg):
    print(f"{time.strftime('%m/%d %H:%M:%S')} {msg}", flush=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results_d0", help="run_d0 --out_root holding the records")
    ap.add_argument("--glob", default="static_*/static_tri*/**/split*_seed*_n*_lr*.json", help="records, relative to --root")
    ap.add_argument("--out_root", default="results_d0_ood15f_static")
    ap.add_argument("--verify_id_test", type=str2bool, default=True)
    ap.add_argument("--graph_root", default=os.environ.get("D0_GRAPH_ROOT", "/path/to/graphs"))
    ap.add_argument("--corrected_root", default=os.environ.get("D0_CORRECTED_ROOT",
                    "/path/to/corrected_graphs"))
    ap.add_argument("--rebar_root", default=os.environ.get("D0_REBAR_ROOT",
                    "/path/to/rebar_sidecars"))
    ap.add_argument("--eval_batch_size", type=int, default=64)
    ap.add_argument("--device", default="auto")
    return ap.parse_args(argv)


def find_records(root, pattern):
    out = []
    for f in sorted(glob.glob(os.path.join(root, pattern), recursive=True)):
        with open(f, encoding="utf-8") as fh:
            r = json.load(fh)
        if (r.get("protocol") != "D0" or r.get("task") not in pools.STATIC_TASKS or r.get("smoke_limit_eval")
                or r.get("pool") not in pools.OOD15F_OF):
            continue
        out.append((f, r))
    return out


def target_scale_vector(rec):
    s = np.zeros(len(rec["target_names"]))
    for g, cols in rec["target_groups"].items():
        s[cols] = float(rec["normalization"]["target_scales"][g])
    if (s <= 0).any():
        raise ValueError("record has a target column without a scale")
    return s


def rebuild_model(rec, ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ck.get("epoch") != rec["best_epoch"]:
        raise ValueError(f"{ckpt_path}: checkpoint epoch {ck.get('epoch')} != record best_epoch {rec['best_epoch']}")
    nd, ed = V.DIMS[rec["variant"]]
    gae = MD.build_autoencoder(nd, ed, rec["arch"], device, None)
    model = ST.build_static_model(gae, rec["arch"], rec["recipe"]["hidden_dims"], rec["freeze_encoder"], device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    return model


def problem(rec):
    return {"scales": target_scale_vector(rec), "groups": {g: list(c) for g, c in rec["target_groups"].items()},
            "names": rec["target_names"]}


def evaluate(model, data, P, a, device):
    if device != "cpu":
        data = [g.to(device) for g in data]
    pt, tt, mt = T.predict_all(model, data, ST.static_step, a.eval_batch_size, device)
    return run_d0.physical_metrics(pt, tt, P["scales"], P["groups"], P["names"], mt)


def id_test_check(rec, model, P, roots, a, device):
    hold = (rec.get("holdout") or {}).get("group")
    pool = rec["pool"]
    split = H.load_holdout_split(pool, hold, rec["split"]) if hold else S.load_split(pool, rec["split"])
    if split["sha256"] != rec["split_sha256"]:
        return {"ok": False, "reason": "split file differs from the record's split_sha256"}
    te = list(split["test"])
    if R.ids_sha256(te) != rec["ids_sha256"]["test"]:
        return {"ok": False, "reason": "test ids differ from the record"}
    frames = ST.load_static_frames(pool, te, rec["variant"], roots, edge_fix=rec["edge_fix"])
    cons = rec["normalization"]
    data = ST.build_static_dataset(frames, te, cons["input"], rec["variant"], cons["rho"], P["scales"],
                                   rec["load_scale_kgf"])
    del frames
    m = evaluate(model, data, P, a, device)
    keys = [k for k in rec["test"] if not isinstance(rec["test"][k], dict)
            and k.startswith(("R2_", "NRMSE", "macro", "overall", "mse"))]
    diffs = {k: abs(m[k] - rec["test"][k]) for k in keys if m.get(k) is not None and rec["test"][k] is not None}
    mx = max(diffs.values())
    return {"ok": mx < 1e-4, "max_abs_metric_diff": mx, "n_test": len(te), "macro_R2_recomputed": m["macro_R2"]}


def main(argv=None):
    a = parse_args(argv)
    check_output_root(a.out_root, ROOT)
    device = ("cuda:0" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    roots = {"original": a.graph_root, "corrected": a.corrected_root, "rebar": a.rebar_root}
    recs = find_records(a.root, a.glob)
    log(f"{len(recs)} static tri records under {a.root}")
    raw_cache = {}  # (pool, variant, edge_fix) -> raw OOD frames (normalised per record)
    env = R.environment()
    n_done = 0
    for f, rec in recs:
        rel = os.path.relpath(f, a.root)
        out = os.path.join(a.out_root, rel)
        ck = f[:-5] + ".pt"
        if os.path.exists(out):
            continue
        if not os.path.exists(ck):
            log(f"skip {rel}: no checkpoint")
            continue
        key = (rec["pool"], rec["variant"], rec["edge_fix"])
        if key not in raw_cache:
            raw_cache.clear()  # one OOD set in memory
            ood_pool = pools.ood15f_static_pool(rec["pool"])
            raw_cache[key] = ST.load_static_frames(ood_pool, OS15.load_ids(ood_pool), rec["variant"], roots,
                                                   edge_fix=rec["edge_fix"], log=log)
        model = rebuild_model(rec, ck, device)
        P = problem(rec)
        cons = rec["normalization"]
        o = OS15.prepare(rec["pool"], rec["variant"], roots, cons["input"], cons["rho"], P["scales"],
                         rec["load_scale_kgf"], edge_fix=rec["edge_fix"], frames=raw_cache[key])
        res = evaluate(model, o["ds"], P, a, device)
        chk = id_test_check(rec, model, P, roots, a, device) if a.verify_id_test else None
        if chk is not None and not chk["ok"]:
            log(f"WARNING {rel}: ID test check failed: {chk}")
        R.write_json_atomic(out, {
            "protocol": PROTOCOL, **{k: rec.get(k) for k in KEYS}, "holdout": rec.get("holdout"),
            "source_record": os.path.abspath(f), "source_record_md5": R.md5_file(f), "checkpoint_md5": R.md5_file(ck),
            "best_epoch": rec["best_epoch"], "encoder": rec.get("encoder"), "source_git_commit": rec["env"]["git_commit"],
            "ood15f": o["meta"], "test_ood15f": res, "id_test_check": chk, "env": env,
        })
        n_done += 1
        log(f"{rel}: OOD-15F static macroR2 {res['macro_R2']:.4f}"
            + (f" | ID check max diff {chk.get('max_abs_metric_diff', float('nan')):.2e}" if chk else ""))
    log(f"done: {n_done} evaluated")


if __name__ == "__main__":
    main()
