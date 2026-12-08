"""Evaluate finished natural-period D0 runs on the 15-story OOD test set from their saved
checkpoints (no retraining; see d0/ood15f.py).

run_d0.py saves, next to every record split<k>_seed<s>_n<n>_lr<lr>.json, the selected epoch's
weights as <same name>.pt ({"model": state_dict, "epoch": best_epoch}; --save_ckpt, default true).
The record holds everything else needed to rebuild the model exactly: arch, head sizes, variant,
target names and groups, and the training constants (input constants, rho, target scales). This
tool rebuilds the model, loads the weights and evaluates once on the 204 OOD-15F frames with those
constants. Record files are never modified: each result goes to
<out_root>/<record path relative to --root>, with protocol "D0-ood15f-eval" (so the main
d0_summarize tables never read it; `d0_summarize.py --ood15f --ood15f_eval_root <out_root>` does).

Check (default on, --verify_id_test): the in-distribution test set of the record's split is
predicted again from the checkpoint and its metrics are compared with record["test"]; the
largest absolute difference is stored (GPU kernels can differ by ~1e-6).

usage:
  python tools/d0_eval_ood15f.py --root results_d0 --out_root results_d0_ood15f \
      [--glob 'natural_period/TxTyTtheta/*/*/split0_*.json'] [--ood15f_root <dir>] [--device auto]
Already evaluated records are skipped (delete nothing; a new --out_root starts afresh).
Data roots for --verify_id_test: --graph_root / --corrected_root / --rebar_root or the D0_* variables.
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
from d0 import data as D  # noqa: E402
from d0 import holdout as H  # noqa: E402
from d0 import models as MD  # noqa: E402
from d0 import ood15f as O15  # noqa: E402
from d0 import pools  # noqa: E402
from d0 import record as R  # noqa: E402
from d0 import splits as S  # noqa: E402
from d0 import trainer as T  # noqa: E402
from d0 import variants as V  # noqa: E402
from Utils.training import check_output_root, str2bool  # noqa: E402

PROTOCOL = "D0-ood15f-eval"
KEYS = ("task", "labels", "variant", "config", "split", "n_train", "lr", "seed", "freeze_encoder")
SCALAR_METRICS = ("macro_R2", "overall_R2", "NRMSE", "mse_norm")


def log(msg):
    print(f"{time.strftime('%m/%d %H:%M:%S')} {msg}", flush=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results_d0", help="run_d0 --out_root holding the records")
    ap.add_argument("--glob", default="natural_period/**/split*_seed*_n*_lr*.json", help="records, relative to --root")
    ap.add_argument("--out_root", default="results_d0_ood15f")
    ap.add_argument("--ood15f_root", default=None, help=f"default $D0_OOD15F_ROOT, else {O15.LOCAL_ROOT}")
    ap.add_argument("--verify_id_test", type=str2bool, default=True)
    ap.add_argument("--graph_root", default=os.environ.get("D0_GRAPH_ROOT", "/path/to/graphs"))
    ap.add_argument("--corrected_root", default=os.environ.get("D0_CORRECTED_ROOT",
                    "/path/to/corrected_graphs"))
    ap.add_argument("--rebar_root", default=os.environ.get("D0_REBAR_ROOT",
                    "/path/to/rebar_sidecars"))
    ap.add_argument("--eval_batch_size", type=int, default=64)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    a.ood15f_root = a.ood15f_root or O15.default_root()
    return a


def find_records(root, pattern):
    out = []
    for f in sorted(glob.glob(os.path.join(root, pattern), recursive=True)):
        with open(f, encoding="utf-8") as fh:
            r = json.load(fh)
        if r.get("protocol") != "D0" or r.get("task") != "natural_period" or r.get("smoke_limit_eval"):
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
    """The record's model with the selected epoch's weights (strict load)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ck.get("epoch") != rec["best_epoch"]:
        raise ValueError(f"{ckpt_path}: checkpoint epoch {ck.get('epoch')} != record best_epoch {rec['best_epoch']}")
    nd, ed = V.DIMS[rec["variant"]]
    gae = MD.build_autoencoder(nd, ed, rec["arch"], device, None)
    model = MD.build_period_model(gae, rec["arch"], rec["recipe"]["hidden_dims"], len(rec["target_names"]),
                                  rec["freeze_encoder"], device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    return model


def problem(rec):
    """Context dict run_d0.physical_metrics / evaluate_test_once need."""
    return {"scales": target_scale_vector(rec), "groups": {g: list(c) for g, c in rec["target_groups"].items()},
            "names": rec["target_names"]}


def evaluate(model, data, P, subsets, a, device):
    pt, tt, mt = T.predict_all(model, data, run_d0.period_step, a.eval_batch_size, device)
    return run_d0.physical_metrics(pt, tt, P["scales"], P["groups"], P["names"], mt, subsets)


def id_test_check(rec, model, P, a, device, cache=None):
    """Re-predict the record's in-distribution test set; max |metric - record metric|."""
    hold = (rec.get("holdout") or {}).get("group")
    split = H.load_holdout_split("natural_period", hold, rec["split"]) if hold else S.load_split("natural_period", rec["split"])
    if split["sha256"] != rec["split_sha256"]:
        return {"ok": False, "reason": "split file differs from the record's split_sha256"}
    te = list(split["test"])
    if R.ids_sha256(te) != rec["ids_sha256"]["test"]:
        return {"ok": False, "reason": "test ids differ from the record"}
    roots = {"original": a.graph_root, "corrected": a.corrected_root, "rebar": a.rebar_root}
    ck = (rec["variant"], rec["split_sha256"])
    cache = {} if cache is None else cache
    if ck not in cache:
        cache.clear()  # keep one test set in memory
        cache[ck] = D.load_frames("natural_period", te, rec["variant"], roots)
    frames = cache[ck]
    tg = D.period_targets(frames, rec["labels"])
    cons = rec["normalization"]
    data = D.build_graph_dataset(frames, te, tg, cons["input"], rec["variant"], cons["rho"], P["scales"])
    m = evaluate(model, data, P, {}, a, device)
    keys = [k for k in rec["test"] if not isinstance(rec["test"][k], dict) and k.startswith(("R2_", "NRMSE", "macro", "overall", "mse"))]
    diffs = {k: abs(m[k] - rec["test"][k]) for k in keys if m.get(k) is not None and rec["test"][k] is not None}
    mx = max(diffs.values())
    return {"ok": mx < 1e-4, "max_abs_metric_diff": mx, "n_test": len(te), "macro_R2_recomputed": m["macro_R2"]}


def main(argv=None):
    a = parse_args(argv)
    check_output_root(a.out_root, ROOT)
    device = ("cuda:0" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    recs = find_records(a.root, a.glob)
    log(f"{len(recs)} natural-period records under {a.root}")
    id_cache = {}
    raw_cache = {}  # variant -> OOD frames (raw; normalised per record with its own constants)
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
        v = rec["variant"]
        if v not in raw_cache:
            man = O15.load_manifest(a.ood15f_root)
            raw_cache[v] = O15.load_frames(a.ood15f_root, O15.manifest_keys(man), v, log=log)
        model = rebuild_model(rec, ck, device)
        P = problem(rec)
        cons = rec["normalization"]
        pool_ids = list(pools.subfolder_map("natural_period"))  # every frame of the period pool
        o = O15.prepare(a.ood15f_root, v, rec["labels"], cons["input"], cons["rho"], P["scales"], pool_ids,
                        frames=raw_cache[v])
        data = o["ds"]
        if device != "cpu":
            data = [g.to(device) for g in data]
        res = evaluate(model, data, P, o["subsets"], a, device)
        chk = id_test_check(rec, model, P, a, device, id_cache) if a.verify_id_test else None
        if chk is not None and not chk["ok"]:
            log(f"WARNING {rel}: ID test check failed: {chk}")
        R.write_json_atomic(out, {
            "protocol": PROTOCOL, **{k: rec[k] for k in KEYS}, "holdout": rec.get("holdout"),
            "source_record": os.path.abspath(f), "source_record_md5": R.md5_file(f), "checkpoint_md5": R.md5_file(ck),
            "best_epoch": rec["best_epoch"], "encoder": rec.get("encoder"), "source_git_commit": rec["env"]["git_commit"],
            "ood15f": o["meta"], "test_ood15f": res, "id_test_check": chk, "env": env,
        })
        n_done += 1
        log(f"{rel}: OOD-15F macroR2 {res['macro_R2']:.4f}" + (f" | ID check max diff {chk.get('max_abs_metric_diff', float('nan')):.2e}" if chk else ""))
    log(f"done: {n_done} evaluated")


if __name__ == "__main__":
    main()
