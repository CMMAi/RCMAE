"""Collect run records into tables; learning-rate / configuration selection on validation only;
mean +- sd over seeds; paired differences pretrained - scratch.

Selection rules
  lr      : for every (task, labels, variant, config, n_train), on split 0, the lr with the highest
            mean validation macro R2 over seeds;
  config  : for every (task, labels, variant, n_train), on split 0 at each config's selected lr,
            the pretrained config with the highest mean validation macro R2.
Both go through d0.metrics.select_config, which reads only record["val"]; test metrics are
tabulated for every configuration but never used to select.
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np

from d0 import metrics as M

KEY = ("task", "labels", "variant", "config", "split", "n_train", "lr", "seed")
GROUP_KEYS = ("task", "labels", "variant", "config", "split", "n_train", "lr")
SCRATCH_PREFIX = "scratch"


def load_records(root, holdout=None):
    """D0 records under root. P4 hold-out records (field "holdout") are skipped unless `holdout`
    names their group, so the main tables never mix in runs trained without the held-out frames."""
    recs = []
    for f in sorted(glob.glob(os.path.join(root, "**", "split*_seed*_n*_lr*.json"), recursive=True)):
        with open(f, encoding="utf-8") as fh:
            r = json.load(fh)
        if r.get("protocol") != "D0" or r.get("smoke_limit_eval"):
            continue
        if (r.get("holdout") or {}).get("group") != holdout:
            continue
        r["_file"] = f
        recs.append(r)
    return recs


def flat_row(r):
    row = {k: r[k] for k in KEY}
    row["kind"] = r.get("labels")
    row["best_epoch"] = r["best_epoch"]
    for part in ("val", "test") + (("test_ood",) if r.get("test_ood") else ()):
        for k, v in r[part].items():
            if isinstance(v, dict):
                if k.startswith("subset:"):
                    row[f"{part}.{k}.macro_R2"] = v.get("macro_R2")
                continue
            row[f"{part}.{k}"] = v
    row["wall_train_min"] = r["wall_min"]["train"]
    row["gpu"] = r["env"]["gpu"]
    row["git_commit"] = r["env"]["git_commit"]
    row["encoder_md5"] = (r.get("encoder") or {}).get("encoder_md5")
    ft = r.get("finetune")
    if ft:  # LP-FT / discriminative lr (run_d0 --lpft_epochs / --encoder_lr_mult); plain records add no column
        for k in ("config_base", "lpft_epochs", "lpft_lr", "encoder_lr_mult", "best_stage"):
            row[f"finetune.{k}"] = ft.get(k)
    return row


def _mean_sd(vals):
    a = np.asarray([v for v in vals if v is not None], dtype=float)
    if a.size == 0:
        return None, None, 0
    return float(a.mean()), (float(a.std(ddof=1)) if a.size > 1 else None), int(a.size)


def select_lrs(records, split=0):
    """{(task, labels, variant, config, n_train): (lr, table)} from validation only."""
    by = defaultdict(list)
    for r in records:
        if r["split"] == split:
            by[(r["task"], r["labels"], r["variant"], r["config"], r["n_train"])].append(
                {"config": r["lr"], "val": r["val"]})
    return {k: M.select_config(v) for k, v in by.items()}


def select_configs(records, lr_sel, split=0, include_scratch=False):
    """{(task, labels, variant, n_train): (config, table)} among pretrained configs at their selected lr."""
    by = defaultdict(list)
    for r in records:
        k5 = (r["task"], r["labels"], r["variant"], r["config"], r["n_train"])
        if r["split"] != split or k5 not in lr_sel or r["lr"] != lr_sel[k5][0]:
            continue
        if r["config"].startswith(SCRATCH_PREFIX) and not include_scratch:
            continue
        by[(r["task"], r["labels"], r["variant"], r["n_train"])].append({"config": r["config"], "val": r["val"]})
    return {k: M.select_config(v) for k, v in by.items()}


def summary_table(records, lr_sel, metrics=("macro_R2", "overall_R2", "NRMSE")):
    """mean +- sd over seeds per (task, labels, variant, config, split, n_train) at the selected lr."""
    by = defaultdict(list)
    for r in records:
        k5 = (r["task"], r["labels"], r["variant"], r["config"], r["n_train"])
        if k5 in lr_sel and r["lr"] == lr_sel[k5][0]:
            by[(r["task"], r["labels"], r["variant"], r["config"], r["split"], r["n_train"], r["lr"])].append(r)
    rows = []
    for k, rs in sorted(by.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        row = dict(zip(GROUP_KEYS, k))
        row["n_seeds"] = len(rs)
        groups = [g for g in rs[0]["test"] if g.startswith("R2_") and not g.startswith("R2_col_")]
        for part in ("val", "test"):
            for m in list(metrics) + (groups if part == "test" else []):
                mu, sd, _ = _mean_sd([x[part].get(m) for x in rs])
                row[f"{part}.{m}.mean"], row[f"{part}.{m}.sd"] = mu, sd
        for sub in ("subset:degenerate", "subset:non_degenerate"):
            if sub in rs[0]["test"]:
                mu, sd, _ = _mean_sd([x["test"][sub]["macro_R2"] for x in rs])
                row[f"test.{sub}.macro_R2.mean"], row[f"test.{sub}.macro_R2.sd"] = mu, sd
        rows.append(row)
    return rows


def paired_differences(records, lr_sel, metric="macro_R2", part="test"):
    """Delta = pretrained - scratch, paired by (task, labels, variant, split, n_train, seed), each at its
    selected lr. Returns rows with mean, sd, wins / pairs."""
    at = {}
    for r in records:
        k5 = (r["task"], r["labels"], r["variant"], r["config"], r["n_train"])
        if k5 in lr_sel and r["lr"] == lr_sel[k5][0]:
            at[(r["task"], r["labels"], r["variant"], r["config"], r["split"], r["n_train"], r["seed"])] = r[part][metric]
    scratch = {k: v for k, v in at.items() if k[3].startswith(SCRATCH_PREFIX)}
    diffs = defaultdict(list)
    for k, v in at.items():
        if k[3].startswith(SCRATCH_PREFIX):
            continue
        sk = (k[0], k[1], k[2], SCRATCH_PREFIX, k[4], k[5], k[6])
        if sk in scratch and v is not None and scratch[sk] is not None:
            diffs[(k[0], k[1], k[2], k[3], k[5])].append((k[4], k[6], v - scratch[sk]))
    rows = []
    for (task, labels, variant, config, n), ds in sorted(diffs.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        d = [x[2] for x in ds]
        mu, sd, n_pairs = _mean_sd(d)
        rows.append({"task": task, "labels": labels, "variant": variant, "config": config, "n_train": n,
                     "metric": f"{part}.{metric}", "delta_mean": mu, "delta_sd": sd,
                     "wins": int(sum(x > 0 for x in d)), "pairs": n_pairs,
                     "splits": sorted({x[0] for x in ds})})
    return rows


# ---------------------------------------------------------------- 15-story OOD test (only when asked)
OOD15F_METRICS = ("macro_R2", "R2_Tx", "R2_Ty", "R2_Ttheta", "overall_R2", "NRMSE")


def load_ood15f(records, eval_root=None):
    """{KEY tuple: (test_ood15f metrics, source)} for the given main records. Metrics come from the
    record itself (run_d0 --ood15f) or, failing that, from tools/d0_eval_ood15f.py outputs under
    eval_root (protocol "D0-ood15f-eval", matched by KEY and the source record's md5)."""
    from d0 import record as R
    ev = {}
    if eval_root:
        for f in sorted(glob.glob(os.path.join(eval_root, "**", "split*_seed*_n*_lr*.json"), recursive=True)):
            with open(f, encoding="utf-8") as fh:
                e = json.load(fh)
            if e.get("protocol") == "D0-ood15f-eval":
                ev[(tuple(e[k] for k in KEY), e["source_record_md5"])] = e
    out = {}
    for r in records:
        k = tuple(r[x] for x in KEY)
        if r.get("test_ood15f"):
            out[k] = (r["test_ood15f"], "in-run")
        elif ev and "_file" in r:
            e = ev.get((k, R.md5_file(r["_file"])))
            if e is not None:
                out[k] = (e["test_ood15f"], "eval-only")
    return out


def ood15f_rows(records, ood):
    """One row per run that has OOD-15F metrics (results-style)."""
    rows = []
    for r in records:
        k = tuple(r[x] for x in KEY)
        if k not in ood:
            continue
        m, src = ood[k]
        row = dict(zip(KEY, k))
        row["source"] = src
        row["val.macro_R2"] = r["val"]["macro_R2"]
        row["test.macro_R2"] = r["test"]["macro_R2"]
        for name, v in m.items():
            if isinstance(v, dict):
                if name.startswith("subset:"):
                    row[f"test_ood15f.{name}.macro_R2"] = v.get("macro_R2")
                continue
            row[f"test_ood15f.{name}"] = v
        rows.append(row)
    return rows


def ood15f_table(records, lr_sel, ood, metrics=OOD15F_METRICS):
    """mean +- sd over seeds at the lr selected on validation (lr_sel from select_lrs: test and
    OOD metrics play no part in the selection); ID test macro R2 alongside for comparison."""
    by = defaultdict(list)
    for r in records:
        k5 = (r["task"], r["labels"], r["variant"], r["config"], r["n_train"])
        k = tuple(r[x] for x in KEY)
        if k5 in lr_sel and r["lr"] == lr_sel[k5][0] and k in ood:
            by[(r["task"], r["labels"], r["variant"], r["config"], r["split"], r["n_train"], r["lr"])].append((r, ood[k][0]))
    rows = []
    for k, rs in sorted(by.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        row = dict(zip(GROUP_KEYS, k))
        row["n_seeds"] = len(rs)
        mu, sd, _ = _mean_sd([r["test"]["macro_R2"] for r, _ in rs])
        row["test.macro_R2.mean"], row["test.macro_R2.sd"] = mu, sd
        for m in metrics:
            mu, sd, _ = _mean_sd([o.get(m) for _, o in rs])
            row[f"test_ood15f.{m}.mean"], row[f"test_ood15f.{m}.sd"] = mu, sd
        rows.append(row)
    return rows
