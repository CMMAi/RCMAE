"""Selection on validation only, mean +- sd, paired differences, job lists."""
import json
import os
import random
import subprocess
import sys

import pytest

from d0 import summary as SM

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def rec(config, lr, seed, val, test, split=0, variant="original", n=100):
    return {"protocol": "D0", "task": "natural_period", "labels": "TxTyTtheta", "variant": variant, "config": config,
            "split": split, "n_train": n, "lr": lr, "seed": seed, "best_epoch": 3,
            "val": {"macro_R2": val, "overall_R2": val, "NRMSE": 1 - val},
            "test": {"macro_R2": test, "overall_R2": test, "NRMSE": 1 - test, "R2_Tx": test},
            "wall_min": {"train": 1.0}, "env": {"gpu": "x", "git_commit": "y"}, "encoder": None}


def records(shuffle_test=False, seed=0):
    rng = random.Random(seed)
    out = []
    # scratch best at lr 0.003, fix_M70 best at 0.01, fix_M30 below fix_M70
    base = {("scratch", 0.003): 0.90, ("scratch", 0.01): 0.85, ("fix_M70", 0.003): 0.92, ("fix_M70", 0.01): 0.94,
            ("fix_M30", 0.003): 0.91, ("fix_M30", 0.01): 0.93}
    for (c, lr), b in base.items():
        for s in range(3):
            v = b + rng.uniform(-0.002, 0.002)
            t = rng.random() if shuffle_test else v - 0.01
            out.append(rec(c, lr, s, v, t))
    return out


def test_lr_and_config_selection_on_validation():
    lr_sel = SM.select_lrs(records())
    assert lr_sel[("natural_period", "TxTyTtheta", "original", "scratch", 100)][0] == 0.003
    assert lr_sel[("natural_period", "TxTyTtheta", "original", "fix_M70", 100)][0] == 0.01
    cfg = SM.select_configs(records(), lr_sel)
    assert cfg[("natural_period", "TxTyTtheta", "original", 100)][0] == "fix_M70"


def test_selection_ignores_test_values():
    a = records()
    b = records(shuffle_test=True)
    la, lb = SM.select_lrs(a), SM.select_lrs(b)
    assert {k: v[0] for k, v in la.items()} == {k: v[0] for k, v in lb.items()}
    assert SM.select_configs(a, la)[("natural_period", "TxTyTtheta", "original", 100)][0] == \
        SM.select_configs(b, lb)[("natural_period", "TxTyTtheta", "original", 100)][0]


class Guard(dict):
    def __getitem__(self, k):
        if k == "test":
            raise AssertionError("selection read test")
        return super().__getitem__(k)


def test_selection_never_reads_test():
    g = [Guard(r) for r in records()]
    lr_sel = SM.select_lrs(g)
    SM.select_configs(g, lr_sel)


def test_summary_and_paired():
    recs = records()
    lr_sel = SM.select_lrs(recs)
    table = SM.summary_table(recs, lr_sel)
    row = next(r for r in table if r["config"] == "fix_M70")
    assert row["lr"] == 0.01 and row["n_seeds"] == 3
    vals = [r["test"]["macro_R2"] for r in recs if r["config"] == "fix_M70" and r["lr"] == 0.01]
    import numpy as np
    assert row["test.macro_R2.mean"] == pytest.approx(np.mean(vals))
    assert row["test.macro_R2.sd"] == pytest.approx(np.std(vals, ddof=1))
    paired = {p["config"]: p for p in SM.paired_differences(recs, lr_sel)}
    p = paired["fix_M70"]
    s_vals = {r["seed"]: r["test"]["macro_R2"] for r in recs if r["config"] == "scratch" and r["lr"] == 0.003}
    f_vals = {r["seed"]: r["test"]["macro_R2"] for r in recs if r["config"] == "fix_M70" and r["lr"] == 0.01}
    d = [f_vals[s] - s_vals[s] for s in range(3)]
    assert p["delta_mean"] == pytest.approx(np.mean(d)) and p["wins"] == 3 and p["pairs"] == 3


def test_paired_needs_same_variant():
    recs = records()
    for r in recs:
        if r["config"] == "scratch":
            r["variant"] = "p1b"
    lr_sel = SM.select_lrs(recs)
    assert SM.paired_differences(recs, lr_sel) == []


def test_load_records_skips_smoke(tmp_path):
    good = rec("scratch", 0.01, 0, 0.9, 0.9)
    smoke = dict(good, smoke_limit_eval=8)
    d = tmp_path / "natural_period" / "TxTyTtheta" / "original" / "scratch"
    d.mkdir(parents=True)
    json.dump(good, open(d / "split0_seed0_n100_lr0.01.json", "w"))
    json.dump(smoke, open(d / "split0_seed1_n100_lr0.01.json", "w"))
    assert len(SM.load_records(str(tmp_path))) == 1


def test_make_joblist(tmp_path):
    out = tmp_path / "list.txt"
    subprocess.check_call([sys.executable, os.path.join(REPO, "tools", "d0_make_joblist.py"), "--task", "static_nonlinear",
                           "--variant", "original", "p1b", "--config", "scratch=none", "enc=/x/*", "--splits", "0", "1",
                           "--n_train", "50", "350", "--lrs", "0.001", "--seeds", "0", "1", "--out", str(out)])
    body = [l for l in open(out) if not l.startswith("#")]
    assert len(body) == 2 * 2 * 2 * 2
    assert body[0].split() == ["static_nonlinear", "original", "scratch", "none", "TxTyTtheta", "0", "50", "0.001", "0,1"]
    r = subprocess.run([sys.executable, os.path.join(REPO, "tools", "d0_make_joblist.py"), "--task", "static_nonlinear",
                        "--variant", "original", "--config", "s=none", "--n_train", "400", "--lrs", "0.001",
                        "--out", str(out)], capture_output=True)
    assert r.returncode != 0  # nonlinear train pool is 350
