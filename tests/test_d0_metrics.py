"""Whole-set metrics, epoch selection, config selection."""
import inspect
import random

import numpy as np
import pytest

from d0 import metrics as M

G3 = {"Tx": [0], "Ty": [1], "Tt": [2]}


def data(n=50, c=3, seed=0):
    r = np.random.default_rng(seed)
    y = r.uniform(0.5, 2.0, (n, c))
    p = y + r.normal(0, 0.1, (n, c))
    return y, p


def test_against_hand_formulas():
    y, p = data()
    s = np.array([3.0, 2.0, 4.0])
    m = M.evaluate(y, p, G3, s)
    for k, g in enumerate(G3):
        yt, pt = y[:, k], p[:, k]
        r2 = 1 - ((pt - yt) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()
        assert m[f"R2_{g}"] == pytest.approx(r2)
        assert m[f"NRMSE_{g}"] == pytest.approx(np.sqrt(((pt - yt) ** 2).mean()) / (yt.max() - yt.min()))
        assert m[f"MAE_{g}"] == pytest.approx(np.abs(pt - yt).mean())
    assert m["macro_R2"] == pytest.approx(np.mean([m[f"R2_{g}"] for g in G3]))
    yn, pn = y / s, p / s
    assert m["overall_R2"] == pytest.approx(1 - ((pn - yn) ** 2).sum() / ((yn - yn.mean()) ** 2).sum())
    assert m["mse_norm"] == pytest.approx(((pn - yn) ** 2).mean())


def test_perfect_and_mean_predictions():
    y, _ = data()
    m = M.evaluate(y, y.copy(), G3, np.ones(3))
    assert m["macro_R2"] == 1.0 and m["NRMSE"] == 0.0 and m["mse_norm"] == 0.0
    mean = np.broadcast_to(y.mean(0), y.shape)
    assert M.evaluate(y, mean, G3, np.ones(3))["macro_R2"] == pytest.approx(0.0)


def test_group_scaling_invariance():
    y, p = data()
    a = M.evaluate(y, p, G3, np.ones(3))
    y2, p2 = y.copy(), p.copy()
    y2[:, 1] *= 1000
    p2[:, 1] *= 1000
    b = M.evaluate(y2, p2, G3, np.ones(3))
    assert b["R2_Ty"] == pytest.approx(a["R2_Ty"]) and b["NRMSE_Ty"] == pytest.approx(a["NRMSE_Ty"])


def test_mask_excludes_cells():
    y, p = data(c=4)
    mask = np.ones_like(y, dtype=bool)
    mask[::3, 2] = False
    groups = {"a": [0, 1], "b": [2, 3]}
    ref = M.evaluate(y, p, groups, np.ones(4), mask=mask)
    y2, p2 = y.copy(), p.copy()
    y2[~mask] = 1e6
    p2[~mask] = -7.0
    got = M.evaluate(y2, p2, groups, np.ones(4), mask=mask)
    for k in ref:
        assert got[k] == pytest.approx(ref[k], nan_ok=True), k
    assert got["n_valid_b"] == int(mask[:, 2:].sum())


def test_batch_independence():
    """Whole-set metric == metric from accumulated sums over batches (and != batch average)."""
    y, p = data(n=64)
    whole = M.evaluate(y, p, G3, np.ones(3))
    k = 0
    ss_res = ((p[:, k] - y[:, k]) ** 2).sum()
    parts = np.array_split(np.arange(64), 7)
    acc_res = sum(((p[i, k] - y[i, k]) ** 2).sum() for i in parts)
    assert acc_res == pytest.approx(ss_res)
    shuffled = np.random.default_rng(1).permutation(64)
    again = M.evaluate(y[shuffled], p[shuffled], G3, np.ones(3))
    assert again["macro_R2"] == pytest.approx(whole["macro_R2"])
    batch_avg = np.mean([M.r2(y[i, 0], p[i, 0]) for i in parts])
    assert abs(batch_avg - whole["R2_Tx"]) > 1e-6


def test_mse_norm_function_matches_evaluate():
    y, p = data()
    s = np.array([2.0, 3.0, 5.0])
    assert M.mse_norm(y, p, s) == pytest.approx(M.evaluate(y, p, G3, s)["mse_norm"])


def test_select_epoch_ties_and_nan():
    assert M.select_epoch([3.0, 1.0, 2.0, 1.0]) == 1
    assert M.select_epoch([float("nan"), 2.0, 2.0]) == 1
    with pytest.raises(ValueError):
        M.select_epoch([])
    assert list(inspect.signature(M.select_epoch).parameters) == ["val_losses"]


def records():
    out = []
    rng = random.Random(0)
    for cfg, base in [("scratch", 0.80), ("mask70", 0.90), ("mask30", 0.88)]:
        for s in range(5):
            out.append({"config": cfg, "seed": s, "val": {"macro_R2": base + rng.uniform(-0.01, 0.01)},
                        "test": {"macro_R2": 1.0 - base}})
    return out


def test_select_config_uses_only_val():
    best, table = M.select_config(records())
    assert best == "mask70" and table["mask70"]["n"] == 5
    r2 = records()
    for r in r2:
        r["test"] = {"macro_R2": random.random()}
    assert M.select_config(r2)[0] == best
    r3 = records()
    for r in r3:
        del r["test"]
    assert M.select_config(r3)[0] == best


class _Guard(dict):
    def __getitem__(self, k):
        if k == "test":
            raise AssertionError("select_config read a test field")
        return super().__getitem__(k)


def test_select_config_never_touches_test_key():
    guarded = [_Guard(r) for r in records()]
    assert M.select_config(guarded)[0] == "mask70"
