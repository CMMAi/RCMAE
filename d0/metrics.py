"""Whole-set metrics, epoch selection and configuration selection.

All metrics are computed once over the whole evaluation set (never averaged over mini-batches).

Inputs of `evaluate`
  y, y_hat : [M, C] physical-unit targets and predictions (M rows = graphs or nodes)
  mask     : [M, C] bool, True where the cell is a real target (None = all cells)
  groups   : {group name: [column indices]}; macro averages are taken over groups
  scales   : [C] per-column normalisation constants (train-only); used for overall_R2 and the
             normalised MSE (the training / selection loss)

Definitions (V_t = valid cells of group t)
  R2_t       = 1 - sum_Vt (y_hat - y)^2 / sum_Vt (y - mean_Vt y)^2
  macro_R2   = mean_t R2_t                                   (primary metric)
  overall_R2 = pooled R2 of the normalised values over all valid cells (kept for continuity)
  NRMSE_t    = sqrt(mean_Vt (y_hat - y)^2) / (max_Vt y - min_Vt y)  
  NRMSE      = mean_t NRMSE_t
  MAE_t      = mean_Vt |y_hat - y|                            (physical units)
  mse_norm   = sum_valid (y_hat_n - y_n)^2 / #valid           (= the training loss, whole set)
"""
import math

import numpy as np


def _np(a):
    if a is None:
        return None
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    return np.asarray(a, dtype=np.float64)


def r2(y, y_hat):
    y, y_hat = np.asarray(y, np.float64), np.asarray(y_hat, np.float64)
    if y.size == 0:
        return float("nan")
    ss_tot = float(((y - y.mean()) ** 2).sum())
    ss_res = float(((y_hat - y) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def mse_norm(y, y_hat, scales, mask=None):
    y, y_hat, s = _np(y), _np(y_hat), _np(scales)
    d = (y_hat - y) / s[None, :]
    if mask is not None:
        m = _np(mask).astype(bool)
        d = d[m]
    return float((d ** 2).mean()) if d.size else float("nan")


def evaluate(y, y_hat, groups, scales, mask=None, column_names=None):
    y, y_hat, s = _np(y), _np(y_hat), _np(scales)
    if y.shape != y_hat.shape or y.ndim != 2:
        raise ValueError(f"shape mismatch {y.shape} vs {y_hat.shape}")
    C = y.shape[1]
    if s.shape != (C,):
        raise ValueError(f"scales must have {C} entries")
    m = np.ones_like(y, dtype=bool) if mask is None else _np(mask).astype(bool)
    names = column_names or [f"c{c}" for c in range(C)]
    out = {"n_rows": int(y.shape[0]), "n_valid": int(m.sum()), "n_cells": int(m.size)}
    r2s, nrmses = [], []
    for g, cols in groups.items():
        sel = np.zeros_like(m)
        sel[:, cols] = True
        v = m & sel
        yt, pt = y[v], y_hat[v]
        R = r2(yt, pt)
        if yt.size:
            rmse = math.sqrt(float(((pt - yt) ** 2).mean()))
            rng = float(yt.max() - yt.min())
            nr = rmse / rng if rng > 0 else float("nan")
            mae = float(np.abs(pt - yt).mean())
        else:
            nr, mae = float("nan"), float("nan")
        out[f"R2_{g}"], out[f"NRMSE_{g}"], out[f"MAE_{g}"] = R, nr, mae
        out[f"n_valid_{g}"] = int(v.sum())
        r2s.append(R)
        nrmses.append(nr)
    out["macro_R2"] = float(np.mean(r2s))
    out["NRMSE"] = float(np.mean(nrmses))
    yn, pn = y / s[None, :], y_hat / s[None, :]
    out["overall_R2"] = r2(yn[m], pn[m])
    out["mse_norm"] = float(((pn - yn)[m] ** 2).mean()) if m.any() else float("nan")
    for c in range(C):
        out[f"R2_col_{names[c]}"] = r2(y[m[:, c], c], y_hat[m[:, c], c])
    return out


def select_epoch(val_losses):
    """e* = argmin_e L_val(e); ties go to the earliest epoch. Takes ONLY the validation history."""
    v = np.asarray(val_losses, dtype=np.float64)
    if v.ndim != 1 or v.size == 0:
        raise ValueError("val_losses must be a non-empty 1-D sequence")
    if np.isnan(v).all():
        raise ValueError("all validation losses are NaN")
    v = np.where(np.isnan(v), np.inf, v)
    return int(np.argmin(v))  # np.argmin returns the first minimum


def select_config(records, metric="macro_R2", group_key="config"):
    """selected = argmax_config mean_seeds val[metric]. Reads only record[group_key] and
    record['val'][metric]; test fields are never accessed. Ties go to the config name that sorts
    first. Returns (selected, {config: {"mean", "std", "n"}})."""
    by = {}
    for r in records:
        by.setdefault(r[group_key], []).append(float(r["val"][metric]))
    if not by:
        raise ValueError("no records")
    table = {}
    for c, vals in by.items():
        a = np.asarray(vals)
        table[c] = {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if a.size > 1 else float("nan"), "n": int(a.size)}
    best = sorted(table, key=lambda c: (-table[c]["mean"], c))[0]
    return best, table
