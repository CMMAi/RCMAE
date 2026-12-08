"""Train-only normalisation.

Input features (73-column node / 11-column edge layout, raw values)
  * pretrained encoder: the encoder's own norm_dict.json (pretraining corpus maxima), unchanged;
  * scratch: constants fitted on the n training frames of the run.
  The constants follow the pretraining definition (Utils/normalization.get_norm_dict): the maximum
  absolute value of each attribute group over the node features; edge columns reuse the node
  constants (length -> elem_length, fc, b, d, Mn / Mn_neg -> Mn, momB, momD, momE, rotC, rotD).
  P1b ratios: rho_col / rho_beam from the encoder's norm_dict (4.5 / 1.5 for the P1b pretraining),
  or fitted on the training frames for scratch.

Targets: one constant per target group, s_g = max |y| over the training frames (valid cells
only); y_n = y / s_g.
"""
import numpy as np
import torch

INPUT_KEYS = ["grid_num", "coord", "mass", "fc", "b", "d", "elem_length", "Mn", "momB", "momD", "momE", "rotC", "rotD"]
RHO_KEYS = ["rho_col", "rho_beam"]

# node columns of each key (73-column layout; face f starts at 7 + 11 f: fc, b, d, length, Mn, Mn_neg, momB, ...)
NODE_COLS = {
    "grid_num": list(range(0, 3)),
    "coord": list(range(3, 6)),
    "mass": [6],
    "fc": list(range(7, 73, 11)),
    "b": list(range(8, 73, 11)),
    "d": list(range(9, 73, 11)),
    "elem_length": list(range(10, 73, 11)),
    "Mn": list(range(11, 73, 11)) + list(range(12, 73, 11)),
    "momB": list(range(13, 73, 11)),
    "momD": list(range(14, 73, 11)),
    "momE": list(range(15, 73, 11)),
    "rotC": list(range(16, 73, 11)),
    "rotD": list(range(17, 73, 11)),
}
# edge columns (11-column layout: length, fc, b, d, Mn, Mn_neg, momB, momD, momE, rotC, rotD)
EDGE_KEYS = ["elem_length", "fc", "b", "d", "Mn", "Mn", "momB", "momD", "momE", "rotC", "rotD"]


def _node_scale_vector(consts):
    s = torch.ones(73, dtype=torch.float64)
    for k, cols in NODE_COLS.items():
        s[cols] = float(consts[k])
    return s


def _edge_scale_vector(consts):
    return torch.tensor([float(consts[k]) for k in EDGE_KEYS], dtype=torch.float64)


def read_norm_dict(d):
    """Accept both the saved form {key: max} and the in-memory form {key: [0, max]}."""
    out = {}
    for k, v in d.items():
        if isinstance(v, (list, tuple)):
            if float(v[0]) != 0.0:
                raise ValueError(f"norm_dict[{k}] has a non-zero minimum {v[0]}")
            v = v[1]
        out[k] = float(v)
    missing = [k for k in INPUT_KEYS if k not in out]
    if missing:
        raise ValueError(f"norm_dict misses {missing}")
    return out


def fit_input_constants(xs):
    """xs: iterable of raw node-feature tensors [N, 73] of the TRAINING frames."""
    mx = {k: 0.0 for k in INPUT_KEYS}
    n = 0
    for x in xs:
        if x.shape[1] != 73:
            raise ValueError(f"expected 73 node columns, got {x.shape[1]}")
        a = x.abs()
        for k, cols in NODE_COLS.items():
            mx[k] = max(mx[k], float(a[:, cols].max()))
        n += 1
    if n == 0:
        raise ValueError("no training frames")
    zero = [k for k, v in mx.items() if v <= 0]
    if zero:
        raise ValueError(f"all-zero input groups in the training frames: {zero}")
    return mx


def fit_rho_constants(sides):
    """sides: iterable of (rebar_edge [E, 3], rebar_face [N, 18]) of the TRAINING frames."""
    c, b = 0.0, 0.0
    for re_, _ in sides:
        c = max(c, float(re_[:, 0].abs().max()))
        b = max(b, float(re_[:, 1:3].abs().max()))
    if c <= 0 or b <= 0:
        raise ValueError("degenerate reinforcement-ratio maxima")
    return {"rho_col": c, "rho_beam": b}


def normalize_inputs(x, edge_attr, consts):
    """Raw (73, 11) -> normalised (73, 11); same arithmetic as Utils/normalization.normalize (min 0)."""
    if x.shape[1] != 73 or edge_attr.shape[1] != 11:
        raise ValueError(f"expected 73 / 11 columns, got {x.shape[1]} / {edge_attr.shape[1]}")
    xs = _node_scale_vector(consts).to(x.dtype)
    es = _edge_scale_vector(consts).to(edge_attr.dtype)
    return x / xs, edge_attr / es


def fit_target_scales(Y, groups, mask=None):
    """Y: [M, C] physical targets of the TRAINING frames (rows = graphs or nodes).
    Returns the per-column scale vector [C] (each column gets its group's constant) and {group: s_g}."""
    Y = np.asarray(Y, dtype=np.float64)
    m = np.ones_like(Y, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    col = np.zeros(Y.shape[1])
    per = {}
    for g, cols in groups.items():
        v = np.abs(Y[:, cols])[m[:, cols]]
        if v.size == 0 or v.max() <= 0:
            raise ValueError(f"target group {g} has no non-zero training value")
        per[g] = float(v.max())
        col[cols] = per[g]
    if (col <= 0).any():
        raise ValueError("some target columns belong to no group")
    return col, per
