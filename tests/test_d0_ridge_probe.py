"""Closed-form ridge probe (tools/d0_ridge_probe.py, d0/ridge.py): train-only standardisation,
validation-only alpha selection, ridge against a reference solve, topology columns, scale invariance
(the failure mode of the SGD probe), static masked fitting, runner smoke test."""
import csv
import inspect
import math
import os
import sys

import numpy as np
import pytest
import torch

from helpers import ROOT, make_graph

sys.path.insert(0, os.path.join(ROOT, "tools"))
import d0_ridge_probe as P  # noqa: E402
from d0 import data as D  # noqa: E402
from d0 import normalization as N  # noqa: E402
from d0 import ridge as RG  # noqa: E402
from d0 import splits as S  # noqa: E402
from d0 import static as ST  # noqa: E402

ALPHAS = RG.DEFAULT_ALPHAS
NAMES = ["Tx", "Ty", "Ttheta"]
GROUPS = {n: [k] for k, n in enumerate(NAMES)}


def _gen(seed):
    return torch.Generator().manual_seed(seed)


def toy(n, p, C=3, seed=0, noise=0.1):
    g = _gen(seed)
    X = torch.randn(n, p, generator=g, dtype=torch.float64) * torch.linspace(0.5, 3, p, dtype=torch.float64) + 2.0
    Wt = torch.randn(p, C, generator=g, dtype=torch.float64)
    Y = X @ Wt + 1.5 + noise * torch.randn(n, C, generator=g, dtype=torch.float64)
    return X, Y


def reference_ridge(X, Y, alpha):
    """Augmented system with an unpenalised intercept: [1 X]' [1 X] + diag(0, a, ..., a)."""
    n, p = X.shape
    A = torch.cat([torch.ones(n, 1, dtype=torch.float64), X], 1)
    pen = torch.eye(p + 1, dtype=torch.float64) * alpha
    pen[0, 0] = 0
    sol = torch.linalg.solve(A.T @ A + pen, A.T @ Y)
    return sol[1:], sol[0]


# ------------------------------------------------------------------------------------- ridge

@pytest.mark.parametrize("n,p", [(60, 8), (12, 40)])
def test_ridge_matches_reference(n, p):
    X, Y = toy(n, p)
    alphas = [1e-3, 0.1, 1.0, 10.0]
    W, b = RG.ridge_path(X, Y, alphas)
    for i, a in enumerate(alphas):
        Wr, br = reference_ridge(X, Y, a)
        assert torch.allclose(W[i], Wr, atol=1e-8, rtol=1e-6)
        assert torch.allclose(b[i], br, atol=1e-8, rtol=1e-6)


def test_ridge_masked_columns_use_only_valid_rows():
    X, Y = toy(80, 6, C=4, seed=1)
    m = torch.ones_like(Y, dtype=torch.bool)
    m[::3, 1] = False
    m[:40, 2] = False
    m[:, 3] = m[:, 1]  # same pattern as column 1 (shared decomposition)
    Yc = Y.clone()
    Yc[~m] = 1e6  # garbage in the invalid cells must not matter
    W, b = RG.ridge_path(X, Yc, [0.5], mask=m)
    for c in range(4):
        Wr, br = reference_ridge(X[m[:, c]], Y[m[:, c]][:, [c]], 0.5)
        assert torch.allclose(W[0][:, c], Wr[:, 0], atol=1e-8)
        assert torch.allclose(b[0][c], br[0], atol=1e-8)


def test_select_alpha_ties_and_nan():
    assert RG.select_alpha([1, 2, 3], [0.5, 0.9, 0.9]) == 1
    assert RG.select_alpha([1, 2, 3], [float("nan"), 0.1, 0.0]) == 1
    with pytest.raises(ValueError):
        RG.select_alpha([1, 2], [float("nan"), float("nan")])


# ------------------------------------------------------------------------- standardisation

def test_standardiser_uses_train_rows_only():
    X, _ = toy(30, 5)
    st = RG.Standardiser(X)
    assert torch.allclose(st.mean, X.mean(0)) and torch.allclose(st.std, X.std(0, unbiased=False))
    Z = st.transform(X)
    assert torch.allclose(Z.mean(0), torch.zeros(5, dtype=torch.float64), atol=1e-12)
    # the probe's standardisers come from the training rows, whatever validation looks like
    Xtr, Ytr = toy(40, 5, seed=2)
    Xva, Yva = toy(20, 5, seed=3)
    pr1 = P.fit_select(Xtr, Ytr, Xva, Yva, ALPHAS, GROUPS, np.ones(3), names=NAMES)
    pr2 = P.fit_select(Xtr, Ytr, Xva * 1000 + 7, Yva * 3, ALPHAS, GROUPS, np.ones(3), names=NAMES)
    for a, b in ((pr1["fs"], pr2["fs"]), (pr1["ys"], pr2["ys"])):
        assert torch.equal(a.mean, b.mean) and torch.equal(a.std, b.std)
    assert torch.allclose(pr1["fs"].mean, Xtr.mean(0)) and torch.allclose(pr1["ys"].mean, Ytr.mean(0))


def test_constant_feature_dropped_scale_free():
    X, _ = toy(30, 4)
    X[:, 2] = 5.0
    X[:, 3] = 1.0 + 1e-14 * torch.arange(30, dtype=torch.float64)  # float noise around a constant
    for s in (1.0, 1e-4, 1e4):
        st = RG.Standardiser(X * s)
        assert st.keep.tolist() == [True, True, False, False]
        Z = st.transform(X * s)
        assert torch.all(Z[:, 2:] == 0) and torch.isfinite(Z).all()


# ------------------------------------------------------------------- validation-only alpha

def test_fit_select_has_no_test_argument():
    params = set(inspect.signature(P.fit_select).parameters)
    assert not any("te" == q.split("_")[-1] or "test" in q for q in params), params


def synthetic_period(ids, seed=0, latent_scale=1.0, latent_offset=0.0):
    """Feature table + targets + label rows for frames ids (latent informative, topo partly)."""
    g = _gen(seed)
    F = len(ids)
    topo6 = torch.cat([torch.randint(1, 6, (F, 3), generator=g).double(), torch.zeros(F, 3, dtype=torch.float64)], 1)
    lat = torch.randn(F, 16, generator=g, dtype=torch.float64)
    T = (0.3 * topo6[:, :3].sum(1, keepdim=True) + lat[:, :3] @ torch.tensor([[1.0, 0.2, 0.1], [0.1, 1.0, 0.3],
                                                                             [0.0, 0.4, 1.0]], dtype=torch.float64))
    T = T.abs() + 0.5 + 0.05 * torch.randn(F, 3, generator=g, dtype=torch.float64)
    feats = {"ids": list(ids), "latent": lat * latent_scale + latent_offset, "topo6": topo6}
    targets = {f: T[i].float() for i, f in enumerate(ids)}
    labels = {f: {"degenerate": str(i % 5 == 0)} for i, f in enumerate(ids)}
    return feats, targets, labels


def _ids3(n_tr=60, n_va=30, n_te=40):
    ids = [f"model{i}" for i in range(n_tr + n_va + n_te)]
    return ids, (ids[:n_tr], ids[n_tr:n_tr + n_va], ids[n_tr + n_va:])


def _args(**kw):
    a = P.parse_args(["--task", "natural_period"])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def test_alpha_chosen_on_validation_only():
    ids, ids3 = _ids3()
    feats, targets, labels = synthetic_period(ids)
    a = _args()
    rows1 = dict(P.evaluate_period(a, feats, ids3, targets, labels, P.PERIOD_SETS, 60))
    targets2 = dict(targets)
    rng = _gen(9)
    for f in ids3[2]:  # scramble the test labels
        targets2[f] = targets[f] * 10 + torch.rand(3, generator=rng)
    rows2 = dict(P.evaluate_period(a, feats, ids3, targets2, labels, P.PERIOD_SETS, 60))
    for fs in P.PERIOD_SETS:
        assert rows1[fs]["alpha"] == rows2[fs]["alpha"]
        assert rows1[fs]["val_macro_R2"] == rows2[fs]["val_macro_R2"]
        assert rows1[fs]["test_macro_R2"] != rows2[fs]["test_macro_R2"]
    assert rows1["latent_topo"]["test_macro_R2"] > 0.8  # sanity: the probe works on informative features
    assert rows1["latent_topo"]["test_macro_R2"] > rows1["topo"]["test_macro_R2"]


def test_test_set_predicted_once(monkeypatch):
    ids, ids3 = _ids3()
    feats, targets, labels = synthetic_period(ids)
    calls = []
    real = P.probe_predict
    monkeypatch.setattr(P, "probe_predict", lambda pr, F: calls.append(F.shape[0]) or real(pr, F))
    list(P.evaluate_period(_args(), feats, ids3, targets, labels, ["latent", "topo"], 60))
    assert calls == [40, 40]  # one test prediction per feature set, nothing else


# --------------------------------------------------------------------------------- scale

def test_probe_invariant_to_latent_scale():
    """The SGD probe failed on legacy encoders whose embeddings are nearly constant (std ~4e-5);
    the ridge probe must give the same answer whatever the scale / offset of the latent."""
    ids, ids3 = _ids3()
    a = _args()
    def run(**kw):
        feats, targets, labels = synthetic_period(ids, **kw)
        return dict(P.evaluate_period(a, feats, ids3, targets, labels, P.PERIOD_SETS, 60))
    base, tiny, flat = run(), run(latent_scale=1e-4), run(latent_scale=4e-5, latent_offset=1.0)
    for fs in P.PERIOD_SETS:
        for other in (tiny, flat):
            assert other[fs]["alpha"] == base[fs]["alpha"]
            assert math.isclose(other[fs]["test_macro_R2"], base[fs]["test_macro_R2"], rel_tol=1e-7, abs_tol=1e-9)
            assert math.isclose(other[fs]["val_macro_R2"], base[fs]["val_macro_R2"], rel_tol=1e-7, abs_tol=1e-9)
    assert math.isclose(tiny["latent"]["latent_std_mean"], base["latent"]["latent_std_mean"] * 1e-4, rel_tol=1e-9)


# ------------------------------------------------------------------------------ topology

def test_topology_feature_columns():
    ids = ["a", "b"]
    feats = {"ids": ids, "latent": torch.zeros(2, 4, dtype=torch.float64),
             "topo6": torch.arange(12, dtype=torch.float64).view(2, 6)}
    assert P.period_matrix(feats, ids, "topo").tolist() == [[0, 1, 2], [6, 7, 8]]
    assert P.period_matrix(feats, ids, "topo6").shape == (2, 6)
    assert P.period_matrix(feats, ["b"], "latent_topo").tolist() == [[0, 0, 0, 0, 6, 7, 8]]
    assert P.period_matrix(feats, ids, "latent").shape == (2, 4)
    assert P.TOPO_COLS == [0, 1, 2] and P.TOPO6_COLS == list(range(6))


def synthetic_frames(ids, seed=3):
    out = {}
    g = _gen(seed)
    for k, fid in enumerate(ids):
        gr = make_graph(6 + k % 5, k)
        x = gr.x.clone() * 10 + 0.1
        x[:, 0:3] = torch.tensor([1.0 + k % 3, 2.0 + k % 2, 3.0 + k % 4])  # building-level topology
        T3 = torch.sort(torch.rand(3, generator=g) + 0.5, descending=True).values
        out[fid] = D.Frame(fid, x, gr.edge_index, gr.edge_attr.clone() * 10 + 0.1, T3, None)
    return out


def small_arch():
    from d0 import models as MD
    arch = dict(MD.DEFAULT_ARCH)
    arch.update(gnn_hidden_dim=8, latent_dim=8, decoder_hidden_dim=8, head_num=2, _decoder_head_num=2)
    return arch


def test_extracted_topology_is_first_node_input_columns():
    ids = [f"model{i}" for i in range(7)]
    frames = synthetic_frames(ids)
    consts = N.fit_input_constants(frames[f].x for f in ids)
    a = _args(batch_size=3)
    feats = P.extract(a, frames, ids, "original", small_arch(), consts, None, None, "cpu", seed=0)
    assert feats["latent"].shape == (7, 8) and feats["latent"].dtype == torch.float64
    for i, f in enumerate(ids):
        xn, _ = N.normalize_inputs(frames[f].x, frames[f].edge_attr, consts)
        assert torch.allclose(feats["topo6"][i], xn[0, :6].double())
    raw = P.topology_features(a, frames, ids)
    assert torch.equal(raw["topo6"][:, :3], torch.stack([frames[f].x[0, :3].double() for f in ids]))
    # deterministic given the seed; mean pooling of the node embeddings
    again = P.extract(a, frames, ids, "original", small_arch(), consts, None, None, "cpu", seed=0)
    assert torch.equal(feats["latent"], again["latent"])


# -------------------------------------------------------------------------------- static

def synthetic_static(ids, seed=5):
    g = _gen(seed)
    frames = {}
    for k, fid in enumerate(ids):
        n = 8 + k % 4
        gr = make_graph(n, k)
        x = gr.x.clone() * 10 + 0.1
        x[:, [7 + 11 * f for f in range(6)]] = (torch.rand(n, 6, generator=g) > 0.3).float()  # face presence
        load = torch.tensor([[1000.0 + 50 * k, 400.0 + 10 * k]])
        y = torch.rand(n, 15, generator=g) + x[:, :6].sum(1, keepdim=True) * 0.01
        frames[fid] = ST.StaticFrame(fid, x, gr.edge_index, gr.edge_attr.clone(), y, ST.valid_mask(x), load, None)
    return frames


def test_static_probe_runs_masked_and_per_group_alpha():
    ids = [f"model{i}" for i in range(30)]
    frames = synthetic_static(ids)
    a = P.parse_args(["--task", "static_linear"])
    consts = N.fit_input_constants(frames[f].x for f in ids)
    a.batch_size = 4
    feats = P.extract(a, frames, ids, "original", small_arch(), consts, None, None, "cpu", seed=0)
    assert feats["offsets"][-1] == sum(frames[f].x.shape[0] for f in ids) == feats["latent"].shape[0]
    ids3 = (ids[:15], ids[15:22], ids[22:])
    rows = dict(P.evaluate_static(a, feats, frames, ids3, P.STATIC_SETS, 15))
    r = rows["latent_pos_load"]
    assert r["n_features"] == 8 + 6 + 2 and rows["pos_load"]["n_features"] == 8
    assert set(f"alpha_{g}" for g in ST.GROUPS) <= set(r)
    assert np.isfinite(r["test_macro_R2"])
    X = P.static_matrix(feats, frames, ["model3"], "pos_load")
    xn, _ = N.normalize_inputs(frames["model3"].x, frames["model3"].edge_attr, consts)
    assert torch.allclose(X[:, :6], xn[:, :6].double())  # the node's own position columns, as the encoder sees them
    assert torch.allclose(X[:, 6:], frames["model3"].load.double().expand(X.shape[0], 2))


# -------------------------------------------------------------------------------- runner

def install_fake_env(monkeypatch):
    ids = [f"model{i}" for i in range(1, 41)]
    split = S.build_split_file("natural_period", {"split_index": 0, "test": ids[:10], "val": ids[10:18],
                                                  "train_pool": ids[18:]}, 0, "test")
    frames = synthetic_frames(ids)
    rows = {}
    for fid, fr in frames.items():
        t = fr.y_graph.tolist()
        rows[fid] = {"Tx": str(t[1]), "Ty": str(t[0]), "Ttheta": str(t[2]), "degenerate": str(fid in ids[:4])}
    monkeypatch.setattr(S, "load_split", lambda task, k: split)
    monkeypatch.setattr(D, "load_frames", lambda task, want, variant, roots, log=None: {f: frames[f] for f in want})
    monkeypatch.setattr(D, "read_label_csv", lambda path=None: rows)


def _read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def runner_body(tmp):
    """End-to-end run on synthetic frames (topology + 2 random seeds, split 0, n 10 / 20)."""
    import pathlib
    from _pytest.monkeypatch import MonkeyPatch
    import d0_ridge_probe_summary as SM
    from d0 import models as MD
    out = pathlib.Path(tmp) / "probe_out"
    with MonkeyPatch.context() as mp:
        install_fake_env(mp)
        mp.setattr(SM, "figure", lambda *x, **k: None)  # table only; the figure needs matplotlib
        mp.setattr(P, "summarize", lambda a: SM.summarize(a.out_root, a.task))
        mp.setattr(MD, "DEFAULT_ARCH", small_arch())
        argv = ["--task", "natural_period", "--random_variants", "original", "--random_seeds", "0", "1",
                "--splits", "0", "--n_train", "10", "20", "--out_root", str(out), "--device", "cpu",
                "--batch_size", "8"]
        P.main(argv)
        rows = _read_csv(out / "natural_period" / "probe.csv")
        assert len(rows) == 4 + 12  # topology: 2 sets x 2 n; random: 2 seeds x 3 latent sets x 2 n
        assert {r["config"] for r in rows} == {"topology", "random"}
        assert all(r["n_test"] == "10" and r["n_val"] == "8" for r in rows)
        assert all(r["n_test_degenerate"] == "4" for r in rows)
        assert (out / "natural_period" / "summary.md").exists()
        P.main(argv)  # resumable: nothing is added
        assert len(_read_csv(out / "natural_period" / "probe.csv")) == 16
        assert SM.aggregate(rows)[("original", "random", "latent", 10)][2] == 2  # mean / sd over 2 seeds


def test_runner_random_and_topology_rows(tmp_path):
    """Run in a child process: in-process, the run leaves global state behind that makes the
    Tk-based plotting in tests/test_training_wiring.py fail later in the session."""
    import subprocess
    code = ("import sys; sys.path[:0] = [r'%s', r'%s', r'%s']; import test_d0_ridge_probe as t; "
            "t.runner_body(r'%s')" % (os.path.join(ROOT, "tests"), ROOT, os.path.join(ROOT, "tools"), tmp_path))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]


def test_encoder_spec_and_missing_glob(tmp_path):
    e = P.parse_encoder_spec("fix_M70=original=/x/M70/full/*")
    assert e == {"name": "fix_M70", "variant": "original", "pattern": "/x/M70/full/*"}
    with pytest.raises(SystemExit):
        P.parse_encoder_spec("bad=nope=/x")
    assert P.resolve_encoder_path(str(tmp_path / "none" / "*")) is None
    for d in ("2025_a", "2025_b", "2025_c"):
        (tmp_path / d).mkdir()
    (tmp_path / "2025_a" / "model.pt").write_bytes(b"0")
    (tmp_path / "2025_b" / "model.pt").write_bytes(b"0")
    assert P.resolve_encoder_path(str(tmp_path / "2025_*")).endswith("2025_b")  # last one holding model.pt


# ------------------------------------------------------------------- static label versions

def test_static_labels_switch_pool_and_default(monkeypatch):
    a = P.parse_args(["--task", "static_linear"])
    assert a.static_labels == "v1" and a.pool == "static_linear"           # default unchanged
    assert P.parse_args(["--task", "natural_period"]).pool == "natural_period"
    b = P.parse_args(["--task", "static_nonlinear", "--static_labels", "tri"])
    assert b.pool == "static_nonlinear_tri"
    with pytest.raises(SystemExit):
        P.parse_args(["--task", "natural_period", "--static_labels", "tri"])
    seen = []
    monkeypatch.setattr(P.S, "load_split", lambda pool, k: seen.append(pool) or {"val": [1], "test": [2]})
    P.split_ids(b, 0)
    P.split_ids(a, 0)
    assert seen == ["static_nonlinear_tri", "static_linear"]
    got = []
    monkeypatch.setattr(P.ST, "load_static_frames", lambda pool, *x, **k: got.append(pool) or {})
    P.load_frames(b, [], "corrected")
    assert got == ["static_nonlinear_tri"]


def test_default_n_train_capped_at_train_pool_only_when_needed():
    sp = lambda n: ({"train_pool": list(range(n))}, [], [])  # noqa: E731
    b = P.parse_args(["--task", "static_nonlinear", "--static_labels", "tri"])
    P.cap_default_n_train(b, {0: sp(296), 1: sp(296)})
    assert b.n_train == [10, 25, 50, 100, 200, 296]
    v1 = P.parse_args(["--task", "static_nonlinear"])
    P.cap_default_n_train(v1, {0: sp(350)})
    assert v1.n_train == P.N_TRAIN["static_nonlinear"]                  # v1 list unchanged
    e = P.parse_args(["--task", "static_nonlinear", "--static_labels", "tri", "--n_train", "350"])
    P.cap_default_n_train(e, {0: sp(296)})
    assert e.n_train == [350]                                           # explicit list never altered


@pytest.mark.parametrize("pool,size", [("static_linear_tri", 700), ("static_nonlinear_tri", 296)])
def test_tri_split_files_hold_the_default_lists(pool, size):
    sp = S.load_split(pool, 0)
    assert len(sp["train_pool"]) == size
