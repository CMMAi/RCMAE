"""Static targets, topology mask, edge alignment, static model and runner."""
import glob
import json
import os

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

import run_d0
from d0 import models as MD
from d0 import splits as S
from d0 import static as ST
from d0 import trainer as T
from Models.model import DownstreamTaskModel_w_Load
from helpers import make_graph

HERE = os.path.dirname(os.path.dirname(__file__))


def sample(kind):
    fs = sorted(glob.glob(os.path.join(HERE, "tests", "fixtures", "legacy_data", kind, "*", "*", "structure_graph_NodeAsNode_static.pt")))
    if not fs:
        pytest.skip("no repo static samples")
    return [torch.load(f, weights_only=False) for f in fs]


def test_column_bookkeeping():
    assert sorted(ST.KEPT_COLS + ST.ZERO_COLS) == list(range(26))
    idx = sorted(i for cols in ST.GROUPS.values() for i in cols)
    assert idx == list(range(15))
    assert [ST.KEPT_COLS[i] for i in ST.GROUPS["Sy"]] == [19]
    assert ST.KEPT_NAMES[0] == "disp_x" and ST.KEPT_NAMES[-1] == "Sz_z_p"


@pytest.mark.parametrize("kind,ex26,ex15", [("static", 0.503, 0.139), ("static_nonlinear", 0.498, 0.130)])
def test_mask_equals_nonzero_on_samples(kind, ex26, ex15):
    gs = sample(kind)
    masks, n = [], 0
    for g in gs:
        y = g.y.float()
        assert float(y[:, ST.ZERO_COLS].abs().max()) == 0.0
        m = ST.valid_mask(g.x.float())
        assert torch.equal(m, y[:, ST.KEPT_COLS] != 0)
        masks.append(m)
        n += g.x.shape[0]
    ex = ST.exclusion_fractions(masks, n)
    assert ex["excluded_26"] == pytest.approx(ex26, abs=0.005)
    assert ex["excluded_15"] == pytest.approx(ex15, abs=0.005)


def test_targets_are_absolute_kept_columns():
    y = torch.arange(-26.0, 0.0).view(1, 26)
    t = ST.targets(y)
    assert t.shape == (1, 15) and (t >= 0).all()
    assert t[0, 2] == abs(y[0, 3])


def test_mask_rules_on_hand_made_node():
    x = torch.zeros(3, 73)
    x[0, 7 + 11 * 1] = 280.0   # node 0: x_p beam only
    x[1, 7 + 11 * 4] = 350.0   # node 1: column below only -> ground-like (no beam)
    x[2, 7 + 11 * 2] = 280.0   # node 2: y_n beam and a column above
    x[2, 7 + 11 * 5] = 350.0
    m = ST.valid_mask(x)
    name = {n: i for i, n in enumerate(ST.KEPT_NAMES)}
    assert m[0, name["disp_x"]] and m[0, name["My_x_p"]] and not m[0, name["My_z_p"]]
    assert not m[1, name["disp_x"]] and m[1, name["Sy_z_p"]]
    assert m[2, name["Mz_y_n"]] and not m[2, name["Mz_y_p"]] and m[2, name["Sz_z_p"]]


def edge_face_match_frac(x, ea11, ei):
    fb = torch.stack([x[:, 7 + 11 * f: 18 + 11 * f] for f in range(6)], 1)[:, :, [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10]]
    return float(torch.isclose(fb[ei[0]], ea11[:, None, :], rtol=1e-5, atol=1e-8).all(-1).any(-1).float().mean())


def test_edge_alignment_matches_node_faces():
    """T11: after the 13 -> 11 mapping every static edge carries the same member attributes as the
    face block of its source node (the relation of the pretraining graphs); the legacy truncation
    never does."""
    for g in sample("static")[:5] + sample("static_nonlinear")[:5]:
        x, ea = g.x.float(), g.edge_attr.float()
        assert edge_face_match_frac(x, ST.align_edge_attr(ea), g.edge_index) == 1.0
        assert edge_face_match_frac(x, ea[:, :11], g.edge_index) == 0.0
        assert torch.equal(ea[:, 1] + ea[:, 2], torch.ones(ea.shape[0]))  # is_beam / is_column dropped


def test_align_rejects_wrong_width():
    with pytest.raises(ValueError):
        ST.align_edge_attr(torch.zeros(4, 11))


ARCH = dict(MD.DEFAULT_ARCH, gnn_hidden_dim=8, latent_dim=8, decoder_hidden_dim=8, head_num=2, _decoder_head_num=2)


def test_vectorised_static_model_equals_loop():
    torch.manual_seed(0)
    gae = MD.build_autoencoder(73, 11, ARCH, "cpu")
    m = ST.build_static_model(gae, ARCH, [4], False, "cpu")
    gs = [make_graph(n, i) for i, n in enumerate((5, 8, 6))]
    b = Batch.from_data_list(gs)
    latent = torch.randn(b.x.shape[0], 8)
    load = torch.rand(3, 2)
    got = m.create_x_graph(b.x, b.ptr, latent, load)
    ref = DownstreamTaskModel_w_Load.create_x_graph(m, b.x, b.ptr, latent, load)
    assert torch.equal(got, ref)


# ---------------------------------------------------------------- runner smoke (synthetic static frames)
def synthetic_static(ids, seed=0):
    out = {}
    g = torch.Generator().manual_seed(seed)
    for k, fid in enumerate(ids):
        gr = make_graph(6 + k % 5, k)
        x = gr.x.clone() * 10 + 0.1
        drop = torch.rand(x.shape[0], 6, generator=g) < 0.3
        for f in range(6):
            x[drop[:, f], 7 + 11 * f] = 0.0
        m = ST.valid_mask(x)
        y = (torch.rand(x.shape[0], 15, generator=g) + 0.1) * m
        out[fid] = ST.StaticFrame(fid, x, gr.edge_index, gr.edge_attr.clone() * 10 + 0.1, y, m,
                                  torch.tensor([[1000.0 + k, 2000.0 - k]]), None)
    return out


@pytest.fixture
def static_env(monkeypatch):
    ids = [f"model{i}" for i in range(1, 31)]
    split = S.build_split_file("static_linear", {"split_index": 0, "test": ids[:6], "val": ids[6:10],
                                                 "train_pool": ids[10:]}, 0, "test")
    frames = synthetic_static(ids)
    monkeypatch.setattr(S, "load_split", lambda task, k: split)
    monkeypatch.setattr(ST, "load_static_frames",
                        lambda task, want, variant, roots, edge_fix=True, log=None: {f: frames[f] for f in want})
    calls = {"test": 0}
    real = T.predict_all

    def counting(model, data, step_fn, bs, device):
        if len(data) == 6:
            calls["test"] += 1
        return real(model, data, step_fn, bs, device)
    monkeypatch.setattr(T, "predict_all", counting)
    return split, frames, calls


def static_args(out, **kw):
    a = ["--task", "static_linear", "--variant", "original", "--encoder", "none", "--config", "smoke",
         "--n_train", "10", "--epochs", "3", "--seeds", "0", "--out_root", str(out), "--gnn_hidden_dim", "8",
         "--latent_dim", "8", "--decoder_hidden_dim", "8", "--head_num", "2", "--_decoder_head_num", "2",
         "--device", "cpu", "--batch_size", "4"]
    for k, v in kw.items():
        a += [f"--{k}", str(v)]
    return a


def test_static_runner_smoke(static_env, tmp_path):
    split, frames, calls = static_env
    run_d0.main(static_args(tmp_path))
    assert calls["test"] == 1
    f = tmp_path / "static_linear" / "static" / "original" / "smoke" / "split0_seed0_n10_lr0.001.json"
    rec = json.load(open(f))
    assert rec["target_names"] == ST.KEPT_NAMES and set(rec["target_groups"]) == {"disp", "My", "Mz", "Sy", "Sz"}
    assert rec["recipe"]["patience"] == 100 and rec["recipe"]["min_lr"] == 1e-6
    assert rec["edge_fix"] is True and "test_exclusion" in rec and rec["load_scale_kgf"] > 0
    n_valid = sum(int(frames[x].mask.sum()) for x in split["test"])
    assert rec["test"]["n_valid"] == n_valid
    for g in ("disp", "My", "Mz", "Sy", "Sz"):
        assert f"R2_{g}" in rec["test"] and f"MAE_{g}" in rec["test"]
    assert not any("test" in k for k in rec["history"])


def test_static_constants_ignore_val_and_test(static_env, tmp_path, monkeypatch):
    split, frames, _ = static_env
    a = run_d0.parse_args(static_args(tmp_path))
    P1 = run_d0.prepare_static(a, split, "cpu")
    frames2 = {k: ST.StaticFrame(**vars(v)) for k, v in frames.items()}
    for fid in split["val"] + split["test"]:
        fr = frames2[fid]
        frames2[fid] = ST.StaticFrame(fid, fr.x * 7, fr.edge_index, fr.edge_attr * 3, fr.y * 100, fr.mask, fr.load * 9)
    monkeypatch.setattr(ST, "load_static_frames",
                        lambda task, want, variant, roots, edge_fix=True, log=None: {f: frames2[f] for f in want})
    P2 = run_d0.prepare_static(a, split, "cpu")
    assert P1["consts"] == P2["consts"] and np.array_equal(P1["scales"], P2["scales"])
    assert P1["extra"]["load_scale_kgf"] == P2["extra"]["load_scale_kgf"]


def test_static_target_scales_use_valid_cells_only(static_env, tmp_path, monkeypatch):
    split, frames, _ = static_env
    a = run_d0.parse_args(static_args(tmp_path))
    P1 = run_d0.prepare_static(a, split, "cpu")
    frames2 = dict(frames)
    fid = split["train_pool"][0]
    fr = frames[fid]
    y = fr.y.clone()
    y[~fr.mask] = 1e9  # garbage in invalid cells of a training frame
    frames2[fid] = ST.StaticFrame(fid, fr.x, fr.edge_index, fr.edge_attr, y, fr.mask, fr.load)
    monkeypatch.setattr(ST, "load_static_frames",
                        lambda task, want, variant, roots, edge_fix=True, log=None: {f: frames2[f] for f in want})
    P2 = run_d0.prepare_static(a, split, "cpu")
    assert np.array_equal(P1["scales"], P2["scales"])


def test_masked_loss_ignores_invalid_cells():
    p = torch.tensor([[0.0, 5.0], [1.0, 0.0]])
    t = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    m = torch.tensor([[True, False], [True, True]])
    assert float(T.masked_mse(p, t, m)) == pytest.approx(1.0 / 3)
