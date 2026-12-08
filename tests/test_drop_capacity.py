"""P1 ablation:
--drop_capacity_features removes the hinge / backbone attributes (Mn, Mn_neg, momB, momD, momE,
rotC, rotD) from the edge attributes (columns 4-10) and from every node face block (offsets 4-10
of each 11-wide block starting at column 7); node 73 -> 31, edge 11 -> 4.

Unit tests on synthetic and real bundled frames, the fixed / legacy masking paths with the
reduced dims, the post-analysis helpers that read fixed 73-column indices, and tiny end-to-end
runs of train.main (--masking fixed).
"""
import json
import os
import re
import sys

import pytest
import torch
from torch_geometric.data import Batch, Data

from helpers import POS, ROOT, make_ae, make_graph
from Models.losses import MSE
from Utils import feature_layout as fl
from Utils import utils

# bundled frames (the shared helpers' REAL_DATA points at the read-only E: pool)
BUNDLED = os.path.join(ROOT, "tests", "fixtures", "legacy_data", "natural_period", "test")

EXPECTED_DROPPED_NODE = (
    list(range(11, 18)) + list(range(22, 29)) + list(range(33, 40))
    + list(range(44, 51)) + list(range(55, 62)) + list(range(66, 73))
)
EXPECTED_KEPT_NODE = (
    list(range(0, 11)) + list(range(18, 22)) + list(range(29, 33))
    + list(range(40, 44)) + list(range(51, 55)) + list(range(62, 66))
)


def raw_frames(n=3):
    names = sorted(os.listdir(BUNDLED), key=lambda s: int("".join(c for c in s if c.isdigit()) or 0))
    return [torch.load(os.path.join(BUNDLED, name, "structure_graph_NodeAsNode.pt")) for name in names[:n]]


# ---------------------------------------------------------------- layout constants
def test_layout_constants():
    assert fl.CAPACITY_EDGE_COLS == [4, 5, 6, 7, 8, 9, 10]
    assert fl.KEPT_EDGE_COLS == [0, 1, 2, 3]
    assert fl.CAPACITY_NODE_COLS == EXPECTED_DROPPED_NODE and len(EXPECTED_DROPPED_NODE) == 42
    assert fl.KEPT_NODE_COLS == EXPECTED_KEPT_NODE and len(EXPECTED_KEPT_NODE) == 31
    assert len(fl.NODE_FEATURE_NAMES) == 73 and len(fl.EDGE_FEATURE_NAMES) == 11
    assert [fl.NODE_FEATURE_NAMES[i] for i in range(7, 18)] == [
        "x_n_fc", "x_n_b", "x_n_d", "x_n_length", "x_n_Mn", "x_n_Mn_neg",
        "x_n_momB", "x_n_momD", "x_n_momE", "x_n_rotC", "x_n_rotD"]
    dropped = {fl.NODE_FEATURE_NAMES[i].split("_", 2)[2] for i in fl.CAPACITY_NODE_COLS}
    assert dropped == set(fl.CAPACITY_ATTRS)
    kept = [fl.NODE_FEATURE_NAMES[i] for i in fl.KEPT_NODE_COLS]
    assert not any(a in k for k in kept for a in ["Mn", "mom", "rot"])
    assert [fl.EDGE_FEATURE_NAMES[i] for i in fl.KEPT_EDGE_COLS] == ["length", "fc", "b", "d"]
    # the position columns 0-5 are all kept (position_dim = 6 stays valid)
    assert fl.KEPT_NODE_COLS[:POS] == list(range(POS))


def test_layout_matches_normalization_code():
    """normalize() scales face offset k with the same norm_dict key as the edge column holding
    the same attribute; the capacity offsets 4-10 line up one to one."""
    from Utils import normalization
    x = torch.ones(2, 73)
    e = torch.ones(2, 11)
    keys = ["grid_num", "coord", "mass", "fc", "b", "d", "elem_length", "Mn", "momB",
            "momD", "momE", "rotC", "rotD", "period", "modal_shape"]
    primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]
    nd = {k: [0, float(p)] for k, p in zip(keys, primes)}
    g = normalization.normalize(Data(x=x, y=torch.ones(2, 12), edge_attr=e), nd)
    scale_x = g.x[0]
    scale_e = g.edge_attr[0]
    for f in range(6):
        for off in range(4, 11):
            assert torch.isclose(scale_x[7 + 11 * f + off], scale_e[off])
        # the kept attributes are permuted: face (fc, b, d, length) vs edge (length, fc, b, d)
        assert torch.isclose(scale_x[7 + 11 * f + 0], scale_e[1])   # fc
        assert torch.isclose(scale_x[7 + 11 * f + 1], scale_e[2])   # b
        assert torch.isclose(scale_x[7 + 11 * f + 2], scale_e[3])   # d
        assert torch.isclose(scale_x[7 + 11 * f + 3], scale_e[0])   # length


# ---------------------------------------------------------------- the drop function
def test_drop_synthetic_exact_columns_and_values():
    g = make_graph(10, 3)
    g.y = torch.randn(10, 12)
    g.sampled_index = tuple(range(10))
    x0, e0 = g.x.clone(), g.edge_attr.clone()
    d = fl.drop_capacity_features(g)
    assert d.x.shape == (10, 31) and d.edge_attr.shape == (g.edge_attr.shape[0], 4)
    assert torch.equal(d.x, x0[:, EXPECTED_KEPT_NODE])
    assert torch.equal(d.edge_attr, e0[:, :4])
    # sentinel values: dim index recoverable as round(x * 1e5) % 100
    dims = (d.x[0] * 1e5).round().long() % 100
    assert dims.tolist() == EXPECTED_KEPT_NODE
    # input untouched, everything else carried over
    assert torch.equal(g.x, x0) and torch.equal(g.edge_attr, e0)
    assert torch.equal(d.edge_index, g.edge_index) and torch.equal(d.y, g.y)
    assert d.sampled_index == g.sampled_index
    assert d.x.data_ptr() != g.x.data_ptr()


def test_drop_rejects_wrong_width():
    g = fl.drop_capacity_features(make_graph(5, 0))
    with pytest.raises(ValueError):
        fl.drop_capacity_features(g)


def test_drop_real_frames_raw():
    for g in raw_frames(3):
        d = fl.drop_capacity_features(g)
        assert d.x.shape == (g.x.shape[0], 31) and d.edge_attr.shape == (g.edge_attr.shape[0], 4)
        assert torch.equal(d.x, g.x[:, EXPECTED_KEPT_NODE]) and torch.equal(d.edge_attr, g.edge_attr[:, :4])
        assert torch.equal(d.y, g.y) and d.path == g.path
        # every face block keeps exactly (fc, b, d, length) = edge (1, 2, 3, 0) of its member
        blocks = d.x[:, 7:].reshape(-1, 6, 4)
        src = g.edge_index[0]
        member = g.edge_attr[:, [1, 2, 3, 0]]
        hit = (blocks[src] == member[:, None, :]).all(-1).any(-1)
        assert hit.all()
        # no Mn / Mn_neg value (O(1e8), unique to the capacity columns) survives in the node features
        mn = g.edge_attr[:, 4:6].unique()
        mn = mn[mn > 0]
        assert torch.isin(g.x, mn).any() and not torch.isin(d.x, mn).any()
        assert (g.x[:, EXPECTED_DROPPED_NODE] != 0).any()   # the dropped columns did carry data


def test_drop_real_frames_normalised():
    from Utils import normalization
    normed, nd = normalization.normalize_dataset_wo_mask(raw_frames(3))
    for g in normed:
        d = fl.drop_capacity_features(g)
        assert torch.equal(d.x, g.x[:, EXPECTED_KEPT_NODE]) and torch.equal(d.edge_attr, g.edge_attr[:, :4])
        assert d.sampled_index == g.sampled_index
        assert d.x[:, :POS].equal(g.x[:, :POS])   # position features unchanged


def test_expand_node_features_roundtrip():
    x = torch.randn(7, 73)
    r = x[:, fl.KEPT_NODE_COLS]
    full = fl.expand_node_features(r)
    assert full.shape == (7, 73)
    assert torch.equal(full[:, fl.KEPT_NODE_COLS], r)
    assert torch.equal(full[:, fl.CAPACITY_NODE_COLS], torch.zeros(7, 42))
    assert fl.expand_node_features(x) is x
    with pytest.raises(ValueError):
        fl.expand_node_features(torch.zeros(3, 30))


def test_feature_layout_dict():
    full = fl.feature_layout(False)
    assert full["node_dim"] == 73 and full["edge_dim"] == 11 and full["face_width"] == 11
    assert full["dropped_node_columns"] == [] and full["dropped_edge_columns"] == []
    p1 = fl.feature_layout(True)
    assert p1["node_dim"] == 31 and p1["edge_dim"] == 4 and p1["face_width"] == 4
    assert p1["dropped_node_columns"] == EXPECTED_DROPPED_NODE
    assert p1["dropped_edge_columns"] == [4, 5, 6, 7, 8, 9, 10]
    assert p1["node_source_columns"] == EXPECTED_KEPT_NODE
    assert p1["edge_feature_names"] == ["length", "fc", "b", "d"]
    assert len(p1["node_feature_names"]) == 31 and p1["node_feature_names"][7:11] == [
        "x_n_fc", "x_n_b", "x_n_d", "x_n_length"]
    json.dumps(p1)


# ---------------------------------------------------------------- model wiring with reduced dims
@pytest.mark.parametrize("masking", ["fixed", "legacy"])
def test_model_and_loss_with_reduced_dims(masking):
    graphs = [fl.drop_capacity_features(make_graph(n, i)) for i, n in enumerate([9, 12, 7])]
    batch = Batch.from_data_list(graphs)
    model = make_ae(masking, mask_rate=0.5, node_dim=31, edge_dim=4)
    assert model.enc_node_mask_token.shape == (1, 31 - POS)
    assert model.enc_edge_mask_token.shape == (1, 4) and model.dec_edge_mask_token.shape == (1, 4)
    assert model.graphLatentDecoder.output_dim == 31 - POS
    torch.manual_seed(1)
    out, latent, mask = model(batch.x.clone(), batch.edge_index, batch.edge_attr,
                              batch.batch, batch.ptr, 0.1)
    assert out.shape == (batch.x.shape[0], 31)
    o, y = utils.select_reconstruction(batch.x.clone(), out, mask, batch.ptr, POS)
    assert y.shape[1] == 25 and o.shape == y.shape
    MSE()(o, y).backward()
    rec = utils.get_metrics_record(1, 31)
    utils.record_each_feature_MSE(rec, 0, o.detach(), y, 0)
    # the b/d/fc log lines index b + i * face_width, all inside the 25 target columns
    assert max(2 + i * fl.FACE_WIDTH_DROPPED for i in range(6)) < y.shape[1]


# ---------------------------------------------------------------- post-analysis helpers
def test_output_and_truth_csv_with_reduced_layout(tmp_path):
    from pathlib import Path
    from Utils import normalization, visualize
    import pandas as pd
    normed, nd = normalization.normalize_dataset_wo_mask(raw_frames(2))
    g = fl.drop_capacity_features(normed[0])
    out = g.x[:5] + 0.01
    visualize.output_and_truth_2_csv(
        out=fl.expand_node_features(out), y=fl.expand_node_features(g.x[:5]),
        ckpt_dir=Path(tmp_path), dataset_name="test", test_num=0, norm_dict=nd,
        position_feature=True, position_dim=POS)
    df = pd.read_csv(tmp_path / "output_and_truth0.csv")
    assert len(df) == 73
    raw = raw_frames(1)[0]
    # denormalised truth for kept columns equals the raw frame; dropped columns are 0
    assert torch.allclose(torch.tensor(df["y0"].values, dtype=torch.float32)[EXPECTED_KEPT_NODE],
                          raw.x[0, EXPECTED_KEPT_NODE], rtol=1e-5, atol=1e-3)
    assert (df["y0"].values[EXPECTED_DROPPED_NODE] == 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="plot_reconstruction runs on cuda")
def test_plot_reconstruction_with_reduced_layout(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from pathlib import Path
    from Utils import normalization, visualize
    normed, nd = normalization.normalize_dataset_wo_mask(raw_frames(1))
    ds = [fl.drop_capacity_features(normed[0])]
    model = make_ae("fixed", mask_rate=0.5, node_dim=31, edge_dim=4, device="cuda").cuda()
    visualize.plot_reconstruction(model, Path(tmp_path), ds, "test", nd, index=0,
                                  position_feature=True, position_dim=POS,
                                  expand_x=fl.expand_node_features)
    assert (tmp_path / "test" / "structure_0" / "original_structure.png").exists()


# ---------------------------------------------------------------- end to end
def parse(argv, monkeypatch):
    import train
    monkeypatch.setattr(sys, "argv", ["train.py"] + argv)
    return train.parse_args()


TINY = ["--data_root", os.path.join(ROOT, "tests", "fixtures", "legacy_data", "natural_period"), "--dataset_name", "test",
        "--data_num", "6", "--epoch_num", "1", "--batch_size", "2", "--mask_rate", "0.7",
        "--latent_dim", "8", "--gnn_hidden_dim", "8", "--decoder_hidden_dim", "8",
        "--masking", "fixed", "--post_analysis", "False"]


def test_flag_default_off(monkeypatch):
    a = parse([], monkeypatch)
    assert a.drop_capacity_features is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="train.main queries the GPU name")
def test_tiny_training_run_with_drop(tmp_path, monkeypatch):
    """6 bundled frames, 1 epoch, --masking fixed --drop_capacity_features True."""
    import train
    monkeypatch.chdir(ROOT)
    a = parse(TINY + ["--ckpt_dir", str(tmp_path / "Results"), "--drop_capacity_features", "True"], monkeypatch)
    train.main(a)
    runs = list((tmp_path / "Results" / "test").iterdir())
    assert len(runs) == 1 and re.fullmatch(r"\d{4}_\d\d_\d\d__\d\d_\d\d_\d\d__pid\d+", runs[0].name)
    run = runs[0]
    assert (run / "model.pt").exists() and (run / "loss.json").exists()
    targs = json.loads((run / "training_args.json").read_text())
    assert targs["drop_capacity_features"] is True and targs["masking"] == "fixed"
    assert targs["dropped_node_columns"] == EXPECTED_DROPPED_NODE
    assert targs["dropped_edge_columns"] == [4, 5, 6, 7, 8, 9, 10]
    layout = json.loads((run / "feature_layout.json").read_text())
    assert layout == json.loads(json.dumps(fl.feature_layout(True)))
    sd = torch.load(run / "model.pt")["model"]
    assert sd["enc_node_mask_token"].shape == (1, 25) and sd["enc_edge_mask_token"].shape == (1, 4)
    # first encoder GATv2 layer reads 31 node features; edge projections read 4 edge features
    assert sd["graphLatentEncoder.conv_layers.0.lin_l.weight"].shape[1] == 31
    assert sd["graphLatentEncoder.conv_layers.0.lin_edge.weight"].shape[1] == 4
    log = (run / "record.log").read_text()
    assert "drop_capacity_features: removed node columns" in log and "node_dim 31, edge_dim 4" in log
    assert "post analysis skipped" in log
    assert len((run / "feature_MSE.txt").read_text().splitlines()) == 31


@pytest.mark.skipif(not torch.cuda.is_available(), reason="train.main queries the GPU name")
def test_tiny_training_run_default_layout_file(tmp_path, monkeypatch):
    """Default (flag off): full 73 / 11 layout recorded, no dropped-column keys in training_args."""
    import train
    monkeypatch.chdir(ROOT)
    a = parse(TINY + ["--ckpt_dir", str(tmp_path / "Results")], monkeypatch)
    train.main(a)
    run = list((tmp_path / "Results" / "test").iterdir())[0]
    targs = json.loads((run / "training_args.json").read_text())
    assert targs["drop_capacity_features"] is False and "dropped_node_columns" not in targs
    assert targs["add_rebar_features"] is False and targs["rebar_root"] is None
    layout = json.loads((run / "feature_layout.json").read_text())
    assert layout["node_dim"] == 73 and layout["edge_dim"] == 11 and layout["dropped_node_columns"] == []
