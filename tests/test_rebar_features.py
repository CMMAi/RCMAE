"""P1b:
--add_rebar_features appends the reinforcement ratios (rho_col, rho_top, rho_bot) from per-frame
sidecars on top of the P1 drop: node 31 -> 49, edge 4 -> 7.

Layout unit tests, checks on real bundled frames with the bundled sidecars (tests/fixtures/p1b_rebar,
built by DataGeneration/rebar_sidecar.py), the identity checks of the loader (incl. the edge_index
sha256 check), the normalisation, the CLI requirements and tiny end-to-end runs of train.main with
--masking fixed (training only, and with the post analysis on the 49-column layout).

Training only reads the sidecars (built by DataGeneration/rebar_sidecar.py).
"""
import json
import os
import sys
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from helpers import ROOT, make_graph
from Utils import feature_layout as fl
from Utils import normalization
from Utils import rebar_features as rf

FIXTURES = os.path.join(ROOT, "tests", "fixtures", "p1b_rebar")
BUNDLED = os.path.join(ROOT, "tests", "fixtures", "legacy_data", "natural_period", "test")


def real_frames(n=6):
    names = sorted(os.listdir(BUNDLED), key=lambda s: int("".join(c for c in s if c.isdigit()) or 0))
    return [torch.load(os.path.join(BUNDLED, m, "structure_graph_NodeAsNode.pt")) for m in names[:n]]


# ---------------------------------------------------------------- layout
def test_rebar_layout_constants():
    assert fl.NODE_DIM_REBAR == 49 and fl.EDGE_DIM_REBAR == 7 and fl.FACE_WIDTH_REBAR == 7
    assert fl.REBAR_NODE_COLS == [11, 12, 13, 18, 19, 20, 25, 26, 27, 32, 33, 34, 39, 40, 41, 46, 47, 48]
    assert fl.REBAR_EDGE_COLS == [4, 5, 6]
    assert len(fl.P1_COLS_IN_REBAR_LAYOUT) == 31
    assert fl.P1_COLS_IN_REBAR_LAYOUT[:6] == list(range(6))  # position columns stay at 0-5


def test_feature_layout_rebar_dict():
    lay = fl.feature_layout(True, True)
    assert lay["node_dim"] == 49 and lay["edge_dim"] == 7 and lay["face_width"] == 7
    assert lay["edge_feature_names"] == ["length", "fc", "b", "d", "rho_col", "rho_top", "rho_bot"]
    names = lay["node_feature_names"]
    assert names[:7] == fl.NODE_FEATURE_NAMES[:7]
    for f, face in enumerate(fl.FACES):
        assert names[7 + 7 * f: 14 + 7 * f] == [f"{face}_{a}" for a in
                                                ["fc", "b", "d", "length", "rho_col", "rho_top", "rho_bot"]]
    assert lay["node_source_columns"][7:14] == [7, 8, 9, 10, "rebar_face[:, 0]", "rebar_face[:, 1]", "rebar_face[:, 2]"]
    assert lay["dropped_node_columns"] == fl.CAPACITY_NODE_COLS
    json.dumps(lay)
    # defaults are unchanged (no new keys) and rebar without drop is refused
    assert fl.feature_layout(False) == fl.feature_layout(False, False) and "add_rebar_features" not in fl.feature_layout(True)
    with pytest.raises(ValueError):
        fl.feature_layout(False, True)


def test_add_rebar_synthetic_exact_positions():
    g = fl.drop_capacity_features(make_graph(9, 1))
    n, e = g.x.shape[0], g.edge_attr.shape[0]
    rebar_edge = torch.arange(e * 3, dtype=torch.float32).reshape(e, 3) + 1000
    rebar_face = torch.arange(n * 18, dtype=torch.float32).reshape(n, 18) + 5000
    new = fl.add_rebar_features(g, rebar_edge, rebar_face)
    assert new.x.shape == (n, 49) and new.edge_attr.shape == (e, 7)
    assert torch.equal(new.x[:, fl.P1_COLS_IN_REBAR_LAYOUT], g.x)
    assert torch.equal(new.x[:, fl.REBAR_NODE_COLS], rebar_face)
    for f in range(6):  # face f: 4 P1 columns then its 3 ratios
        assert torch.equal(new.x[:, 7 + 7 * f: 11 + 7 * f], g.x[:, 7 + 4 * f: 11 + 4 * f])
        assert torch.equal(new.x[:, 11 + 7 * f: 14 + 7 * f], rebar_face[:, 3 * f: 3 * f + 3])
    assert torch.equal(new.edge_attr[:, :4], g.edge_attr) and torch.equal(new.edge_attr[:, 4:], rebar_edge)
    assert torch.equal(new.edge_index, g.edge_index) and new.x is not g.x
    assert torch.equal(fl.expand_node_features(new.x), fl.expand_node_features(g.x))


def test_add_rebar_rejects_wrong_inputs():
    full = make_graph(6, 0)
    with pytest.raises(ValueError):
        fl.add_rebar_features(full, torch.zeros(full.edge_attr.shape[0], 3), torch.zeros(6, 18))
    g = fl.drop_capacity_features(full)
    with pytest.raises(ValueError):
        fl.add_rebar_features(g, torch.zeros(g.edge_attr.shape[0] + 1, 3), torch.zeros(6, 18))
    with pytest.raises(ValueError):
        fl.add_rebar_features(g, torch.zeros(g.edge_attr.shape[0], 3), torch.zeros(6, 17))


# ---------------------------------------------------------------- real frames + bundled sidecars
def test_real_frames_sidecars_consistent():
    """Bundled sidecars of the bundled natural-period test frames: the loader's identity checks
    pass, ratios sit exactly where the graph's own face blocks have a member, columns / beams have
    the right non-zero pattern, and the sidecar values are the per-story ratios recorded in the
    frame's Section files (stored next to the fixture)."""
    for g in real_frames():
        re_, rface = rf.load_sidecar(g, FIXTURES)
        occupied = g.x[:, [8 + 11 * f for f in range(6)]] > 0  # face b > 0
        assert torch.equal(occupied, (rface.reshape(-1, 6, 3) != 0).any(-1))
        is_beam = g.edge_attr[:, 6] == 1.0
        assert torch.all(re_[is_beam, 0] == 0) and torch.all(re_[is_beam, 1:] > 0)
        assert torch.all(re_[~is_beam, 0] > 0) and torch.all(re_[~is_beam, 1:] == 0)
        with open(rf.sidecar_file(FIXTURES, g.path).replace("rebar.pt", "section_ratios.json")) as f:
            ratios = json.load(f)
        f32 = lambda v: float(torch.tensor(v, dtype=torch.float32))  # noqa: E731
        col_vals = {f32(v) for k in ("out_column_r_ratio", "inn_column_r_ratio") for v in ratios[k].values()}
        beam_vals = {(f32(t), f32(b)) for k in ("x_beam_r_ratio", "y_beam_r_ratio") for t, b in ratios[k].values()}
        assert set(re_[~is_beam, 0].tolist()) <= col_vals
        assert {tuple(r) for r in re_[is_beam, 1:].tolist()} <= beam_vals


def test_loader_identity_checks(tmp_path):
    g = real_frames(1)[0]
    rf.load_sidecar(g, FIXTURES)
    swapped = deepcopy(g)
    swapped.edge_index = g.edge_index[:, torch.cat([torch.tensor([1, 0]), torch.arange(2, g.edge_index.shape[1])])]
    with pytest.raises(ValueError, match="edge order"):  # edge_index sha256 mismatch
        rf.load_sidecar(swapped, FIXTURES)
    other = deepcopy(g)
    other.path = g.path.replace("model", "model9999")
    with pytest.raises(FileNotFoundError):
        rf.load_sidecar(other, FIXTURES)
    fewer = deepcopy(g)
    fewer.x = g.x[:-1]
    with pytest.raises(ValueError):
        rf.load_sidecar(fewer, FIXTURES)
    # a sidecar copied under another frame's name is refused
    ds, model = rf.frame_key(g.path)
    os.makedirs(tmp_path / ds / "model_other")
    side = torch.load(rf.sidecar_file(FIXTURES, g.path))
    torch.save(side, tmp_path / ds / "model_other" / "rebar.pt")
    moved = deepcopy(g)
    moved.path = g.path.replace(model, "model_other")
    with pytest.raises(ValueError, match="belongs to"):
        rf.load_sidecar(moved, str(tmp_path))
    # a sidecar whose recorded edge_index sha256 differs is refused
    os.makedirs(tmp_path / "sha" / ds / model)
    bad = deepcopy(side)
    bad["meta"]["edge_index_sha256"] = "0" * 64
    torch.save(bad, tmp_path / "sha" / ds / model / "rebar.pt")
    with pytest.raises(ValueError, match="edge_index sha256"):
        rf.load_sidecar(g, str(tmp_path / "sha"))


def test_attach_rebar_features_normalisation():
    raw = real_frames()
    normed, nd = normalization.normalize_dataset_wo_mask(raw)
    graphs = [fl.drop_capacity_features(g) for g in normed]
    p1 = [deepcopy(g) for g in graphs]
    consts = rf.attach_rebar_features(graphs, FIXTURES)
    sides = [rf.load_sidecar(g, FIXTURES) for g in raw]
    max_col = max(float(s[0][:, 0].max()) for s in sides)
    max_beam = max(float(s[0][:, 1:].max()) for s in sides)
    assert consts == {"rho_col": [0, max_col], "rho_beam": [0, max_beam]}
    for g, g1, (re_, rface) in zip(graphs, p1, sides):
        assert g.x.shape[1] == 49 and g.edge_attr.shape[1] == 7
        assert torch.equal(g.x[:, fl.P1_COLS_IN_REBAR_LAYOUT], g1.x) and torch.equal(g.edge_attr[:, :4], g1.edge_attr)
        assert torch.equal(g.edge_attr[:, 4], re_[:, 0] / max_col)
        assert torch.equal(g.edge_attr[:, 5:7], re_[:, 1:] / max_beam)
        face = g.x[:, fl.REBAR_NODE_COLS].reshape(-1, 6, 3)
        assert torch.equal(face[:, :, 0], rface.reshape(-1, 6, 3)[:, :, 0] / max_col)
        assert torch.equal(face[:, :, 1:], rface.reshape(-1, 6, 3)[:, :, 1:] / max_beam)
        assert float(g.x[:, fl.REBAR_NODE_COLS].max()) <= 1.0 and float(g.edge_attr[:, 4:].min()) >= 0.0


# ---------------------------------------------------------------- CLI and end to end
def parse(argv, monkeypatch):
    import train
    monkeypatch.setattr(sys, "argv", ["train.py"] + argv)
    return train.parse_args()


def test_flag_defaults_and_requirements(monkeypatch, tmp_path):
    import train
    a = parse([], monkeypatch)
    assert a.add_rebar_features is False and a.rebar_root is None
    a = parse(["--add_rebar_features", "True", "--rebar_root", FIXTURES, "--ckpt_dir", str(tmp_path)], monkeypatch)
    with pytest.raises(SystemExit, match="requires --drop_capacity_features"):
        train.main(a)
    a = parse(["--add_rebar_features", "True", "--drop_capacity_features", "True", "--ckpt_dir", str(tmp_path)],
              monkeypatch)
    with pytest.raises(SystemExit, match="requires --rebar_root"):
        train.main(a)
    assert not any(tmp_path.iterdir())  # refused before a run folder is made


TINY_P1B = ["--data_root", os.path.join(ROOT, "tests", "fixtures", "legacy_data", "natural_period"), "--dataset_name", "test",
            "--data_num", "6", "--epoch_num", "1", "--batch_size", "2", "--mask_rate", "0.7",
            "--latent_dim", "8", "--gnn_hidden_dim", "8", "--decoder_hidden_dim", "8",
            "--masking", "fixed", "--drop_capacity_features", "True", "--add_rebar_features", "True",
            "--rebar_root", FIXTURES]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="train.main queries the GPU name")
def test_tiny_training_run_with_rebar(tmp_path, monkeypatch):
    """6 bundled frames, 1 epoch, --masking fixed --drop_capacity_features True --add_rebar_features True."""
    import train
    from Utils import utils
    monkeypatch.chdir(ROOT)
    shapes = []
    orig_select = utils.select_reconstruction

    def recording(y, output, mask, ptr, position_dim):
        assert isinstance(mask, torch.Tensor) and mask.dtype == torch.bool  # the fixed path
        res = orig_select(y, output, mask, ptr, position_dim)
        if res is not None:
            shapes.append((tuple(y.shape), tuple(res[0].shape), tuple(res[1].shape)))
        return res

    monkeypatch.setattr(utils, "select_reconstruction", recording)
    a = parse(TINY_P1B + ["--ckpt_dir", str(tmp_path / "Results"), "--post_analysis", "False"], monkeypatch)
    train.main(a)
    run = list((tmp_path / "Results" / "test").iterdir())[0]
    targs = json.loads((run / "training_args.json").read_text())
    assert targs["add_rebar_features"] is True and targs["rebar_root"] == FIXTURES and targs["masking"] == "fixed"
    layout = json.loads((run / "feature_layout.json").read_text())
    assert layout == json.loads(json.dumps(fl.feature_layout(True, True)))
    nd = json.loads((run / "norm_dict.json").read_text())
    assert nd["rho_col"] > 0 and nd["rho_beam"] > 0 and nd["rho_col"] <= 4.5 and nd["rho_beam"] <= 1.5
    sd = torch.load(run / "model.pt")["model"]
    assert sd["graphLatentEncoder.conv_layers.0.lin_l.weight"].shape[1] == 49
    assert sd["graphLatentEncoder.conv_layers.0.lin_edge.weight"].shape[1] == 7
    assert sd["enc_node_mask_token"].shape == (1, 43) and sd["enc_edge_mask_token"].shape == (1, 7)
    assert sd["dec_edge_mask_token"].shape == (1, 7)
    log = (run / "record.log").read_text()
    assert "add_rebar_features: 6 sidecars" in log and "node_dim 49, edge_dim 7" in log
    assert len((run / "feature_MSE.txt").read_text().splitlines()) == 49
    # every loss target: 49-column input rows, 43 reconstructed columns
    assert shapes and all(y[1] == 49 and o[1] == 43 and t[1] == 43 for y, o, t in shapes)
    loss = json.loads((run / "loss.json").read_text())
    assert all(v == v for row in loss for v in row)  # no NaN


@pytest.mark.skipif(not torch.cuda.is_available(), reason="post analysis runs on cuda")
def test_tiny_training_run_with_rebar_post_analysis(tmp_path, monkeypatch):
    """Same run with the post analysis on: test CSVs (expanded to the 73-column report layout) and
    plot_reconstruction on the 49-column layout. t-SNE needs > 50 frames per split and only uses
    the encoder, so it is skipped as in test_training_wiring."""
    import train
    import pandas as pd
    from Utils import visualize
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setattr(visualize, "visualize_graph_embedding", lambda *a, **k: None)
    seen = []
    orig_plot = visualize.plot_reconstruction

    def plot_rec(*args, **kw):
        seen.append(kw.get("expand_x"))
        return orig_plot(*args, **kw)

    monkeypatch.setattr(visualize, "plot_reconstruction", plot_rec)
    a = parse(TINY_P1B + ["--ckpt_dir", str(tmp_path / "Results"), "--post_analysis", "True"], monkeypatch)
    train.main(a)
    run = Path(list((tmp_path / "Results" / "test").iterdir())[0])
    csvs = sorted(run.glob("output_and_truth*.csv"))
    assert csvs
    df = pd.read_csv(csvs[0])
    assert len(df) == 73
    assert (df.filter(like="y").values[fl.CAPACITY_NODE_COLS] == 0).all()
    assert len(seen) == 3 and all(f is fl.expand_node_features for f in seen)
    for split in ("train", "valid", "test"):
        assert (run / split / "structure_0" / "original_structure.png").exists()
