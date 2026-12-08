"""Train-only normalisation; P1b input variant."""
import glob
import os

import numpy as np
import pytest
import torch

from d0 import feature_layout as fl
from d0 import normalization as N
from d0 import variants as V
from Utils import normalization as UN

SAMPLE = sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(__file__)), "tests", "fixtures", "legacy_data", "natural_period", "train", "*",
                                       "structure_graph_NodeAsNode.pt")))[:12]


def sample_graphs():
    if not SAMPLE:
        pytest.skip("no repo sample graphs")
    return [torch.load(p, weights_only=False) for p in SAMPLE]


def test_fit_matches_pretraining_definition():
    gs = sample_graphs()
    ref = UN.get_norm_dict(gs, {}, Y_or_not=False)
    got = N.fit_input_constants(g.x for g in gs)
    for k in N.INPUT_KEYS:
        assert got[k] == pytest.approx(ref[k][1], rel=0, abs=0), k


def test_transform_matches_pretraining_normalize():
    gs = sample_graphs()
    nd = {k: [0, v] for k, v in N.fit_input_constants(g.x for g in gs).items()}
    nd.update(period=[0, 3.0], modal_shape=[0, 0.03])
    for g in gs[:4]:
        ref = UN.normalize(g, nd)
        x, e = N.normalize_inputs(g.x, g.edge_attr, N.read_norm_dict(nd))
        assert torch.allclose(x, ref.x, rtol=1e-6, atol=0)
        assert torch.allclose(e, ref.edge_attr, rtol=1e-6, atol=0)


def test_input_constants_depend_only_on_training_set():
    gs = sample_graphs()
    a = N.fit_input_constants(g.x for g in gs[:6])
    b = N.fit_input_constants(g.x for g in reversed(gs[:6]))
    assert a == b
    c = N.fit_input_constants(g.x for g in gs)  # adding other frames may change the constants
    assert set(c) == set(a)


def test_target_scales_and_round_trip():
    Y = np.array([[1.0, 2.0, 0.5], [3.0, -4.0, 0.25]])
    groups = {"Tx": [0], "Ty": [1], "Tt": [2]}
    col, per = N.fit_target_scales(Y, groups)
    assert list(col) == [3.0, 4.0, 0.5] and per == {"Tx": 3.0, "Ty": 4.0, "Tt": 0.5}
    assert np.allclose((Y / col) * col, Y)
    col2, _ = N.fit_target_scales(Y, {"all": [0, 1, 2]})
    assert list(col2) == [4.0, 4.0, 4.0]
    mask = np.array([[True, True, True], [False, True, True]])
    col3, _ = N.fit_target_scales(Y, groups, mask=mask)
    assert col3[0] == 1.0  # masked cell ignored


def test_read_norm_dict_forms():
    d = {k: 2.0 for k in N.INPUT_KEYS}
    assert N.read_norm_dict(d) == N.read_norm_dict({k: [0, 2.0] for k in N.INPUT_KEYS})
    with pytest.raises(ValueError):
        N.read_norm_dict({k: [1, 2.0] for k in N.INPUT_KEYS})
    with pytest.raises(ValueError):
        N.read_norm_dict({"fc": 1.0})


def test_p1b_inputs_match_pretraining_layout_path():
    gs = sample_graphs()
    g = gs[0]
    n, e = g.x.shape[0], g.edge_index.shape[1]
    torch.manual_seed(0)
    re_ = torch.rand(e, 3) * 3
    rf = torch.rand(n, 18) * 3
    consts = N.fit_input_constants(x.x for x in gs)
    rho = {"rho_col": 4.5, "rho_beam": 1.5}
    x, ea = V.model_inputs(g.x, g.edge_attr, "p1b", consts, rho, (re_, rf))
    # reference: the P1b pretraining path (normalise 73/11, drop capacity, append ratios, divide)
    gn = g.clone()
    gn.x, gn.edge_attr = N.normalize_inputs(g.x, g.edge_attr, consts)
    ref = fl.add_rebar_features(fl.drop_capacity_features(gn), re_, rf)
    col_node = fl.REBAR_NODE_COLS[0::3]
    beam_node = [c for k, c in enumerate(fl.REBAR_NODE_COLS) if k % 3]
    ref.x[:, col_node] /= 4.5
    ref.x[:, beam_node] /= 1.5
    ref.edge_attr[:, fl.REBAR_EDGE_COLS[:1]] /= 4.5
    ref.edge_attr[:, fl.REBAR_EDGE_COLS[1:]] /= 1.5
    assert x.shape == (n, 49) and ea.shape == (e, 7)
    assert torch.equal(x, ref.x) and torch.equal(ea, ref.edge_attr)
    # original / corrected: plain normalisation, 73 / 11
    x2, e2 = V.model_inputs(g.x, g.edge_attr, "original", consts)
    assert x2.shape[1] == 73 and e2.shape[1] == 11


SIDE = "/path/to/rebar_sidecars"
GRAPH = "/path/to/graphs"


@pytest.mark.skipif(not (os.path.isdir(SIDE) and os.path.isdir(GRAPH)), reason="real data not available")
def test_real_sidecar_identity_checks():
    from d0 import pools
    subs = pools.subfolder_map("natural_period")
    g = torch.load(pools.graph_path("natural_period", "model105", GRAPH, subs), weights_only=False)
    re_, rf = V.load_sidecar("natural_period", "model105", SIDE, g.x.shape[0], g.edge_index)
    assert re_.shape == (g.edge_index.shape[1], 3) and rf.shape == (g.x.shape[0], 18)
    with pytest.raises(ValueError):
        V.load_sidecar("natural_period", "model105", SIDE, g.x.shape[0], g.edge_index.flip(1))
