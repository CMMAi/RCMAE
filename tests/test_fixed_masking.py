"""Fixed masking path (bugs B, C, C2), mask plan validation, masking 0%, legacy golden."""
import os

import pytest
import torch
import torch.nn.functional as F

from helpers import make_batch, make_ae, POS, NODE_DIM, EDGE_DIM, REAL_DATA
from Models.model import MaskPlan
from Utils import utils

GOLDEN = torch.load(os.path.join(os.path.dirname(__file__), "golden", "legacy_golden.pt"))

ENC_NODE, ENC_EDGE, DEC_NODE, DEC_EDGE = -3.0, -5.0, -7.0, -9.0


def set_tokens(model):
    with torch.no_grad():
        model.enc_node_mask_token.fill_(ENC_NODE)
        model.enc_edge_mask_token.fill_(ENC_EDGE)
        model.dec_node_mask_token.fill_(DEC_NODE)
        model.dec_edge_mask_token.fill_(DEC_EDGE)


def plan_from(batch, masked_global, noise_global=(), noise_src=None, edge_noise_src=None):
    n, e = batch.num_nodes, batch.edge_index.shape[1]
    masked = torch.zeros(n, dtype=torch.bool)
    masked[list(masked_global)] = True
    noise = torch.zeros(n, dtype=torch.bool)
    noise[list(noise_global)] = True
    ns = torch.arange(n) if noise_src is None else noise_src
    es = torch.arange(e) if edge_noise_src is None else edge_noise_src
    return MaskPlan(masked=masked, noise=noise, noise_src=ns, edge_noise_src=es)


def capture_encoder_latent(model):
    store = {}

    def hook(_m, _inp, out):
        out[0].retain_grad()
        store["latent"] = out[0]

    model.graphLatentEncoder.register_forward_hook(hook)
    return store


# ---------------------------------------------------------------- legacy golden

@pytest.mark.parametrize("case", ["forward_multi", "forward_multi_seed3"])
def test_legacy_matches_golden(case):
    g = GOLDEN[case]
    batch = make_batch(g["sizes"], seed=g["seed"])
    model = make_ae("legacy", mask_rate=g["mask_rate"], seed=g["seed"])
    model.eval()
    assert sorted(model.state_dict().keys()) == g["state_keys"]
    torch.manual_seed(g["seed"] + 1)
    x = batch.x.clone()
    out, latent, masked = model(x, batch.edge_index, batch.edge_attr, batch.batch, batch.ptr, g["noise_rate"])
    assert masked == g["masked"]
    assert torch.equal(x, g["x_after_forward"])
    assert torch.equal(out.detach(), g["output"])
    assert torch.equal(latent.detach(), g["latent"])
    y = utils.retrieve_masked_y(batch.x.clone(), masked, batch.ptr, POS)
    o = utils.retrieve_masked_y(out, masked, batch.ptr, POS)
    assert torch.equal(F.mse_loss(o, y).detach(), g["loss"])


def test_legacy_rejects_plan_and_zero_rate():
    batch = make_batch()
    model = make_ae("legacy")
    plan = plan_from(batch, [0])
    with pytest.raises(ValueError):
        model(batch.x.clone(), batch.edge_index, batch.edge_attr, batch.batch, batch.ptr, 0.1, plan=plan)
    with pytest.raises(ValueError):
        make_ae("legacy", mask_rate=0.0)


def test_unknown_masking_rejected():
    with pytest.raises(ValueError):
        make_ae("vectorised")


# ---------------------------------------------------------------- sampling

def test_sampled_plan_quota_subset_same_graph_and_seeded():
    batch = make_batch((9, 12, 7, 15))
    model = make_ae("fixed", mask_rate=0.5)
    torch.manual_seed(11)
    p1 = model.sample_mask_plan(batch.batch, batch.ptr, batch.edge_index, noise_rate=0.4)
    torch.manual_seed(11)
    p2 = model.sample_mask_plan(batch.batch, batch.ptr, batch.edge_index, noise_rate=0.4)
    for a, b in zip((p1.masked, p1.noise, p1.noise_src, p1.edge_noise_src),
                    (p2.masked, p2.noise, p2.noise_src, p2.edge_noise_src)):
        assert torch.equal(a, b)
    for gi, n in enumerate((9, 12, 7, 15)):
        assert int(p1.masked[batch.batch == gi].sum()) == int(n * 0.5)
    assert not (p1.noise & ~p1.masked).any()
    assert torch.equal(batch.batch[p1.noise_src], batch.batch)
    eg = batch.batch[batch.edge_index[0]]
    assert torch.equal(eg[p1.edge_noise_src], eg)


def test_quota_matches_python_int_for_awkward_rates():
    # 30 * 0.7 == 20.999999999999996 in double -> int() gives 20
    batch = make_batch((30, 10))
    model = make_ae("fixed", mask_rate=0.7)
    p = model.sample_mask_plan(batch.batch, batch.ptr, batch.edge_index, noise_rate=0.0)
    assert int(p.masked[batch.batch == 0].sum()) == int(30 * 0.7)
    assert int(p.masked[batch.batch == 1].sum()) == int(10 * 0.7)


# ---------------------------------------------------------------- plan validation

@pytest.mark.parametrize("breaker", ["shape", "dtype", "subset", "range", "cross_graph_node", "cross_graph_edge"])
def test_invalid_plan_rejected(breaker):
    batch = make_batch((9, 12, 7))
    model = make_ae("fixed")
    p = plan_from(batch, [0, 1, 10], noise_global=[1])
    if breaker == "shape":
        p.masked = p.masked[:-1]
    elif breaker == "dtype":
        p.noise_src = p.noise_src.float()
    elif breaker == "subset":
        p.noise[2] = True
    elif breaker == "range":
        p.noise_src[1] = batch.num_nodes + 5
    elif breaker == "cross_graph_node":
        p.noise_src[1] = 15  # node 15 lives in graph 1, node 1 in graph 0
    elif breaker == "cross_graph_edge":
        eg = batch.batch[batch.edge_index[0]]
        p.edge_noise_src[0] = int((eg == 2).nonzero()[0])
    with pytest.raises(ValueError):
        model(batch.x.clone(), batch.edge_index, batch.edge_attr, batch.batch, batch.ptr, 0.1, plan=p)


def test_plan_on_wrong_device_rejected():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    batch = make_batch((9, 12))
    model = make_ae("fixed")
    p = plan_from(batch, [0, 1])
    p.masked = p.masked.cuda()
    with pytest.raises(ValueError):
        model(batch.x.clone(), batch.edge_index, batch.edge_attr, batch.batch, batch.ptr, 0.1, plan=p)


# ---------------------------------------------------------------- applying the plan

def _apply(model, batch, plan):
    set_tokens(model)
    return model.apply_mask_plan(batch.x, batch.edge_attr, batch.edge_index, plan)


def test_token_nodes_masked_positions_kept_input_untouched():
    batch = make_batch((9, 12, 7, 15))
    model = make_ae("fixed")
    x0, e0 = batch.x.clone(), batch.edge_attr.clone()
    plan = plan_from(batch, [0, 3, 12, 30])
    x2, _ = _apply(model, batch, plan)
    assert torch.equal(batch.x, x0) and torch.equal(batch.edge_attr, e0)
    for i in (0, 3, 12, 30):
        assert (x2[i, POS:] == ENC_NODE).all()
        assert torch.equal(x2[i, :POS], x0[i, :POS])
    keep = ~plan.masked
    assert torch.equal(x2[keep], x0[keep])


def test_noise_node_copies_original_attributes_even_from_token_source():
    batch = make_batch((9, 12))
    model = make_ae("fixed")
    ns = torch.arange(batch.num_nodes)
    ns[2] = 5   # source 5 is itself a token node
    ns[4] = 4   # copies itself
    plan = plan_from(batch, [2, 4, 5], noise_global=[2, 4], noise_src=ns)
    x2, _ = _apply(model, batch, plan)
    assert torch.equal(x2[2, POS:], batch.x[5, POS:])
    assert torch.equal(x2[2, :POS], batch.x[2, :POS])
    assert torch.equal(x2[4], batch.x[4])
    assert (x2[5, POS:] == ENC_NODE).all()


def test_token_edges_masked_in_every_graph():
    batch = make_batch((9, 12, 7, 15))
    model = make_ae("fixed")
    masked = [1, 4, 10, 15, 22, 25, 30, 40]
    plan = plan_from(batch, masked)
    _, e2 = _apply(model, batch, plan)
    s, d = batch.edge_index
    m = plan.masked
    hit = m[s] | m[d]
    eg = batch.batch[s]
    for gi in range(4):
        sel = hit & (eg == gi)
        assert sel.any()
        assert (e2[sel] == ENC_EDGE).all()
    assert torch.equal(e2[~hit], batch.edge_attr[~hit])


def test_noise_edges_copy_original_value_same_graph_and_token_wins():
    batch = make_batch((9, 12))
    model = make_ae("fixed")
    s, d = batch.edge_index
    # node 3 is a noise node, node 7 a token node; pick source edge that touches the token node
    src_edge = int(((s == 7) | (d == 7)).nonzero()[0])
    es = torch.arange(batch.edge_index.shape[1])
    noise_edges = ((s == 3) | (d == 3)).nonzero().flatten()
    es[noise_edges] = src_edge
    plan = plan_from(batch, [3, 7], noise_global=[3], edge_noise_src=es)
    _, e2 = _apply(model, batch, plan)
    tok_hit = (s == 7) | (d == 7)
    only_noise = ((s == 3) | (d == 3)) & ~tok_hit
    assert only_noise.any()
    for eidx in only_noise.nonzero().flatten().tolist():
        assert torch.equal(e2[eidx], batch.edge_attr[src_edge])   # original, not the masked value
    both = ((s == 3) & (d == 7)) | ((s == 7) & (d == 3))
    if both.any():
        assert (e2[both] == ENC_EDGE).all()


def test_token_wins_over_noise_on_shared_edge():
    from torch_geometric.data import Data, Batch
    ei = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    g = Data(x=torch.rand(3, NODE_DIM), edge_index=ei, edge_attr=torch.rand(4, EDGE_DIM))
    batch = Batch.from_data_list([g])
    model = make_ae("fixed")
    es = torch.tensor([3, 3, 3, 3])
    plan = plan_from(batch, [0, 1], noise_global=[0], edge_noise_src=es)
    _, e2 = _apply(model, batch, plan)
    assert (e2[0] == ENC_EDGE).all() and (e2[1] == ENC_EDGE).all()   # edge 0-1 touches token node 1


def test_remask_nodes_and_edges_every_graph():
    batch = make_batch((9, 12, 7))
    model = make_ae("fixed")
    set_tokens(model)
    plan = plan_from(batch, [2, 11, 20, 25], noise_global=[11])
    lat = torch.arange(batch.num_nodes * 8, dtype=torch.float32).reshape(-1, 8)
    ea = batch.edge_attr.clone()
    lat2, ea2 = model.remask_with_plan(lat, ea, batch.edge_index, plan)
    assert (lat2[plan.masked] == DEC_NODE).all()
    assert torch.equal(lat2[~plan.masked], lat[~plan.masked])
    s, d = batch.edge_index
    hit = plan.masked[s] | plan.masked[d]
    for gi in range(3):
        sel = hit & (batch.batch[s] == gi)
        assert sel.any() and (ea2[sel] == DEC_EDGE).all()
    assert torch.equal(ea2[~hit], ea[~hit])


def test_decoder_gets_each_nodes_own_latent():
    batch = make_batch((9, 12, 7))
    model = make_ae("fixed")
    dec = model.graphLatentDecoder
    lat = torch.randn(batch.num_nodes, 8)
    inp = dec.create_x_graph(batch.x, batch.ptr, lat)
    assert torch.equal(inp[:, POS:], lat)
    assert torch.equal(inp[:, :POS], batch.x[:, :POS])


def test_decoder_without_position_features_is_latent_only():
    batch = make_batch((9, 12))
    model = make_ae("fixed", position_feature=False)
    torch.manual_seed(0)
    out, latent, recon = model(batch.x.clone(), batch.edge_index, batch.edge_attr, batch.batch, batch.ptr, 0.0)
    assert out.shape == (batch.num_nodes, NODE_DIM)


# ---------------------------------------------------------------- gradients (bug B end to end)

def test_fixed_gradient_reaches_unmasked_nodes_not_masked_ones():
    batch = make_batch((12, 15, 10, 14))
    model = make_ae("fixed", mask_rate=0.5)
    store = capture_encoder_latent(model)
    torch.manual_seed(5)
    out, _, recon = model(batch.x.clone(), batch.edge_index, batch.edge_attr, batch.batch, batch.ptr, 0.3)
    o, y = utils.select_reconstruction(batch.x, out, recon, batch.ptr, POS)
    F.mse_loss(o, y).backward()
    g = store["latent"].grad.abs().sum(1)
    assert (g[recon] == 0).all()
    unmasked = ~recon
    assert (g[unmasked] > 0).float().mean() >= 0.9


def test_legacy_gradient_reaches_at_most_one_row_per_graph():
    batch = make_batch((12, 15, 10, 14))
    model = make_ae("legacy", mask_rate=0.5)
    store = capture_encoder_latent(model)
    torch.manual_seed(5)
    out, _, masked = model(batch.x.clone(), batch.edge_index, batch.edge_attr, batch.batch, batch.ptr, 0.3)
    o, y = utils.select_reconstruction(batch.x, out, masked, batch.ptr, POS)
    F.mse_loss(o, y).backward()
    assert int((store["latent"].grad.abs().sum(1) > 0).sum()) <= 4


# ---------------------------------------------------------------- agreement with legacy where legacy is right

def test_fixed_equals_legacy_on_single_graph_without_noise():
    g = GOLDEN["maskx_single_nonoise"]
    batch = make_batch(g["sizes"], seed=g["seed"])
    model = make_ae("fixed")
    plan = plan_from(batch, g["masked"][0])
    x2, e2 = _apply(model, batch, plan)
    assert torch.equal(x2, g["x_masked"])
    assert torch.equal(e2, g["edge_masked"])
    lat = torch.arange(batch.num_nodes * 8, dtype=torch.float32).reshape(-1, 8)
    lat2, e3 = model.remask_with_plan(lat, e2, batch.edge_index, plan)
    assert torch.equal(lat2, g["latent_remasked"])
    assert torch.equal(e3, g["edge_remasked"])


def test_fixed_differs_from_legacy_only_after_first_graph():
    g = GOLDEN["maskx_multi_nonoise"]
    batch = make_batch(g["sizes"], seed=g["seed"])
    model = make_ae("fixed")
    glob = [int(batch.ptr[b]) + i for b, idx in enumerate(g["masked"]) for i in idx]
    plan = plan_from(batch, glob)
    x2, e2 = _apply(model, batch, plan)
    assert torch.equal(x2, g["x_masked"])          # node masking was already right
    eg = batch.batch[batch.edge_index[0]]
    first = eg == 0
    assert torch.equal(e2[first], g["edge_masked"][first])
    assert not torch.equal(e2[~first], g["edge_masked"][~first])   # bug C lived here


# ---------------------------------------------------------------- reconstruction selection

def test_select_reconstruction_matches_retrieve_masked_y():
    batch = make_batch((9, 12, 7))
    out = torch.randn(batch.num_nodes, NODE_DIM)
    idx = [[1, 4], [0, 7, 9], [2]]
    glob = [int(batch.ptr[b]) + i for b, l in enumerate(idx) for i in l]
    mask = torch.zeros(batch.num_nodes, dtype=torch.bool)
    mask[glob] = True
    o1, y1 = utils.select_reconstruction(batch.x, out, mask, batch.ptr, POS)
    o2, y2 = utils.select_reconstruction(batch.x, out, idx, batch.ptr, POS)
    assert torch.allclose(F.mse_loss(o1, y1), F.mse_loss(o2, y2), atol=1e-7)
    assert utils.bool_mask_to_indexes(mask, batch.ptr) == [sorted(l) for l in idx]
    empty = torch.zeros(batch.num_nodes, dtype=torch.bool)
    assert utils.select_reconstruction(batch.x, out, empty, batch.ptr, POS) is None
    assert utils.select_reconstruction(batch.x, out, [[], [], []], batch.ptr, POS) is None


# ---------------------------------------------------------------- masking 0%

def test_zero_rate_reconstructs_all_nodes_without_masking():
    batch = make_batch((9, 12))
    model = make_ae("fixed", mask_rate=0.0)
    set_tokens(model)
    captured = {}
    orig = model.graphLatentEncoder.forward

    def spy(x, ei, ea, b):
        captured["x"], captured["ea"] = x.clone(), ea.clone()
        return orig(x, ei, ea, b)

    model.graphLatentEncoder.forward = spy
    out, latent, recon = model(batch.x.clone(), batch.edge_index, batch.edge_attr, batch.batch, batch.ptr, 0.1)
    assert recon.all()
    assert torch.equal(captured["x"], batch.x) and torch.equal(captured["ea"], batch.edge_attr)
    assert not (latent == DEC_NODE).all(1).any()
    o, y = utils.select_reconstruction(batch.x, out, recon, batch.ptr, POS)
    assert torch.isfinite(F.mse_loss(o, y))
    with pytest.raises(ValueError):
        model(batch.x.clone(), batch.edge_index, batch.edge_attr, batch.batch, batch.ptr, 0.1,
              plan=plan_from(batch, [0]))


def test_tiny_graphs_give_empty_reconstruction():
    batch = make_batch((2, 3))
    model = make_ae("fixed", mask_rate=0.2)   # floor(2*0.2)=0, floor(3*0.2)=0
    out, _, recon = model(batch.x.clone(), batch.edge_index, batch.edge_attr, batch.batch, batch.ptr, 0.1)
    assert not recon.any()
    assert utils.select_reconstruction(batch.x, out, recon, batch.ptr, POS) is None


# ---------------------------------------------------------------- real frames (optional)

@pytest.mark.skipif(not os.path.isdir(REAL_DATA), reason="E: data not available")
def test_real_frames_edges_masked_in_every_graph():
    from torch_geometric.loader import DataLoader
    names = sorted(os.listdir(REAL_DATA))[:16]
    gs = [torch.load(os.path.join(REAL_DATA, m, "structure_graph_NodeAsNode.pt")) for m in names]
    batch = next(iter(DataLoader(gs, batch_size=16)))
    batch.x, batch.edge_attr = batch.x.float(), batch.edge_attr.float()
    model = make_ae("fixed", mask_rate=0.7)
    torch.manual_seed(1)
    plan = model.sample_mask_plan(batch.batch, batch.ptr, batch.edge_index, noise_rate=0.0)
    set_tokens(model)
    _, e2 = model.apply_mask_plan(batch.x, batch.edge_attr, batch.edge_index, plan)
    s, d = batch.edge_index
    hit = plan.masked[s] | plan.masked[d]
    eg = batch.batch[s]
    for gi in range(16):
        sel = hit & (eg == gi)
        assert (e2[sel] == ENC_EDGE).all()
    legacy = make_ae("legacy", mask_rate=0.7)
    with torch.no_grad():
        legacy.enc_edge_mask_token.fill_(ENC_EDGE)
    idx = utils.bool_mask_to_indexes(plan.masked, batch.ptr)
    _, e_leg = legacy.mask_x(batch.x.clone(), batch.ptr, idx, batch.edge_attr.clone(), batch.edge_index, 0.0)
    for gi in range(1, 16):
        sel = hit & (eg == gi)
        assert not (e_leg[sel] == ENC_EDGE).all(1).any()
