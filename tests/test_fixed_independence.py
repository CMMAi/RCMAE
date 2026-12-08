"""W2: batch independence of the fixed masking path, and a slow per-node reference for its semantics.

1. Batch independence: one plan sampled for a multi-graph batch; each graph run alone with its slice
   of the plan (re-indexed) must give the same outputs, latents, reconstruction mask and targets.
   Proves that no information flows between the graphs of a batch.
2. Slow reference: an obviously-correct per-node / per-edge Python loop of the fixed semantics
  . For many random plans on multi-graph batches, what the vectorised forward feeds the
   encoder and the decoder must be bitwise equal to the loop reference.
"""
import os

import pytest
import torch
from torch_geometric.data import Batch

from helpers import make_graph, make_ae, POS, ROOT
from Models.model import MaskPlan
from Utils import utils

REAL_TEST = os.path.join(ROOT, "tests", "fixtures", "legacy_data", "natural_period", "test")
N_REAL = 8  # real frames loaded (168-360 nodes each); keep RAM small

# Batched vs single-graph forward in float64 on CPU. Nothing is random once the plan is fixed and
# dropout is off, so the only admissible difference is floating-point reassociation (matmul blocking
# depends on the number of rows). float64 eps is 2.2e-16 and each output value is a chain of a few
# hundred multiply-adds, so honest differences are <= ~1e-13 relative; any leak between graphs moves
# values by ~1e-2 or more (deliberately introduced leaks moved them by 2.4e-2 to 0.3). Masks and targets are pure
# copies of input rows and must be exactly equal.
RTOL, ATOL = 1e-10, 1e-12


@pytest.fixture
def float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _graphs_synthetic(sizes, seed):
    gs = [make_graph(n, i, seed=seed) for i, n in enumerate(sizes)]
    for g in gs:
        g.x, g.edge_attr = g.x.double(), g.edge_attr.double()
    return gs


def _graphs_real(n):
    """Real frames, normalised as train.py does. Raw features reach ~3e8, where float64 rounding in
    the first GAT layer (~1e-8 absolute) is amplified by LayerNorm past any tight tolerance; the
    model only ever sees normalised features. The norm dict is shared by all loaded frames, so it
    carries no per-batch information into the independence check."""
    from Utils import normalization
    names = sorted(os.listdir(REAL_TEST))[:n]
    raw = [torch.load(os.path.join(REAL_TEST, m, "structure_graph_NodeAsNode.pt")) for m in names]
    gs, _ = normalization.normalize_dataset_wo_mask(raw)
    for g in gs:
        g.x, g.edge_attr = g.x.double(), g.edge_attr.double()
        g.y = None
    return gs


def _edge_ranges(batch):
    """Batch.from_data_list keeps each graph's edges contiguous and in order."""
    eg = batch.batch[batch.edge_index[0]]
    counts = torch.bincount(eg, minlength=batch.num_graphs)
    eptr = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
    assert torch.equal(eg, torch.repeat_interleave(torch.arange(batch.num_graphs), counts))
    return eptr


def _slice_plan(plan, batch, eptr, b):
    p0, p1 = int(batch.ptr[b]), int(batch.ptr[b + 1])
    e0, e1 = int(eptr[b]), int(eptr[b + 1])
    return MaskPlan(
        masked=plan.masked[p0:p1].clone(),
        noise=plan.noise[p0:p1].clone(),
        noise_src=plan.noise_src[p0:p1] - p0,
        edge_noise_src=plan.edge_noise_src[e0:e1] - e0,
    )


def _run(model, batch, plan):
    store = {}
    h = model.graphLatentEncoder.register_forward_hook(lambda _m, _i, out: store.__setitem__("enc", out[0]))
    try:
        with torch.no_grad():
            out, latent_dec, recon = model(batch.x, batch.edge_index, batch.edge_attr,
                                           batch.batch, batch.ptr, 0.1, plan=plan)
    finally:
        h.remove()
    return out, latent_dec, recon, store["enc"]


def _check_independence(gs, mask_rate, noise_rate, seed):
    model = make_ae("fixed", mask_rate=mask_rate, seed=seed, gnn_hidden_dim=16, latent_dim=16,
                    decoder_hidden_dim=16)
    model.eval()
    with torch.no_grad():  # non-zero tokens so masking is visible downstream
        for p in (model.enc_node_mask_token, model.enc_edge_mask_token,
                  model.dec_node_mask_token, model.dec_edge_mask_token):
            p.normal_()
    batch = Batch.from_data_list(gs)
    eptr = _edge_ranges(batch)
    if mask_rate > 0:
        torch.manual_seed(seed + 100)
        plan = model.sample_mask_plan(batch.batch, batch.ptr, batch.edge_index, noise_rate)
        assert plan.masked.any() and (noise_rate == 0 or plan.noise.any())
    else:
        plan = None
    out, lat, recon, enc = _run(model, batch, plan)
    assert out.dtype == torch.float64
    sel = utils.select_reconstruction(batch.x, out, recon, batch.ptr, POS)
    o_rows, y_rows = sel
    row_graph = batch.batch[recon]
    worst = 0.0
    for b, g in enumerate(gs):
        single = Batch.from_data_list([g])
        p0, p1 = int(batch.ptr[b]), int(batch.ptr[b + 1])
        sp = None if plan is None else _slice_plan(plan, batch, eptr, b)
        out_s, lat_s, recon_s, enc_s = _run(model, single, sp)
        assert torch.equal(recon_s, recon[p0:p1])
        for a, s in ((out[p0:p1], out_s), (lat[p0:p1], lat_s), (enc[p0:p1], enc_s)):
            assert torch.allclose(a, s, rtol=RTOL, atol=ATOL), float((a - s).abs().max())
            worst = max(worst, float((a - s).abs().max()))
        sel_s = utils.select_reconstruction(single.x, out_s, recon_s, single.ptr, POS)
        if sel_s is None:
            assert not (row_graph == b).any()
            continue
        o_s, y_s = sel_s
        assert torch.equal(y_rows[row_graph == b], y_s)
        assert torch.allclose(o_rows[row_graph == b], o_s, rtol=RTOL, atol=ATOL)
    print(f"max |batched - single| = {worst:.3e}")
    return worst


@pytest.mark.parametrize("mask_rate,noise_rate,seed", [
    (0.7, 0.5, 0), (0.3, 0.2, 1), (0.9, 1.0, 2), (0.5, 0.0, 3), (0.0, 0.0, 4),
])
def test_batch_independence_synthetic(float64, mask_rate, noise_rate, seed):
    gs = _graphs_synthetic((9, 12, 7, 15, 20, 6), seed=seed)
    _check_independence(gs, mask_rate, noise_rate, seed)


@pytest.mark.skipif(not os.path.isdir(REAL_TEST), reason="Data/natural_period/test not available")
@pytest.mark.parametrize("mask_rate,noise_rate,seed", [(0.7, 0.3, 0), (0.1, 1.0, 1)])
def test_batch_independence_real_frames(float64, mask_rate, noise_rate, seed):
    gs = _graphs_real(N_REAL)
    assert len({g.num_nodes for g in gs}) > 1
    _check_independence(gs, mask_rate, noise_rate, seed)


# ====================================================================== slow reference

def ref_apply(x, edge_attr, edge_index, batch, plan, enc_node_tok, enc_edge_tok, a):
    """Per-node / per-edge loop of the encoder-side masking."""
    n, e = x.shape[0], edge_index.shape[1]
    masked, noise = plan.masked.tolist(), plan.noise.tolist()
    g = batch.tolist()
    x_out = x.clone()
    for i in range(n):
        if masked[i] and not noise[i]:                 # token node: attributes -> token
            x_out[i, a:] = enc_node_tok[0]
        elif noise[i]:                                 # noise node: ORIGINAL attributes of source
            j = int(plan.noise_src[i])
            assert g[j] == g[i], "noise source must be in the same graph"
            x_out[i, a:] = x[j, a:]
    e_out = edge_attr.clone()
    for k in range(e):
        s, d = int(edge_index[0, k]), int(edge_index[1, k])
        tok_s, tok_d = masked[s] and not noise[s], masked[d] and not noise[d]
        if tok_s or tok_d:                             # token wins
            e_out[k] = enc_edge_tok[0]
        elif noise[s] or noise[d]:
            src = int(plan.edge_noise_src[k])
            assert g[int(edge_index[0, src])] == g[s], "edge noise source must be in the same graph"
            e_out[k] = edge_attr[src]                  # ORIGINAL value
    return x_out, e_out


def ref_remask(latent, e_in, edge_index, plan, dec_node_tok, dec_edge_tok):
    masked = plan.masked.tolist()
    lat_out = latent.clone()
    for i in range(latent.shape[0]):
        if masked[i]:
            lat_out[i] = dec_node_tok[0]
    e_out = e_in.clone()
    for k in range(edge_index.shape[1]):
        if masked[int(edge_index[0, k])] or masked[int(edge_index[1, k])]:
            e_out[k] = dec_edge_tok[0]
    return lat_out, e_out


def ref_decoder_input(x_in, lat_out, position_feature):
    if not position_feature:
        return lat_out.clone()
    rows = [torch.cat([x_in[i, :POS], lat_out[i]]) for i in range(x_in.shape[0])]
    return torch.stack(rows)


def random_plan(batch, gen):
    """A random valid plan built without the model's sampler (any quota, any same-graph sources)."""
    n, e = batch.num_nodes, batch.edge_index.shape[1]
    masked = torch.zeros(n, dtype=torch.bool)
    noise = torch.zeros(n, dtype=torch.bool)
    noise_src = torch.empty(n, dtype=torch.long)
    p_noise = float(torch.rand(1, generator=gen))
    for b in range(batch.num_graphs):
        p0, p1 = int(batch.ptr[b]), int(batch.ptr[b + 1])
        nb = p1 - p0
        k = int(torch.randint(0, nb + 1, (1,), generator=gen))
        for j in torch.randperm(nb, generator=gen)[:k].tolist():
            masked[p0 + j] = True
            noise[p0 + j] = bool(torch.rand(1, generator=gen) < p_noise)
        for i in range(p0, p1):
            noise_src[i] = p0 + int(torch.randint(0, nb, (1,), generator=gen))
    eg = batch.batch[batch.edge_index[0]].tolist()
    by_graph = {}
    for k, gk in enumerate(eg):
        by_graph.setdefault(gk, []).append(k)
    edge_noise_src = torch.empty(e, dtype=torch.long)
    for k, gk in enumerate(eg):
        pool = by_graph[gk]
        edge_noise_src[k] = pool[int(torch.randint(0, len(pool), (1,), generator=gen))]
    return MaskPlan(masked=masked, noise=noise, noise_src=noise_src, edge_noise_src=edge_noise_src)


def _capture_forward(model, batch, plan):
    """Run the vectorised forward and capture what the encoder and decoder actually receive."""
    cap = {}

    def pre(name):
        def hook(_m, args):
            cap[name] = (args[0].detach().clone(), args[2].detach().clone())
        return hook

    hooks = [
        model.graphLatentEncoder.conv_layers[0].register_forward_pre_hook(pre("enc_in")),
        model.graphLatentDecoder.conv_layers[0].register_forward_pre_hook(pre("dec_in")),
        model.graphLatentEncoder.register_forward_hook(
            lambda _m, _i, out: cap.__setitem__("latent", out[0].detach().clone())),
    ]
    try:
        with torch.no_grad():
            out, latent_dec, recon = model(batch.x, batch.edge_index, batch.edge_attr,
                                           batch.batch, batch.ptr, 0.1, plan=plan)
    finally:
        for h in hooks:
            h.remove()
    return out, latent_dec, recon, cap


CASES = [(seed, pf) for seed in range(24) for pf in (True, False)]


@pytest.mark.parametrize("seed,position_feature", CASES)
def test_vectorised_matches_loop_reference(seed, position_feature):
    gen = torch.Generator().manual_seed(1234 + seed)
    n_graphs = int(torch.randint(2, 6, (1,), generator=gen))
    sizes = torch.randint(3, 21, (n_graphs,), generator=gen).tolist()
    batch = Batch.from_data_list([make_graph(nn_, i, seed=seed) for i, nn_ in enumerate(sizes)])
    mask_rate = [0.1, 0.3, 0.5, 0.7, 0.9][seed % 5]
    model = make_ae("fixed", mask_rate=mask_rate, seed=seed, position_feature=position_feature)
    model.eval()
    with torch.no_grad():  # distinct tokens far from the sentinel range (0..0.6)
        for p in (model.enc_node_mask_token, model.enc_edge_mask_token,
                  model.dec_node_mask_token, model.dec_edge_mask_token):
            p.copy_(torch.randn(p.shape, generator=gen) - 100.0)
    if seed % 2 == 0:
        torch.manual_seed(seed)
        plan = model.sample_mask_plan(batch.batch, batch.ptr, batch.edge_index,
                                      noise_rate=[0.0, 0.3, 1.0][seed % 3])
    else:
        plan = random_plan(batch, gen)
    a = POS if position_feature else 0
    x0, e0 = batch.x.clone(), batch.edge_attr.clone()

    out, latent_dec, recon, cap = _capture_forward(model, batch, plan)
    assert torch.equal(batch.x, x0) and torch.equal(batch.edge_attr, e0)   # not in place
    assert torch.equal(recon, plan.masked)

    rx, re_ = ref_apply(x0, e0, batch.edge_index, batch.batch, plan,
                        model.enc_node_mask_token.detach(), model.enc_edge_mask_token.detach(), a)
    # direct calls
    vx, ve = model.apply_mask_plan(x0, e0, batch.edge_index, plan)
    assert torch.equal(vx, rx) and torch.equal(ve, re_)
    # what the encoder actually received inside forward
    assert torch.equal(cap["enc_in"][0], rx) and torch.equal(cap["enc_in"][1], re_)

    rl, rde = ref_remask(cap["latent"], re_, batch.edge_index, plan,
                         model.dec_node_mask_token.detach(), model.dec_edge_mask_token.detach())
    vl, vde = model.remask_with_plan(cap["latent"], re_, batch.edge_index, plan)
    assert torch.equal(vl, rl) and torch.equal(vde, rde)
    assert torch.equal(latent_dec, rl)

    rdi = ref_decoder_input(rx, rl, position_feature)
    assert torch.equal(cap["dec_in"][0], rdi)       # each node's own re-masked latent
    assert torch.equal(cap["dec_in"][1], rde)
    if position_feature:
        assert torch.equal(out[:, :POS], x0[:, :POS])
