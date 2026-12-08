"""Fixed masking (bugs B, C, C2 fixed) on the reduced P1 (31 / 4) and P1b (49 / 7) layouts.

Real bundled frames, normalised, dropped and (P1b) joined with the bundled rebar sidecars, batched;
a MaskPlan is sampled by the model itself and then injected, so the checks below see exactly what
the training loop sees:
  - node masking covers the whole reduced attribute block (columns 6:), position columns kept,
  - edge masking hits every graph of the batch (bug C: only the last graph's edges were masked),
  - remask (decoder input) replaces every masked node's latent and every edge touching it,
  - the decoder reconstructs node_dim - 6 columns (43 for P1b, 25 for P1) and
    select_reconstruction returns exactly the masked rows over those columns.
"""
import os

import pytest
import torch
from torch_geometric.data import Batch

from helpers import POS, ROOT, make_ae
from Models.losses import MSE
from Utils import feature_layout as fl
from Utils import normalization
from Utils import rebar_features as rf
from Utils import utils

FIXTURES = os.path.join(ROOT, "tests", "fixtures", "p1b_rebar")
BUNDLED = os.path.join(ROOT, "tests", "fixtures", "legacy_data", "natural_period", "test")


def layout_batch(rebar, n=4):
    names = sorted(os.listdir(BUNDLED), key=lambda s: int("".join(c for c in s if c.isdigit()) or 0))
    raw = [torch.load(os.path.join(BUNDLED, m, "structure_graph_NodeAsNode.pt")) for m in names[:n]]
    normed, _ = normalization.normalize_dataset_wo_mask(raw)
    graphs = [fl.drop_capacity_features(g) for g in normed]
    if rebar:
        rf.attach_rebar_features(graphs, FIXTURES)
    batch = Batch.from_data_list(graphs)
    batch.x, batch.edge_attr = batch.x.float(), batch.edge_attr.float()
    return batch


def distinct_tokens(model):
    with torch.no_grad():
        model.enc_node_mask_token.copy_(-3.0 - torch.arange(model.enc_node_mask_token.numel()).float()[None] / 100)
        model.enc_edge_mask_token.copy_(-5.0 - torch.arange(model.enc_edge_mask_token.numel()).float()[None] / 100)
        model.dec_node_mask_token.fill_(-7.0)
        model.dec_edge_mask_token.fill_(-9.0)


@pytest.mark.parametrize("rebar,node_dim,edge_dim", [(True, 49, 7), (False, 31, 4)])
def test_fixed_mask_plan_on_reduced_layout(rebar, node_dim, edge_dim):
    batch = layout_batch(rebar)
    assert batch.x.shape[1] == node_dim and batch.edge_attr.shape[1] == edge_dim
    model = make_ae("fixed", mask_rate=0.7, node_dim=node_dim, edge_dim=edge_dim)
    distinct_tokens(model)
    attr = node_dim - POS
    assert model.enc_node_mask_token.shape == (1, attr)
    assert model.enc_edge_mask_token.shape == (1, edge_dim) and model.dec_edge_mask_token.shape == (1, edge_dim)
    assert model.graphLatentDecoder.output_dim == attr

    torch.manual_seed(5)
    plan = model.sample_mask_plan(batch.batch, batch.ptr, batch.edge_index, 0.3)
    model.validate_mask_plan(plan, batch.x, batch.edge_index, batch.batch)
    counts = (batch.ptr[1:] - batch.ptr[:-1]).tolist()
    per_graph = [int(plan.masked[batch.ptr[b]:batch.ptr[b + 1]].sum()) for b in range(len(counts))]
    assert per_graph == [int(c * 0.7) for c in counts]
    token = plan.masked & ~plan.noise
    assert token.any() and plan.noise.any()

    # encoder input
    x_in, e_in = model.apply_mask_plan(batch.x, batch.edge_attr, batch.edge_index, plan)
    assert torch.equal(x_in[:, :POS], batch.x[:, :POS])                         # positions kept
    assert torch.equal(x_in[token, POS:], model.enc_node_mask_token.detach().expand(int(token.sum()), attr))
    assert torch.equal(x_in[~plan.masked], batch.x[~plan.masked])
    nz = plan.noise.nonzero().flatten()
    assert torch.equal(x_in[nz, POS:], batch.x[plan.noise_src[nz], POS:])       # whole reduced block copied
    if rebar:  # the ratio columns are masked like every other attribute
        assert (x_in[token][:, fl.REBAR_NODE_COLS] < -2).all()
    src, dst = batch.edge_index
    hit_token = token[src] | token[dst]
    e_graph = batch.batch[src]
    tok_e = model.enc_edge_mask_token.detach()
    for b in range(len(counts)):
        sel = hit_token & (e_graph == b)
        assert sel.any(), f"no masked edge in graph {b}"
        assert torch.equal(e_in[sel], tok_e.expand(int(sel.sum()), edge_dim))
    untouched = ~(plan.masked[src] | plan.masked[dst])
    assert torch.equal(e_in[untouched], batch.edge_attr[untouched])

    # decoder input (remask) and output
    store = {}
    model.graphLatentDecoder.register_forward_hook(
        lambda m, inp, out: store.update(latent=inp[0], edge_attr=inp[5], x=inp[1]))
    out, latent, recon = model(batch.x.clone(), batch.edge_index, batch.edge_attr,
                               batch.batch, batch.ptr, 0.3, plan=plan)
    assert torch.equal(recon, plan.masked)
    assert (store["latent"][plan.masked] == -7.0).all() and not (store["latent"][~plan.masked] == -7.0).all(1).any()
    hit_masked = plan.masked[src] | plan.masked[dst]
    assert (store["edge_attr"][hit_masked] == -9.0).all()
    for b in range(len(counts)):
        assert (hit_masked & (e_graph == b)).any()
    assert torch.equal(store["edge_attr"][~hit_masked], batch.edge_attr[~hit_masked])
    assert out.shape == (batch.x.shape[0], node_dim)
    assert torch.equal(out[:, :POS], batch.x[:, :POS])

    o, y = utils.select_reconstruction(batch.x, out, recon, batch.ptr, POS)
    assert o.shape == y.shape == (int(plan.masked.sum()), attr)
    assert torch.equal(y, batch.x[plan.masked, POS:])
    loss = MSE()(o, y)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.enc_node_mask_token.grad is not None and model.enc_edge_mask_token.grad.abs().sum() > 0
