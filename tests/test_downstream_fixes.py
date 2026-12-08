"""Downstream fixes — period optimizer covers the head (A), node-level latent (B'), bool CLI (D)."""
import pytest
import torch
from torch_geometric.nn import global_mean_pool

from helpers import make_batch, make_ae, POS
from Models.model import DownstreamTaskModel
from Utils.training import build_optimizer, str2bool


def make_downstream(graph_level=True, freeze_encoder=False, seed=0):
    ae = make_ae("fixed", seed=seed)
    torch.manual_seed(seed + 1)
    return DownstreamTaskModel(
        pretrained_encoder=ae.graphLatentEncoder, latent_dim=8, hidden_dims=[16, 8], output_dim=3,
        position_dim=POS, position_feature=True, freeze_encoder=freeze_encoder, graph_level=graph_level,
    )


# ---------------------------------------------------------------- A: optimizer

def test_optimizer_covers_every_trainable_parameter_including_head():
    model = make_downstream()
    opt = build_optimizer(model, lr=1e-3)
    in_opt = {id(p) for g in opt.param_groups for p in g["params"]}
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert in_opt == trainable
    head = {id(p) for p in model.downstream_head.parameters()}
    assert head and head <= in_opt


def _one_step(model):
    batch = make_batch((9, 12, 7))
    opt = build_optimizer(model, lr=1e-2)
    out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.ptr)
    out.pow(2).mean().backward()
    opt.step()


def test_one_step_changes_head_weights():
    model = make_downstream()
    before = [p.detach().clone() for p in model.downstream_head.parameters()]
    _one_step(model)
    after = list(model.downstream_head.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after))


def test_frozen_encoder_stays_fixed_head_moves():
    model = make_downstream(freeze_encoder=True)
    enc_before = [p.detach().clone() for p in model.encoder.parameters()]
    head_before = [p.detach().clone() for p in model.downstream_head.parameters()]
    _one_step(model)
    assert all(torch.equal(b, a) for b, a in zip(enc_before, model.encoder.parameters()))
    assert any(not torch.equal(b, a) for b, a in zip(head_before, model.downstream_head.parameters()))


# ---------------------------------------------------------------- B': node-level latent

def _head_input(model, batch):
    store = {}

    def pre(_m, inp):
        store["x"] = inp[0].detach().clone()

    def enc_hook(_m, _i, out):
        store["latent"] = out[0].detach().clone()

    model.downstream_head.register_forward_pre_hook(pre)
    model.encoder.register_forward_hook(enc_hook)
    model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.ptr)
    return store


def test_node_level_head_gets_each_nodes_own_latent():
    batch = make_batch((9, 12, 7))
    model = make_downstream(graph_level=False)
    s = _head_input(model, batch)
    assert torch.equal(s["x"][:, POS:], s["latent"])
    assert torch.equal(s["x"][:, :POS], batch.x[:, :POS])


def test_graph_level_input_unchanged():
    batch = make_batch((9, 12, 7))
    model = make_downstream(graph_level=True)
    s = _head_input(model, batch)
    pooled = global_mean_pool(s["latent"], batch.batch)
    first = batch.x[batch.ptr[:-1], :POS]
    assert torch.equal(s["x"], torch.cat([first, pooled], dim=1))


# ---------------------------------------------------------------- D: bool CLI

@pytest.mark.parametrize("text,value", [("False", False), ("false", False), ("0", False), ("no", False),
                                        ("True", True), ("true", True), ("1", True), ("YES", True)])
def test_str2bool(text, value):
    assert str2bool(text) is value


def test_str2bool_rejects_garbage():
    import argparse
    with pytest.raises(argparse.ArgumentTypeError):
        str2bool("maybe")
