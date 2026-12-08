"""Linear-probe alignment tool (tools/d0_probe_align.py): the captured head input is exactly what the
SGD probe head sees, the Adam replay reproduces the run_d0 trainer, and raw vs standardised ridge
behave as documented on near-constant features."""
import os
import sys

import torch

from helpers import ROOT, make_graph

sys.path.insert(0, os.path.join(ROOT, "tools"))
import d0_probe_align as A  # noqa: E402
import run_d0  # noqa: E402
from d0 import data as D  # noqa: E402
from d0 import models as MD  # noqa: E402
from d0 import normalization as N  # noqa: E402
from d0 import trainer as T  # noqa: E402

NAMES = ["Tx", "Ty", "Ttheta"]


def small_arch():
    arch = dict(MD.DEFAULT_ARCH)
    arch.update(gnn_hidden_dim=8, latent_dim=8, decoder_hidden_dim=8, head_num=2, _decoder_head_num=2)
    return arch


def tiny_P(n=24, seed=3):
    g = torch.Generator().manual_seed(seed)
    ids = [f"model{i}" for i in range(n)]
    frames, targets = {}, {}
    for k, fid in enumerate(ids):
        gr = make_graph(6 + k % 5, k)
        x = gr.x.clone() * 10 + 0.1
        x[:, 0:3] = torch.tensor([1.0 + k % 3, 2.0 + k % 2, 3.0 + k % 4])
        T3 = torch.rand(3, generator=g) + 0.5
        frames[fid] = D.Frame(fid, x, gr.edge_index, gr.edge_attr.clone() * 10 + 0.1, T3, None)
        targets[fid] = T3
    tr, va = ids[:16], ids[16:]
    consts = N.fit_input_constants(frames[f].x for f in tr)
    groups = {nm: [c] for c, nm in enumerate(NAMES)}
    scales, _ = N.fit_target_scales(torch.stack([targets[f] for f in tr]).numpy(), groups)
    ds = {k: D.build_graph_dataset(frames, i, targets, consts, "original", None, scales)
          for k, i in (("train", tr), ("val", va), ("test", va))}
    arch = small_arch()
    build = lambda gae: MD.build_period_model(gae, arch, [], 3, True, "cpu")  # noqa: E731
    P = dict(ds=ds, node_dim=73, edge_dim=11, arch=arch, state=None, build_model=build, groups=groups,
             names=NAMES, scales=scales)
    return P, frames, consts, tr


def test_head_input_is_first_node_position_and_mean_pooled_latent():
    from torch_geometric.nn import global_mean_pool
    P, frames, consts, tr = tiny_P()
    model = A.build_probe_model(P, 0, "cpu")
    H, Y, O = A.head_inputs(model, P["ds"]["train"], batch_size=5)
    assert H.shape == (16, 6 + 8)
    enc = model.encoder.eval()
    for i, f in enumerate(tr):
        xn, en = N.normalize_inputs(frames[f].x, frames[f].edge_attr, consts)
        z, _, _ = enc(xn, frames[f].edge_index, en, torch.zeros(xn.shape[0], dtype=torch.long))
        assert torch.allclose(H[i, :6], xn[0, :6])
        assert torch.allclose(H[i, 6:], global_mean_pool(z, torch.zeros(xn.shape[0], dtype=torch.long))[0], atol=1e-6)
    with torch.no_grad():
        assert torch.allclose(model.downstream_head(H), O, atol=1e-6)
    # same seed -> same encoder and head as run_d0.run_one builds
    again = A.build_probe_model(P, 0, "cpu")
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), again.state_dict().values()))


def test_adam_replay_matches_run_d0_trainer():
    P, *_ = tiny_P()
    model = A.build_probe_model(P, 1, "cpu")
    head0 = A.build_probe_model(P, 1, "cpu").downstream_head
    res = T.fit(model, P["ds"]["train"], P["ds"]["val"], run_d0.period_step, epochs=15, lr=0.01, batch_size=4,
                eval_batch_size=64, device="cpu", seed=1, groups=P["groups"])
    Htr, Ytr, _ = A.head_inputs(model, P["ds"]["train"])
    Hva, Yva, _ = A.head_inputs(model, P["ds"]["val"])
    _, info = A.adam_replay(head0, Htr, Ytr, Hva, Yva, lr=0.01, epochs=15, seed=1, batch_size=4)
    assert info["best_epoch"] == res["best_epoch"]
    model.load_state_dict(res["best_state"])
    w_fit = model.downstream_head[-1].weight.detach().double()
    assert abs(info["w_norm"] - float(w_fit.norm())) < 1e-4


def test_raw_ridge_needs_tiny_alpha_on_collapsed_features_std_does_not():
    g = torch.Generator().manual_seed(0)
    n = 80
    z = torch.randn(n, 4, generator=g, dtype=torch.float64)
    Y = z[:, :3] + 0.01 * torch.randn(n, 3, generator=g, dtype=torch.float64)
    H = torch.cat([torch.ones(n, 6, dtype=torch.float64), 0.5 + 4e-5 * z], 1)  # collapsed latent
    tr, va = slice(0, 50), slice(50, n)
    f_std, i_std = A.ridge_select(H[tr], Y[tr], H[va], Y[va], A.WIDE_ALPHAS, True)
    f_raw, i_raw = A.ridge_select(H[tr], Y[tr], H[va], Y[va], A.WIDE_ALPHAS, False)
    assert i_std["val_macro_R2"] > 0.99 and i_raw["val_macro_R2"] > 0.99
    assert i_raw["alpha"] < 1e-6 < i_std["alpha"]
    assert i_raw["w_norm_latent"] > 1e4  # weights of order 1 / feature std
