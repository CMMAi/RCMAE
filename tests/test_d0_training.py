"""Models, trainer (validation-only selection, bug A), runner smoke test with synthetic data."""
import inspect
import json
import os

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch, Data

import run_d0
from d0 import data as D
from d0 import models as MD
from d0 import splits as S
from d0 import trainer as T
from Models.model import DownstreamTaskModel
from helpers import make_graph

ARCH = dict(MD.DEFAULT_ARCH, gnn_hidden_dim=8, latent_dim=8, decoder_hidden_dim=8, head_num=2, _decoder_head_num=2)


def tiny_dataset(n, seed=0):
    out = []
    g = torch.Generator().manual_seed(seed)
    for i in range(n):
        gr = make_graph(6 + i % 4, i, seed=seed)
        y = torch.rand(1, 3, generator=g)
        out.append(Data(x=gr.x, edge_index=gr.edge_index, edge_attr=gr.edge_attr, yg=y, yp=y, idx=torch.tensor([i])))
    return out


def tiny_model(seed=0):
    torch.manual_seed(seed)
    gae = MD.build_autoencoder(73, 11, ARCH, "cpu")
    return MD.build_period_model(gae, ARCH, [4], 3, False, "cpu")


def test_vectorised_create_x_graph_equals_loop():
    m = tiny_model()
    b = Batch.from_data_list(tiny_dataset(5))
    latent = torch.randn(5, 8)
    got = m.create_x_graph(b.x, b.ptr, latent)
    ref = DownstreamTaskModel.create_x_graph(m, b.x, b.ptr, latent)
    assert torch.equal(got, ref)


def test_encoder_checkpoint_loads_strictly():
    p = os.path.join(os.path.dirname(os.path.dirname(__file__)), "weights", "M99_latent128")
    if not os.path.exists(os.path.join(p, "model.pt")):
        pytest.skip("no repo weights")
    arch, ta, nd = MD.read_encoder_dir(p)
    sd = MD.load_state_dict(p, "cpu")
    gae = MD.build_autoencoder(73, 11, arch, "cpu", sd)
    w = gae.graphLatentEncoder.conv_layers[0].lin_l.weight
    assert torch.equal(w, sd["graphLatentEncoder.conv_layers.0.lin_l.weight"])
    assert MD.encoder_layout(ta) == "full"


def step(model, b):
    return model(b.x, b.edge_index, b.edge_attr, b.batch, b.ptr), b.yg, None


def run_fit(epochs=6, **kw):
    m = tiny_model()
    res = T.fit(m, tiny_dataset(12), tiny_dataset(6, seed=1), step, epochs=epochs, lr=1e-2, batch_size=4,
                eval_batch_size=3, device="cpu", seed=0, groups={"a": [0], "b": [1], "c": [2]}, **kw)
    return m, res


def test_fit_selects_best_validation_epoch_and_restores_it():
    m, res = run_fit()
    h = res["history"]["val_loss"]
    assert res["best_epoch"] == int(np.argmin(h))
    m.load_state_dict(res["best_state"])
    pv, tv, mv = T.predict_all(m, tiny_dataset(6, seed=1), step, 5, "cpu")
    assert T.whole_set_loss(pv, tv, mv) == pytest.approx(h[res["best_epoch"]], rel=1e-5)


def test_fit_has_no_test_argument():
    params = inspect.signature(T.fit).parameters
    assert not any("test" in p for p in params)


def test_bug_a_head_is_optimised_and_moves():
    _, res = run_fit(epochs=2)
    info = res["optimizer_info"]
    assert info["head_in_optimizer"] and info["n_params_optimized"] == info["n_params_model"]
    assert info["head_abs_change_after_training"] > 0


def test_bug_a_guard_rejects_encoder_only_optimizer(monkeypatch):
    def enc_only(model, lr):
        return torch.optim.Adam(model.encoder.parameters(), lr=lr)
    monkeypatch.setattr(T, "build_optimizer", enc_only)
    with pytest.raises(RuntimeError):
        run_fit(epochs=1)


def test_linear_probe_freezes_encoder():
    torch.manual_seed(0)
    gae = MD.build_autoencoder(73, 11, ARCH, "cpu")
    m = MD.build_period_model(gae, ARCH, [4], 3, True, "cpu")
    enc0 = [p.detach().clone() for p in m.encoder.parameters()]
    res = T.fit(m, tiny_dataset(8), tiny_dataset(4, seed=1), step, epochs=2, lr=1e-2, batch_size=4, eval_batch_size=4,
                device="cpu", seed=0, groups={"a": [0, 1, 2]})
    assert all(torch.equal(a, b) for a, b in zip(enc0, m.encoder.parameters()))
    assert res["optimizer_info"]["n_params_optimized"] == res["optimizer_info"]["n_params_head"]


def test_masked_mse():
    p = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    t = torch.zeros(2, 2)
    m = torch.tensor([[True, False], [False, True]])
    assert float(T.masked_mse(p, t, m)) == pytest.approx((1 + 16) / 2)
    assert float(T.masked_mse(p, t)) == pytest.approx(30 / 4)


# ---------------------------------------------------------------- runner smoke (synthetic frames)
def synthetic_frames(ids):
    out = {}
    g = torch.Generator().manual_seed(3)
    for k, fid in enumerate(ids):
        gr = make_graph(6 + k % 5, k)
        x = gr.x.clone() * 10 + 0.1
        T3 = torch.sort(torch.rand(3, generator=g) + 0.5, descending=True).values
        out[fid] = D.Frame(fid, x, gr.edge_index, gr.edge_attr.clone() * 10 + 0.1, T3, None)
    return out


@pytest.fixture
def fake_env(monkeypatch, tmp_path):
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
    calls = {"test": 0}
    real = T.predict_all

    def counting(model, data, step_fn, bs, device):
        if len(data) == 10:  # the test set (10 frames); val has 8
            calls["test"] += 1
        return real(model, data, step_fn, bs, device)
    monkeypatch.setattr(T, "predict_all", counting)
    return tmp_path, calls, split


def smoke_args(out, **kw):
    a = ["--task", "natural_period", "--variant", "original", "--encoder", "none", "--config", "smoke",
         "--n_train", "12", "--epochs", "3", "--seeds", "0", "1", "--lrs", "0.01", "--out_root", str(out),
         "--gnn_hidden_dim", "8", "--latent_dim", "8", "--decoder_hidden_dim", "8", "--head_num", "2",
         "--_decoder_head_num", "2", "--device", "cpu"]
    for k, v in kw.items():
        a += [f"--{k}", str(v)]
    return a


def test_runner_smoke_record_and_single_test_pass(fake_env):
    out, calls, split = fake_env
    run_d0.main(smoke_args(out))
    assert calls["test"] == 2  # one test pass per run (2 seeds), none during training
    f = out / "natural_period" / "TxTyTtheta" / "original" / "smoke" / "split0_seed0_n12_lr0.01.json"
    rec = json.load(open(f))
    for k in ("config", "seed", "split_sha256", "n_train", "normalization", "history", "best_epoch", "val", "test",
              "optimizer", "env", "wall_min", "encoder"):
        assert k in rec, k
    assert rec["split_sha256"] == split["sha256"] and rec["sizes"] == {"train": 12, "val": 8, "test": 10}
    assert rec["target_names"] == ["Tx", "Ty", "Ttheta"]
    assert set(rec["history"]) == {"train_loss", "val_loss", "val_macro_R2", "lr"}
    assert not any("test" in k for k in rec["history"])
    assert rec["optimizer"]["head_in_optimizer"] and rec["optimizer"]["head_abs_change_after_training"] > 0
    assert "subset:degenerate" in rec["test"] and rec["test"]["subset:degenerate"]["n_frames"] == 4
    assert os.path.exists(str(f)[:-5] + ".pt")
    # resumable: a second call does nothing
    run_d0.main(smoke_args(out))
    assert calls["test"] == 2


def test_runner_constants_ignore_val_and_test_labels(fake_env, monkeypatch):
    out, calls, split = fake_env
    a = run_d0.parse_args(smoke_args(out))
    P1 = run_d0.prepare_period(a, split, "cpu")
    frames2 = synthetic_frames([f"model{i}" for i in range(1, 41)])
    for fid in split["test"] + split["val"]:
        frames2[fid].y_graph = frames2[fid].y_graph * 100
        frames2[fid].x = frames2[fid].x * 50
    rows2 = {fid: {"Tx": str(fr.y_graph[1].item()), "Ty": str(fr.y_graph[0].item()), "Ttheta": str(fr.y_graph[2].item()),
                   "degenerate": "False"} for fid, fr in frames2.items()}
    monkeypatch.setattr(D, "load_frames", lambda task, want, variant, roots, log=None: {f: frames2[f] for f in want})
    monkeypatch.setattr(D, "read_label_csv", lambda path=None: rows2)
    P2 = run_d0.prepare_period(a, split, "cpu")
    assert P1["consts"] == P2["consts"]
    assert np.array_equal(P1["scales"], P2["scales"])
    assert P1["ids"]["train"] == split["train_pool"][:12]


def test_label_sets_order():
    fr = synthetic_frames(["model1"])
    t = fr["model1"].y_graph
    rows = {"model1": {"Tx": str(t[2].item()), "Ty": str(t[0].item()), "Ttheta": str(t[1].item())}}
    new = D.period_targets(fr, "TxTyTtheta", rows)["model1"]
    old = D.period_targets(fr, "T123", rows)["model1"]
    assert torch.allclose(new, torch.stack([t[2], t[0], t[1]])) and torch.equal(old, t)
    rows["model1"]["Tx"] = "9.0"
    with pytest.raises(ValueError):
        D.period_targets(fr, "TxTyTtheta", rows)


def test_fit_keeps_state_of_best_epoch_not_last(monkeypatch):
    """Scripted validation losses 3, 1, 2, 5, 1: e* = 1 (earliest of the ties) and the returned
    state is the model after epoch 1, not after the last epoch."""
    script = iter([3.0, 1.0, 2.0, 5.0, 1.0])
    snaps = []

    def fake_predict_all(model, data, step_fn, bs, device):
        snaps.append({k: v.detach().clone() for k, v in model.state_dict().items()})
        v = next(script)
        return torch.full((2, 3), float(np.sqrt(v))), torch.zeros(2, 3), None
    monkeypatch.setattr(T, "predict_all", fake_predict_all)
    m = tiny_model()
    res = T.fit(m, tiny_dataset(8), tiny_dataset(2, seed=1), step, epochs=5, lr=1e-2, batch_size=4, eval_batch_size=2,
                device="cpu", seed=0, groups={"a": [0], "b": [1], "c": [2]})
    assert res["history"]["val_loss"] == pytest.approx([3.0, 1.0, 2.0, 5.0, 1.0])
    assert res["best_epoch"] == 1
    for k, v in res["best_state"].items():
        assert torch.equal(v, snaps[1][k]), k
    assert any(not torch.equal(res["best_state"][k], snaps[4][k]) for k in snaps[4])
