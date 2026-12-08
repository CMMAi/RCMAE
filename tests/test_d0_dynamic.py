"""Dynamic (NRHA) task: downsampling alignment, story pooling, padding / masks, frozen encoder, metrics, smoke run."""
import json
import os

import torch

import run_dyn
from d0 import dynamic as DY
from d0 import models as MD
from d0 import normalization as N


def fake_record(nx=2, ny=2, stories=3, T=53, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = {}
    for k in range(stories + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                idx[(i, j, k)] = len(idx)
    n = len(idx)
    x = torch.rand(n, 73, generator=g) * 50 + 1
    src, dst = [], []
    for (i, j, k), a in idx.items():
        x[a, 0:3] = torch.tensor([nx + 1, ny + 1, stories + 1], dtype=torch.float32)
        x[a, 3:6] = torch.tensor([i, j, k + 1], dtype=torch.float32)  # z index starts at 1 like the real frames
        for ax in range(3):
            nb = [i, j, k]
            nb[ax] += 1
            b = idx.get(tuple(nb))
            if b is not None:
                src += [a, b]
                dst += [b, a]
    ei = torch.tensor([src, dst])
    return {"x": x, "edge_index": ei, "edge_attr": torch.rand(ei.shape[1], 11, generator=g) * 10 + 1,
            "grid_num": torch.tensor([nx + 1, ny + 1, stories]), "disp": torch.randn(T, stories, 2, generator=g),
            "gm": torch.randn(T, 2, generator=g), "dt": 0.02, "eq": f"EQ{seed}", "pool": "p", "id": f"model{seed}"}


def write_fake_root(tmp, n=12):
    keys = []
    for s in range(n):
        r = fake_record(stories=2 + s % 3, T=40 + 7 * s, seed=s)
        d = tmp / "p" / r["id"]
        d.mkdir(parents=True)
        torch.save(r, d / "dynamic.pt")
        keys.append(f"p/{r['id']}")
    return keys


def test_downsample_alignment():
    r = fake_record(T=53)
    gm, disp = DY.downsample(r)
    assert gm.shape == (10, 10) and disp.shape == (10, 3, 2)
    # step j (1-based) = displacement at sample 5j - 1 (t = 0.1 j), inputs = samples 5(j-1) .. 5j - 1, X then Y
    assert torch.equal(disp[2], r["disp"][14])
    assert torch.equal(gm[2, :5], r["gm"][10:15, 0]) and torch.equal(gm[2, 5:], r["gm"][10:15, 1])


def test_story_index_ground_is_minus_one():
    r = fake_record(stories=3)
    st = DY.story_index(r["x"])
    assert int(st.min()) == -1 and int(st.max()) == 2
    assert bool(((r["x"][:, 5] == 1) == (st == -1)).all())


def items_of(recs_list, consts=None):
    recs = {f"k{i}": (r, *DY.downsample(r)) for i, r in enumerate(recs_list)}
    ids = list(recs)
    consts = consts or N.fit_input_constants(r["x"] for r in recs_list)
    g, d = DY.fit_scales(recs, ids)
    return DY.build_items(recs, ids, consts, g, d, N.normalize_inputs), d


def test_collate_pads_and_masks():
    items, _ = items_of([fake_record(stories=2, T=30, seed=1), fake_record(stories=4, T=55, seed=2)])
    b = DY.collate(items)
    assert b["gm"].shape == (2, 11, 10) and b["y"].shape == (2, 11, 4, 2)
    assert b["mask"][0].sum() == 6 * 2 and b["mask"][1].sum() == 11 * 4
    assert not b["mask"][0, 6:].any() and not b["mask"][0, :, 2:].any()
    assert torch.equal(b["lengths"], torch.tensor([6, 11]))


def make_model(freeze=False):
    arch = dict(MD.DEFAULT_ARCH, gnn_hidden_dim=8, latent_dim=8, head_num=2)
    gae = MD.build_autoencoder(73, 11, arch, "cpu")
    return DY.DynModel(gae.graphLatentEncoder, 8, freeze, hidden=8, head_hidden=8)


def test_story_embedding_is_mean_of_story_nodes():
    torch.manual_seed(0)
    items, _ = items_of([fake_record(stories=2, seed=3), fake_record(stories=3, seed=4)])
    b = DY.collate(items)
    m = make_model().eval()
    with torch.no_grad():
        ge, se = m.embeddings(b["graph"], 3)
        lat, _, _ = m.encoder(b["graph"].x, b["graph"].edge_index, b["graph"].edge_attr, b["graph"].batch)
    g = b["graph"]
    for gi in range(2):
        for s in range(items[gi]["S"]):
            sel = (g.batch == gi) & (g.story == s)
            assert torch.allclose(se[gi, s], lat[sel].mean(0), atol=1e-6)
        assert torch.allclose(ge[gi], lat[g.batch == gi].mean(0), atol=1e-6)
    assert torch.all(se[0, 2] == 0)  # padded story slot


def test_padding_does_not_change_predictions_or_loss():
    torch.manual_seed(0)
    items, _ = items_of([fake_record(stories=2, T=30, seed=5), fake_record(stories=4, T=55, seed=6)])
    m = make_model().eval()
    with torch.no_grad():
        alone = m(DY.collate(items[:1]))[0]
        both = m(DY.collate(items))[0, : alone.shape[0], : alone.shape[1]]
    assert torch.allclose(alone, both, atol=1e-5)
    b = DY.collate(items)
    p = torch.zeros_like(b["y"])
    p[~b["mask"]] = 1e6  # garbage in padded cells must not enter the loss
    assert torch.isfinite(DY.masked_mse(p, b["y"], b["mask"])) and float(DY.masked_mse(p, b["y"], b["mask"])) < 1e3


def test_causal_in_time():
    torch.manual_seed(0)
    items, _ = items_of([fake_record(stories=3, T=60, seed=7)])
    m = make_model().eval()
    b = DY.collate(items)
    with torch.no_grad():
        p0 = m(b)
        b["gm"][:, 8:] += 5.0
        p1 = m(b)
    assert torch.allclose(p0[:, :8], p1[:, :8], atol=1e-6) and not torch.allclose(p0[:, 8:], p1[:, 8:])


def test_frozen_encoder_gets_no_gradient():
    items, _ = items_of([fake_record(seed=8)])
    m = make_model(freeze=True)
    b = DY.collate(items)
    DY.masked_mse(m(b), b["y"], b["mask"]).backward()
    assert all(p.grad is None for p in m.encoder.parameters())
    assert all(p.grad is not None for p in m.gru.parameters())


def test_metrics_perfect_and_constant():
    items, d = items_of([fake_record(seed=9), fake_record(seed=10, stories=2)])
    perfect = DY.metrics([it["y"] for it in items], items, d)
    assert abs(perfect["series_R2"] - 1) < 1e-6 and abs(perfect["peak_R2"] - 1) < 1e-6
    assert perfect["roof_peak_rel_err"] < 1e-6
    zero = DY.metrics([torch.zeros_like(it["y"]) for it in items], items, d)
    assert zero["series_R2"] < 0.1 and zero["overall_R2"] < 0.1


def test_smoke_run_scratch(tmp_path):
    keys = write_fake_root(tmp_path / "data")
    split = {"train": keys[:6], "val": keys[6:9], "test": keys[9:]}
    sp = tmp_path / "split0.json"
    sp.write_text(json.dumps(split))
    run_dyn.main(["--data_root", str(tmp_path / "data"), "--split", str(sp), "--encoder", "none", "--config", "smoke",
                  "--n_train", "4", "--lrs", "0.01", "--seeds", "0", "--epochs", "3", "--hidden", "8",
                  "--out", str(tmp_path / "out")])
    f = tmp_path / "out" / "dynamic" / "smoke" / "split0_seed0_n4_lr0.01.json"
    rec = json.loads(f.read_text())
    assert rec["n_train"] == 4 and rec["test"]["n_frames"] == 3 and rec["encoder"]["layout"] == "scratch"
    assert os.path.exists(str(f)[:-5] + ".pt")


def test_smoke_run_frozen_random(tmp_path):
    """encoder none + --freeze_encoder true: a frozen random encoder (run_dyn asserts its weights do not change)."""
    keys = write_fake_root(tmp_path / "data")
    split = {"train": keys[:6], "val": keys[6:9], "test": keys[9:]}
    sp = tmp_path / "split0.json"
    sp.write_text(json.dumps(split))
    run_dyn.main(["--data_root", str(tmp_path / "data"), "--split", str(sp), "--encoder", "none", "--config", "fr",
                  "--freeze_encoder", "true", "--n_train", "4", "--lrs", "0.01", "--seeds", "0", "--epochs", "3",
                  "--hidden", "8", "--out", str(tmp_path / "out")])
    rec = json.loads((tmp_path / "out" / "dynamic" / "fr" / "split0_seed0_n4_lr0.01.json").read_text())
    assert rec["freeze_encoder"] is True and rec["encoder"]["layout"] == "random_frozen"


def test_encoder_lr_mult_groups_and_checks(tmp_path):
    import pytest
    m = make_model()
    opt = run_dyn.make_optimizer(m, 0.001, 0.1)
    enc = {id(p) for p in m.encoder.parameters()}
    lrs = {g["lr"]: {id(p) for p in g["params"]} for g in opt.param_groups}
    assert set(lrs) == {0.001, 0.0001} and lrs[0.0001] == enc and not (lrs[0.001] & enc)
    assert sum(len(g["params"]) for g in opt.param_groups) == len(list(m.parameters()))
    frozen = run_dyn.make_optimizer(make_model(freeze=True), 0.001, 1.0)
    assert len(frozen.param_groups) == 1
    with pytest.raises(SystemExit):
        run_dyn.parse_args(["--split", "s", "--encoder", "e", "--config", "c", "--n_train", "1",
                            "--freeze_encoder", "true", "--encoder_lr_mult", "0.1"])
