"""Opt-in fine-tuning options of the D0 trainer: LP-FT (--lpft_epochs / --lpft_lr, Kumar et al. ICLR 2022)
and discriminative lr (--encoder_lr_mult). Defaults must leave the plain recipe bit-identical."""
import json
import os

import numpy as np
import pytest
import torch

import run_d0
from d0 import models as MD
from d0 import summary as SM
from d0 import trainer as T
from test_d0_static import static_args
from test_d0_static_tri import tri_env  # noqa: F401
from test_d0_training import ARCH, fake_env, smoke_args, step, tiny_dataset, tiny_model  # noqa: F401

GROUPS = {"a": [0], "b": [1], "c": [2]}
W = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights", "M99_latent128")
has_w = pytest.mark.skipif(not os.path.exists(os.path.join(W, "model.pt")), reason="no repo weights")


def fit(m=None, epochs=6, **kw):
    m = m or tiny_model()
    kw = {"lr": 1e-2, **kw}
    res = T.fit(m, tiny_dataset(12), tiny_dataset(6, seed=1), step, epochs=epochs, batch_size=4,
                eval_batch_size=3, device="cpu", seed=0, groups=GROUPS, **kw)
    return m, res


def snapshotting(monkeypatch, script=None):
    """predict_all stand-in: snapshot the model after every epoch; optional scripted val losses."""
    snaps, real = [], T.predict_all
    it = iter(script) if script is not None else None

    def fake(model, data, step_fn, bs, device):
        snaps.append({k: v.detach().clone() for k, v in model.state_dict().items()})
        if it is None:
            return real(model, data, step_fn, bs, device)
        v = next(it)
        return torch.full((2, 3), float(np.sqrt(v))), torch.zeros(2, 3), None
    monkeypatch.setattr(T, "predict_all", fake)
    return snaps


def enc_keys(m):
    return [k for k in m.state_dict() if k.startswith("encoder.")]


def head_keys(m):
    return [k for k in m.state_dict() if k.startswith("downstream_head.")]


def same(a, b, keys):
    return all(torch.equal(a[k], b[k]) for k in keys)


# ---------------------------------------------------------------- defaults unchanged
def test_fit_defaults_equal_explicit_off_values():
    _, r0 = fit()
    _, r1 = fit(lpft_epochs=0, lpft_lr=None, encoder_lr_mult=1.0)
    assert r0["history"] == r1["history"] and r0["best_epoch"] == r1["best_epoch"]
    assert all(torch.equal(r0["best_state"][k], r1["best_state"][k]) for k in r0["best_state"])
    assert set(r0["history"]) == {"train_loss", "val_loss", "val_macro_R2", "lr"}
    assert r0["best_stage"] is None
    assert "lpft" not in r0["optimizer_info"] and "param_groups" not in r0["optimizer_info"]


def test_fit_default_uses_plain_single_group_optimizer(monkeypatch):
    seen = []
    real = T.build_optimizer

    def spy(model, lr):
        opt = real(model, lr)
        seen.append((lr, len(opt.param_groups)))
        return opt
    monkeypatch.setattr(T, "build_optimizer", spy)
    monkeypatch.setattr(T, "build_group_optimizer", lambda *a, **k: pytest.fail("group optimizer on the default path"))
    fit(epochs=2)
    assert seen == [(1e-2, 1)]


def test_parse_args_defaults_leave_config_and_kwargs_alone(tmp_path):
    a = run_d0.parse_args(smoke_args(tmp_path))
    assert a.lpft_epochs == 0 and a.lpft_lr is None and a.encoder_lr_mult == 1.0
    assert a.config == "smoke" and not hasattr(a, "config_base")
    assert run_d0.finetune_kwargs(a) == {} and run_d0.finetune_tag(a) == ""
    assert run_d0.run_path(a, 0, 0.01).endswith(os.path.join("original", "smoke", "split0_seed0_n12_lr0.01.json"))


def test_plain_runner_record_has_no_finetune_fields(fake_env):
    out, _, _ = fake_env
    run_d0.main(smoke_args(out))
    rec = json.load(open(out / "natural_period" / "TxTyTtheta" / "original" / "smoke" / "split0_seed0_n12_lr0.01.json"))
    assert "finetune" not in rec and "lpft" not in rec["optimizer"] and "stage" not in rec["history"]
    assert not any(k.startswith("finetune.") for k in SM.flat_row(rec))


# ---------------------------------------------------------------- LP-FT stages
def test_lpft_stage1_freezes_encoder_head_moves_stage2_both_move(monkeypatch):
    snaps = snapshotting(monkeypatch)
    m = tiny_model()
    init = {k: v.detach().clone() for k, v in m.state_dict().items()}
    K, E = 3, 6
    _, res = fit(m, epochs=E, lpft_epochs=K, lpft_lr=3e-2)
    ek, hk = enc_keys(m), head_keys(m)
    assert ek and hk
    for e in range(K):  # stage 1: encoder bit-identical to the start, head moving
        assert same(snaps[e], init, ek), e
        assert not same(snaps[e], snaps[e - 1] if e else init, hk), e
    for e in range(K, E):  # stage 2: both move every epoch
        assert not same(snaps[e], snaps[e - 1], ek), e
        assert not same(snaps[e], snaps[e - 1], hk), e
    assert res["history"]["stage"] == [1] * K + [2] * (E - K)
    lp = res["optimizer_info"]["lpft"]
    assert lp["encoder_abs_change_stage1"] == 0.0 and lp["encoder_abs_change_stage2"] > 0
    n_model = res["optimizer_info"]["n_params_model"]
    n_head = res["optimizer_info"]["n_params_head"]
    assert lp["stage1"]["n_params_optimized"] == lp["stage1"]["n_params_trainable"] == n_head
    assert lp["stage1"]["n_params_encoder_trainable"] == 0
    assert lp["stage2"]["n_params_optimized"] == lp["stage2"]["n_params_trainable"] == n_model
    assert lp["stage1"]["epochs"] == K and lp["stage2"]["epochs"] == E - K
    assert all(p.requires_grad for p in m.parameters())  # encoder unfrozen again at the end


def test_lpft_stage_lrs_and_fresh_scheduler(monkeypatch):
    # rising val loss: the stage-1 scheduler (patience 0) halves lpft_lr every epoch; stage 2 must
    # start again at the run lr (fresh optimizer + scheduler)
    snapshotting(monkeypatch, script=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    _, res = fit(epochs=6, lpft_epochs=3, lpft_lr=0.04, lr=1e-3, patience=0, min_lr=1e-8)
    lrs = res["history"]["lr"]
    assert lrs[:3] == pytest.approx([0.04, 0.04, 0.02])  # lr logged before each epoch's scheduler step
    # a carried-over scheduler (best 1.0) would cut the lr right after epoch 3; the fresh one starts from 4.0
    assert lrs[3:] == pytest.approx([1e-3, 1e-3, 5e-4])
    assert res["optimizer_info"]["lpft"]["stage1"]["lr_initial"] == [0.04]
    assert res["optimizer_info"]["lpft"]["stage2"]["lr_initial"] == [1e-3]


def test_lpft_lr_defaults_to_run_lr():
    _, res = fit(epochs=4, lpft_epochs=2, lr=5e-3)
    assert res["optimizer_info"]["lpft"]["lpft_lr"] == 5e-3
    assert res["history"]["lr"][0] == pytest.approx(5e-3)


@pytest.mark.parametrize("script,best,stage", [
    ([3.0, 1.0, 2.0, 5.0, 4.0, 1.5], 1, 1),     # best in stage 1
    ([3.0, 2.0, 2.5, 1.0, 4.0, 0.5], 5, 2),     # best in stage 2
    ([3.0, 2.0, 1.0, 1.0, 4.0, 5.0], 2, 1),     # tie across the boundary: earliest (stage 1) wins
    ([3.0, 2.0, 2.0, 1.0, 1.0, 5.0], 3, 2),     # first stage-2 epoch
])
def test_lpft_best_epoch_bookkeeping_across_stages(monkeypatch, script, best, stage):
    snaps = snapshotting(monkeypatch, script=script)
    _, res = fit(epochs=6, lpft_epochs=3)
    assert res["best_epoch"] == best and res["best_stage"] == stage
    assert res["optimizer_info"]["lpft"]["best_stage"] == stage
    for k, v in res["best_state"].items():
        assert torch.equal(v, snaps[best][k]), k


def test_lpft_early_stop_counts_only_in_stage2(monkeypatch):
    snapshotting(monkeypatch, script=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    _, res = fit(epochs=8, lpft_epochs=4, early_stop=2)
    # stage 1 never stops; stage 2 restarts the counter at epoch 4 and stops after 2 epochs without a new best
    assert res["optimizer_info"]["epochs_run"] == 6 and res["history"]["stage"] == [1] * 4 + [2] * 2


def test_lpft_rejects_bad_settings():
    with pytest.raises(ValueError):
        fit(epochs=3, lpft_epochs=3)
    torch.manual_seed(0)
    frozen = MD.build_period_model(MD.build_autoencoder(73, 11, ARCH, "cpu"), ARCH, [4], 3, True, "cpu")
    with pytest.raises(ValueError):
        fit(frozen, epochs=3, lpft_epochs=1)


# ---------------------------------------------------------------- discriminative lr
def test_group_optimizer_lrs_and_coverage():
    m = tiny_model()
    opt = T.build_group_optimizer(m, 1e-3, 0.1)
    by = {g["name"]: g for g in opt.param_groups}
    assert by["head"]["lr"] == pytest.approx(1e-3) and by["encoder"]["lr"] == pytest.approx(1e-4)
    enc = {id(p) for p in m.encoder.parameters()}
    assert {id(p) for p in by["encoder"]["params"]} == enc
    assert {id(p) for p in by["head"]["params"]} == {id(p) for p in m.parameters()} - enc
    T.check_optimizer(m, opt)  # optimizer guard passes


def test_fit_encoder_lr_mult_param_groups_and_min_lr(monkeypatch):
    snapshotting(monkeypatch, script=[1.0, 2.0, 3.0, 4.0])
    _, res = fit(epochs=4, lr=1e-3, encoder_lr_mult=0.1, patience=0, min_lr=1e-6)
    pg = {g["name"]: g for g in res["optimizer_info"]["param_groups"]}
    assert pg["head"]["lr_initial"] == pytest.approx(1e-3) and pg["encoder"]["lr_initial"] == pytest.approx(1e-4)
    assert pg["encoder"]["min_lr"] == pytest.approx(1e-7) and pg["head"]["min_lr"] == pytest.approx(1e-6)
    assert pg["head"]["n_params"] + pg["encoder"]["n_params"] == res["optimizer_info"]["n_params_model"]
    h = res["history"]
    assert np.allclose(np.array(h["lr_encoder"]) / np.array(h["lr"]), 0.1)  # ratio kept through reductions
    assert h["lr"] == pytest.approx([1e-3, 1e-3, 5e-4, 2.5e-4])


def test_lpft_with_encoder_lr_mult(monkeypatch):
    snapshotting(monkeypatch, script=[1.0, 0.9, 0.8, 0.7, 0.6])
    _, res = fit(epochs=5, lpft_epochs=2, lpft_lr=0.03, lr=1e-3, encoder_lr_mult=0.1)
    h = res["history"]
    assert h["lr"] == pytest.approx([0.03, 0.03, 1e-3, 1e-3, 1e-3])
    assert h["lr_encoder"][:2] == [None, None] and h["lr_encoder"][2:] == pytest.approx([1e-4] * 3)
    lp = res["optimizer_info"]["lpft"]
    assert len(lp["stage1"]["lr_initial"]) == 1 and lp["stage2"]["lr_initial"] == pytest.approx([1e-3, 1e-4])


def test_scratch_model_with_encoder_lr_mult_trains_encoder():
    m = tiny_model()
    e0 = [p.detach().clone() for p in m.encoder.parameters()]
    _, res = fit(m, epochs=2, encoder_lr_mult=0.1)
    assert any(not torch.equal(a, b) for a, b in zip(e0, m.encoder.parameters()))


# ---------------------------------------------------------------- optimizer guard
def test_od1_guard_rejects_group_optimizer_missing_encoder(monkeypatch):
    def head_only(model, lr, mult):
        enc = T.encoder_param_ids(model)
        return torch.optim.Adam([p for p in model.parameters() if id(p) not in enc], lr=lr)
    monkeypatch.setattr(T, "build_group_optimizer", head_only)
    with pytest.raises(RuntimeError):
        fit(epochs=1, encoder_lr_mult=0.1)


def test_od1_guard_checks_stage2_of_lpft(monkeypatch):
    calls = []

    def head_only_always(model, lr):  # fine for stage 1 (encoder frozen), wrong for stage 2
        calls.append(lr)
        return torch.optim.Adam(model.downstream_head.parameters(), lr=lr)
    monkeypatch.setattr(T, "build_optimizer", head_only_always)
    with pytest.raises(RuntimeError):
        fit(epochs=4, lpft_epochs=2, lpft_lr=0.03)
    assert calls == [0.03, 1e-2]  # stage 1 passed the guard, stage 2 was refused


def test_od1_guard_still_rejects_encoder_only_default(monkeypatch):
    monkeypatch.setattr(T, "build_optimizer", lambda model, lr: torch.optim.Adam(model.encoder.parameters(), lr=lr))
    with pytest.raises(RuntimeError):
        fit(epochs=1)


# ---------------------------------------------------------------- runner switches / records
def _args(tmp_path, encoder="none", **kw):
    a = smoke_args(tmp_path, **kw)
    a[a.index("--encoder") + 1] = encoder
    return a


@pytest.mark.parametrize("kw", [
    {"lpft_epochs": 2},                                   # scratch: refused
    {"encoder": W, "lpft_epochs": 2, "freeze_encoder": "true"},
    {"encoder": W, "lpft_epochs": 3},                     # == epochs: no stage 2
    {"encoder": W, "lpft_lr": 0.01},                      # lpft_lr without lpft
    {"encoder": W, "encoder_lr_mult": 0.1, "freeze_encoder": "true"},
    {"encoder": W, "encoder_lr_mult": 0},
    {"encoder": W, "lpft_epochs": -1},
])
def test_switch_rejections(tmp_path, kw):
    with pytest.raises(SystemExit):
        run_d0.parse_args(_args(tmp_path, **kw))


def test_config_tags(tmp_path):
    a = run_d0.parse_args(_args(tmp_path, encoder_lr_mult=0.1))  # scratch + mult: allowed control
    assert a.config == "smoke_elr0.1" and a.config_base == "smoke"
    assert run_d0.finetune_kwargs(a) == {"encoder_lr_mult": 0.1}
    a = run_d0.parse_args(_args(tmp_path, encoder=W, lpft_epochs=2, lpft_lr=0.03, encoder_lr_mult=0.1))
    assert a.config == "smoke_lpft2_lplr0.03_elr0.1"
    assert os.path.join("smoke_lpft2_lplr0.03_elr0.1", "split0_seed0_n12_lr0.01.json") in run_d0.run_path(a, 0, 0.01)
    a = run_d0.parse_args(_args(tmp_path, encoder=W, lpft_epochs=2))
    assert a.config == "smoke_lpft2" and run_d0.finetune_kwargs(a) == {"lpft_epochs": 2, "lpft_lr": None}


@has_w
def test_runner_lpft_period_record(fake_env):
    out, calls, _ = fake_env
    run_d0.main(_args(out, encoder=W, lpft_epochs=2, lpft_lr=0.03, encoder_lr_mult=0.1))
    f = out / "natural_period" / "TxTyTtheta" / "original" / "smoke_lpft2_lplr0.03_elr0.1" / "split0_seed0_n12_lr0.01.json"
    rec = json.load(open(f))
    ft = rec["finetune"]
    assert rec["config"] == "smoke_lpft2_lplr0.03_elr0.1" and ft["config_base"] == "smoke"
    assert ft["lpft_epochs"] == 2 and ft["lpft_lr"] == 0.03 and ft["lpft_lr_source"] == "--lpft_lr"
    assert ft["encoder_lr_mult"] == 0.1 and ft["stage2_lr"] == 0.01 and ft["best_stage"] in (1, 2)
    assert ft["best_stage"] == (1 if rec["best_epoch"] < 2 else 2)
    pps = ft["params_per_stage"]
    assert pps["stage1"]["n_params_encoder_trainable"] == 0
    assert pps["stage2"]["n_params_optimized"] == rec["optimizer"]["n_params_model"]
    assert rec["history"]["stage"] == [1, 1, 2]
    assert calls["test"] == 2
    row = SM.flat_row(rec)
    assert row["config"] == "smoke_lpft2_lplr0.03_elr0.1" and row["finetune.best_stage"] == ft["best_stage"]


@has_w
def test_runner_lpft_static_tri_record(tri_env, tmp_path):
    a = static_args(tmp_path, static_labels="tri", lpft_epochs=1, encoder_lr_mult=0.5)
    a[a.index("--encoder") + 1] = W
    run_d0.main(a)
    f = tmp_path / "static_linear" / "static_tri" / "original" / "smoke_lpft1_elr0.5" / "split0_seed0_n10_lr0.001.json"
    rec = json.load(open(f))
    assert rec["finetune"]["lpft_lr"] == 0.001 and rec["finetune"]["lpft_lr_source"] == "run lr"
    assert rec["static_labels"] == "tri" and rec["history"]["stage"] == [1, 2, 2]
    assert rec["finetune"]["params_per_stage"]["stage1"]["n_params_encoder_trainable"] == 0


# ---------------------------------------------------------------- job lists
# (task, n values, epochs, plain fixC_M30 lines): the period list runs 3000 epochs
# and also holds the plain fixC_M30 full fine-tuning at the same budget
LISTS = {"lpft_period_smalln.txt": ("natural_period", [10, 25, 50, 100], 3000, True),
         "lpft_static_linear_tri.txt": ("static_linear", [10, 25, 50], 2000, False),
         "lpft_static_nonlinear_tri.txt": ("static_nonlinear", [10, 25, 50], 2000, False)}


@pytest.mark.parametrize("name", sorted(LISTS))
def test_lpft_job_lists_parse_and_never_collide(name, tmp_path):
    task, ns, epochs, plain = LISTS[name]
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "jobs", "d0_lists", name)
    text = open(p, encoding="utf-8").read()
    body = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    assert f"--array=0-{len(body) - 1}%3" in text and "D0_OUT=results_d0_lpft" in text and "\r" not in text
    paths, configs = set(), set()
    n_plain = 0
    for ln in body:
        f = ln.split()
        assert f[0] == task and f[1] == "corrected" and f[8] == "0,1,2,3,4" and int(f[6]) in ns
        enc = "none" if f[3] == "none" else "ENC_DIR"  # parse_args does not open the encoder folder
        a = run_d0.parse_args(["--task", f[0], "--variant", f[1], "--config", f[2], "--encoder", enc, "--labels", f[4],
                               "--split", f[5], "--n_train", f[6], "--lrs", *f[7].split(","),
                               "--out_root", str(tmp_path)] + f[9:])
        assert a.epochs == epochs and a.early_stop == 0
        configs.add(a.config)
        for lr in a.lrs:
            for s in a.seeds:
                q = run_d0.run_path(a, s, lr)
                assert q not in paths, q
                paths.add(q)
                n_plain += a.config == "fixC_M30"
    assert "scratch" in configs and ("fixC_M30" in configs) == plain
    assert len(paths) - n_plain == len(ns) * 6 * 10
