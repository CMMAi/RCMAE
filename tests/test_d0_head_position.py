"""--head_position false: the downstream head sees the encoder output only (+ load for static), as in MAE's
downstream heads; the encoder input keeps the position columns. Default (true) must leave everything unchanged."""
import json

import torch

import run_d0
from d0 import models as MD
from d0 import static as ST
from test_d0_training import ARCH, fake_env, smoke_args, tiny_dataset  # noqa: F401


def first_linear(m):
    return next(x for x in m.downstream_head if isinstance(x, torch.nn.Linear))


def test_period_head_input_width():
    gae = MD.build_autoencoder(73, 11, ARCH, "cpu")
    on = MD.build_period_model(gae, ARCH, [4], 3, False, "cpu")
    off = MD.build_period_model(gae, ARCH, [4], 3, False, "cpu", head_position=False)
    assert first_linear(on).in_features == ARCH["latent_dim"] + ARCH["position_dim"]
    assert first_linear(off).in_features == ARCH["latent_dim"] and off.position_feature is False


def test_static_head_input_width():
    gae = MD.build_autoencoder(73, 11, ARCH, "cpu")
    on = ST.build_static_model(gae, ARCH, [], False, "cpu")
    off = ST.build_static_model(gae, ARCH, [], False, "cpu", head_position=False)
    assert first_linear(on).in_features == ARCH["latent_dim"] + ARCH["position_dim"] + 2
    assert first_linear(off).in_features == ARCH["latent_dim"] + 2


def test_period_without_head_position_ignores_first_node_columns_only_through_encoder():
    """Without the head shortcut, the output still depends on the position columns (through the encoder)."""
    torch.manual_seed(0)
    gae = MD.build_autoencoder(73, 11, ARCH, "cpu")
    m = MD.build_period_model(gae, ARCH, [4], 3, False, "cpu", head_position=False).eval()
    b = tiny_dataset(1)[0]
    ptr = torch.tensor([0, b.x.shape[0]])
    batch = torch.zeros(b.x.shape[0], dtype=torch.long)
    y0 = m(b.x, b.edge_index, b.edge_attr, batch, ptr)
    x1 = b.x.clone()
    x1[:, :3] += 1.0  # grid counts change on every node
    y1 = m(x1, b.edge_index, b.edge_attr, batch, ptr)
    assert y0.shape == (1, 3) and not torch.allclose(y0, y1)


def test_default_tag_and_nohp_tag(tmp_path):
    a = run_d0.parse_args(smoke_args(tmp_path))
    assert a.head_position is True and a.config == "smoke" and run_d0.finetune_tag(a) == ""
    a = run_d0.parse_args(smoke_args(tmp_path, head_position="false"))
    assert a.config == "smoke_nohp" and a.config_base == "smoke" and run_d0.finetune_kwargs(a) == {}


def test_runner_nohp_record(fake_env):  # noqa: F811
    out, calls, _ = fake_env
    run_d0.main(smoke_args(out, head_position="false"))
    f = out / "natural_period" / "TxTyTtheta" / "original" / "smoke_nohp" / "split0_seed0_n12_lr0.01.json"
    rec = json.load(open(f))
    assert rec["config"] == "smoke_nohp" and rec["finetune"]["head_position"] is False
    assert rec["finetune"]["config_base"] == "smoke" and rec["finetune"]["lpft_epochs"] == 0


# ---------------------------------------------------------------- position-only head (--head_latent false, E6)
def test_position_only_head_widths_and_independence_from_encoder():
    gae = MD.build_autoencoder(73, 11, ARCH, "cpu")
    p = MD.build_period_model(gae, ARCH, [4], 3, True, "cpu", head_latent=False).eval()
    s = ST.build_static_model(gae, ARCH, [], True, "cpu", head_latent=False)
    assert first_linear(p).in_features == ARCH["position_dim"]
    assert first_linear(s).in_features == ARCH["position_dim"] + 2
    b = tiny_dataset(1)[0]
    ptr = torch.tensor([0, b.x.shape[0]])
    batch = torch.zeros(b.x.shape[0], dtype=torch.long)
    y0 = p(b.x, b.edge_index, b.edge_attr, batch, ptr)
    x1 = b.x.clone()
    x1[:, ARCH["position_dim"]:] += 1.0  # non-position columns change: the head must not see them
    assert torch.allclose(y0, p(x1, b.edge_index, b.edge_attr, batch, ptr))


def test_position_only_needs_position_columns():
    gae = MD.build_autoencoder(73, 11, ARCH, "cpu")
    import pytest
    with pytest.raises(ValueError):
        MD.build_period_model(gae, ARCH, [4], 3, True, "cpu", head_position=False, head_latent=False)


def test_nolat_tag_and_arg_checks(tmp_path):
    import pytest
    a = run_d0.parse_args(smoke_args(tmp_path, head_latent="false", freeze_encoder="true"))
    assert a.config == "smoke_nolat" and a.config_base == "smoke"
    with pytest.raises(SystemExit):
        run_d0.parse_args(smoke_args(tmp_path, head_latent="false"))  # encoder not frozen
