"""Linear probe support: `--hidden_dims 0` gives a linear head, and
`--freeze_encoder true` keeps every encoder weight fixed while the head trains."""
import sys

import torch

from helpers import ROOT, make_ae, make_batch

sys.path.insert(0, ROOT)
import run_d0  # noqa: E402
from d0 import models as MD  # noqa: E402


def _args(extra):
    return run_d0.parse_args(["--task", "natural_period", "--variant", "original", "--encoder", "none",
                              "--config", "probe_test"] + extra)


def test_hidden_dims_zero_means_linear_head():
    assert _args(["--hidden_dims", "0"]).hidden_dims == []
    assert _args(["--hidden_dims", "16"]).hidden_dims == [16]
    assert _args([]).hidden_dims == [16]          # task default unchanged
    assert _args(["--freeze_encoder", "true"]).freeze_encoder is True
    assert _args([]).freeze_encoder is False


def _model(hidden, freeze):
    gae = make_ae(masking="fixed", mask_rate=0.5, seed=0)
    arch = {"latent_dim": gae.latent_dim if hasattr(gae, "latent_dim") else 8,
            "position_dim": 6, "position_feature": True}
    return MD.build_period_model(gae, arch, hidden, 3, freeze, "cpu")


def test_linear_head_is_a_single_linear_layer():
    m = _model([], True)
    linears = [mod for mod in m.downstream_head.modules() if isinstance(mod, torch.nn.Linear)]
    assert len(linears) == 1


def test_frozen_encoder_does_not_change_head_does():
    torch.manual_seed(0)
    m = _model([], True)
    enc0 = {k: v.detach().clone() for k, v in m.encoder.state_dict().items()}
    head0 = [p.detach().clone() for p in m.downstream_head.parameters()]
    trainable = [p for p in m.parameters() if p.requires_grad]
    assert trainable and all(any(p is q for q in m.downstream_head.parameters()) for p in trainable)
    opt = torch.optim.Adam(trainable, lr=1e-2)
    b = make_batch()
    for _ in range(3):
        out = m(b.x, b.edge_index, b.edge_attr, b.batch, b.ptr)
        loss = (out ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    for k, v in m.encoder.state_dict().items():
        assert torch.equal(v, enc0[k]), k
    assert any(not torch.equal(p, q) for p, q in zip(m.downstream_head.parameters(), head0))
