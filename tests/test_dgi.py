"""Deep Graph Infomax baseline (train_dgi.py): corruption stays inside each graph, the loss trains the encoder,
and the checkpoint loads into a GraphAutoEncoder like an RCMAE encoder."""
import json
import os
import sys
from pathlib import Path

import torch

from helpers import ROOT, make_ae, make_batch


def test_corruption_permutes_rows_within_each_graph():
    import train_dgi as D
    b = make_batch()
    xc = D.corrupt(b.x, b.batch, torch.Generator().manual_seed(0))
    assert xc.shape == b.x.shape and not torch.equal(xc, b.x)
    for g in range(b.num_graphs):
        m = b.batch == g
        rows = {tuple(r.tolist()) for r in b.x[m]}
        assert {tuple(r.tolist()) for r in xc[m]} == rows  # same rows, only within the graph


def test_loss_finite_and_reaches_encoder():
    import train_dgi as D
    torch.manual_seed(0)
    gae = make_ae("fixed", mask_rate=0.3)
    m = D.GraphDGI(gae.graphLatentEncoder, 8)
    b = make_batch()
    loss, acc = m(b.x, b.edge_index, b.edge_attr, b.batch, b.num_graphs)
    assert torch.isfinite(loss) and 0 <= float(acc) <= 1
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in gae.graphLatentEncoder.parameters())
    assert m.W.grad is not None


def test_loss_drops_when_training():
    import train_dgi as D
    torch.manual_seed(0)
    gae = make_ae("fixed", mask_rate=0.3)
    m = D.GraphDGI(gae.graphLatentEncoder, 8)
    b = make_batch()
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    first = None
    for _ in range(60):
        loss, _ = m(b.x, b.edge_index, b.edge_attr, b.batch, b.num_graphs)
        first = float(loss) if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(loss) < first


def test_tiny_run_checkpoint_loads_as_autoencoder(tmp_path, monkeypatch):
    import train_dgi as D
    import train
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "argv", [
        "train_dgi.py", "--data_root", os.path.join(ROOT, "tests", "fixtures", "legacy_data", "natural_period"), "--dataset_name", "test",
        "--data_num", "6", "--epoch_num", "2", "--batch_size", "2", "--latent_dim", "8", "--gnn_hidden_dim", "8",
        "--decoder_hidden_dim", "8", "--ckpt_dir", str(tmp_path / "R")])
    a = train.parse_args()
    D.main(a)
    run = Path(list((tmp_path / "R" / "test").iterdir())[0])
    ta = json.loads((run / "training_args.json").read_text())
    assert ta["ssl"] == "dgi" and (run / "norm_dict.json").exists()
    ck = torch.load(run / "model.pt", weights_only=False)
    from Models.model import GraphAutoEncoder
    gae = GraphAutoEncoder(node_dim=73, edge_dim=11, gnn_num_layers=ta["gnn_num_layers"], head_num=ta["head_num"],
                           gnn_hidden_dim=8, latent_dim=8, position_dim=6, device="cpu", decoder_hidden_dim=8,
                           decoder_layers=ta["decoder_layers"], decoder_head_num=ta["_decoder_head_num"],
                           norm=ta["norm"], act=ta["act"], decoder_type=ta["decoder_type"], position_feature=True,
                           mask_rate=0.3, masking="fixed")
    gae.load_state_dict(ck["model"], strict=True)
    hist = json.loads((run / "loss.json").read_text())["history"]
    assert len(hist) == 2 and all(all(map(lambda v: v == v, r)) for r in hist)
