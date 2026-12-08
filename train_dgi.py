"""Deep Graph Infomax (Velickovic et al., ICLR 2019) pretraining of the same graph encoder as train.py.

Alternative self-supervised baseline for the RCMAE comparison. Everything but the
objective is shared with train.py: data loading, normalisation, split (seed 731), encoder (GraphLatentEncoder
inside a GraphAutoEncoder of the same architecture), optimiser, scheduler, epochs and batch size.

Objective (per graph of the batch): node embeddings h_i = E(x, A); graph summary s = sigmoid(mean_i h_i);
corrupted graph = the same graph with its node-feature rows randomly permuted among its own nodes (edges and
edge features unchanged; the DGI corruption); bilinear discriminator D(h, s) = h^T W s;
loss = BCE(D(h_i, s), 1) + BCE(D(h~_i, s), 0), averaged over the nodes of the batch.

The checkpoint model.pt holds the state dict of the whole GraphAutoEncoder (trained encoder; decoder and mask
tokens untouched from initialisation) so that the downstream code loads it like an RCMAE encoder, plus the
discriminator weight under "dgi_W". training_args.json records ssl = "dgi".

usage: python train_dgi.py <the train.py arguments for the architecture, data and schedule>
"""
import json
import sys
import time
from copy import deepcopy
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import random_split
from torch_geometric.loader import DataLoader
from torch_geometric.utils import scatter

import train as T
from Models.model import GraphAutoEncoder
from Utils import dataset, feature_layout, normalization
from Utils.training import make_run_dir


def corrupt(x, batch, generator=None):
    """Permute the node-feature rows of every graph among its own nodes."""
    perm = torch.empty(x.shape[0], dtype=torch.long, device=x.device)
    for g in torch.unique(batch):
        idx = (batch == g).nonzero().flatten()
        perm[idx] = idx[torch.randperm(idx.numel(), generator=generator, device="cpu").to(x.device)]
    return x[perm]


class GraphDGI(nn.Module):
    def __init__(self, encoder, latent_dim):
        super().__init__()
        self.encoder = encoder
        self.W = nn.Parameter(torch.empty(latent_dim, latent_dim))
        nn.init.xavier_uniform_(self.W)

    def embed(self, x, edge_index, edge_attr, batch):
        h, _, _ = self.encoder(x, edge_index, edge_attr, batch)
        return h

    def scores(self, h, s, batch):
        return (h * (s @ self.W.t())[batch]).sum(dim=1)

    def forward(self, x, edge_index, edge_attr, batch, num_graphs):
        h = self.embed(x, edge_index, edge_attr, batch)
        h_neg = self.embed(corrupt(x, batch), edge_index, edge_attr, batch)
        s = torch.sigmoid(scatter(h, batch, dim=0, dim_size=num_graphs, reduce="mean"))
        pos, neg = self.scores(h, s, batch), self.scores(h_neg, s, batch)
        loss = F.binary_cross_entropy_with_logits(pos, torch.ones_like(pos)) + \
            F.binary_cross_entropy_with_logits(neg, torch.zeros_like(neg))
        acc = 0.5 * ((pos > 0).float().mean() + (neg < 0).float().mean())
        return loss, acc


def run_epoch(model, loader, device, opt=None):
    model.train(opt is not None)
    tot = acc = n = 0.0
    for b in loader:
        b = b.to(device)
        with torch.set_grad_enabled(opt is not None):
            loss, a = model(b.x, b.edge_index, b.edge_attr, b.batch, b.num_graphs)
        if opt is not None:
            opt.zero_grad()
            loss.backward()
            opt.step()
        tot += float(loss)
        acc += float(a)
        n += 1
    return tot / max(n, 1), acc / max(n, 1)


def main(args):
    if args.drop_capacity_features or args.add_rebar_features or args.holdout != "none":
        raise SystemExit("train_dgi.py supports the full (corrected) layout without hold-out only")
    args.ckpt_dir, _ = make_run_dir(T.Path(args.ckpt_dir) / args.dataset_name)
    logger = T.get_loggings(args.ckpt_dir)
    logger.info(f"ckpt_dir: {args.ckpt_dir}")
    logger.info(f"DGI pretraining; {args}")
    T.set_random_seed(731)  # as train.py
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    t0 = time.time()
    dset = dataset.GraphModalDataset(root=args.data_root, folder=args.dataset_name, graph_type=args.whatAsNode,
                                     data_num=args.data_num, other_folders=args.other_datasets)
    logger.info(f"Num of structure graph: {len(dset)}; loading {(time.time() - t0) / 60:.2f} min")
    dataset_norm, norm_dict = normalization.normalize_graphs_in_place(dset.graphs)
    del dset
    data_num = len(dataset_norm)
    tr_r, va_r, _ = args.train_split_ratio
    n_tr, n_va = int(data_num * tr_r), int(data_num * va_r)
    tr_i, va_i, te_i = random_split(list(range(data_num)), [n_tr, n_va, data_num - n_tr - n_va])
    tr = [dataset_norm[i] for i in tr_i]
    va = [dataset_norm[i] for i in va_i]
    te = [dataset_norm[i] for i in te_i]
    logger.info(f"train {len(tr)} / valid {len(va)} / test {len(te)}")
    tr_loader = DataLoader(tr, batch_size=args.batch_size, shuffle=True)
    va_loader = DataLoader(va, batch_size=args.batch_size, shuffle=False)
    te_loader = DataLoader(te, batch_size=args.batch_size, shuffle=False)
    node_dim, edge_dim = dataset_norm[0].x.shape[1], dataset_norm[0].edge_attr.shape[1]
    if not args.position_feature:
        args.position_dim = 0

    a = deepcopy(args)
    a.ckpt_dir = str(a.ckpt_dir)
    a.ssl = "dgi"
    json.dump(vars(a), open(args.ckpt_dir / "training_args.json", "w"))
    layout = feature_layout.feature_layout(False, False)
    json.dump(layout, open(args.ckpt_dir / "feature_layout.json", "w"), indent=1)
    json.dump({k: v[1] for k, v in norm_dict.items()}, open(args.ckpt_dir / "norm_dict.json", "w"))

    gae = GraphAutoEncoder(
        node_dim=node_dim, edge_dim=edge_dim, gnn_num_layers=args.gnn_num_layers, gnn_hidden_dim=args.gnn_hidden_dim,
        head_num=args.head_num, latent_dim=args.latent_dim, position_dim=args.position_dim, device=device,
        decoder_hidden_dim=args.decoder_hidden_dim, decoder_layers=args.decoder_layers,
        decoder_head_num=args._decoder_head_num, norm=args.norm, act=args.act, decoder_type=args.decoder_type,
        position_feature=args.position_feature, mask_rate=args.mask_rate, masking=args.masking,
    ).to(device)
    model = GraphDGI(gae.graphLatentEncoder, args.latent_dim).to(device)
    logger.info(model)
    opt = optim.Adam(model.parameters(), lr=args.lr)
    sch = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=args.sch_factor, patience=args.patience)

    best, rec = np.inf, []
    t0 = time.time()
    for ep in range(args.epoch_num):
        te_ = time.time()
        tl, ta = run_epoch(model, tr_loader, device, opt)
        vl, vacc = run_epoch(model, va_loader, device)
        sch.step(vl)
        rec.append([tl, vl, ta, vacc])
        logger.critical(f"Epo: {ep}, T_Loss: {tl:.6f}, V_Loss: {vl:.6f}, T_acc: {ta:.4f}, V_acc: {vacc:.4f}, "
                        f"lr: {opt.param_groups[0]['lr']:.2e}, epoch time: {time.time() - te_:.1f} s")
        if vl < best:
            best = vl
            torch.save({"epoch": ep, "model": gae.state_dict(), "dgi_W": model.W.detach().cpu(),
                        "optimizer": opt.state_dict(), "scheduler": sch.state_dict(), "loss": [tl, vl]},
                       args.ckpt_dir / "model.pt")
            logger.critical(f"Trained model saved, valid loss: {best:.6f}")
    ck = torch.load(args.ckpt_dir / "model.pt", weights_only=False)
    gae.load_state_dict(ck["model"])
    tl, tacc = run_epoch(model, te_loader, device)
    json.dump({"history": rec, "best_epoch": ck["epoch"], "test_loss": tl, "test_acc": tacc},
              open(args.ckpt_dir / "loss.json", "w"))
    logger.info(f"Time spent: {(time.time() - t0) / 60:.2f} min; best epoch {ck['epoch']}; test loss {tl:.6f} acc {tacc:.4f}")
    logger.info("Finish time: " + datetime.now().strftime("%b %d, %H:%M:%S"))


if __name__ == "__main__":
    main(T.parse_args())
