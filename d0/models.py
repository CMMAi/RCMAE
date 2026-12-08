"""Encoder construction and vectorised downstream models (same math as Models/model.py)."""
import json
import os

import torch

from Models.model import DownstreamTaskModel, GraphAutoEncoder

ARCH_KEYS = ["gnn_num_layers", "head_num", "gnn_hidden_dim", "latent_dim", "decoder_hidden_dim", "decoder_layers",
             "_decoder_head_num", "decoder_type", "norm", "act", "position_feature", "position_dim"]
DEFAULT_ARCH = {"gnn_num_layers": 2, "head_num": 4, "gnn_hidden_dim": 96, "latent_dim": 128, "decoder_hidden_dim": 96,
                "decoder_layers": 2, "_decoder_head_num": 4, "decoder_type": "GAT", "norm": True, "act": True,
                "position_feature": True, "position_dim": 6}


class PeriodModel(DownstreamTaskModel):
    """Graph-level DownstreamTaskModel; create_x_graph vectorised (the parent loops over graphs)."""

    use_latent = True  # False: the head sees the position columns only (E6 position-only baseline)

    def create_x_graph(self, node, ptr, latent):
        if not self.graph_level:
            return super().create_x_graph(node, ptr, latent)
        if not self.use_latent:
            return node[ptr[:-1], : self.position_dim]
        return torch.cat([node[ptr[:-1], : self.position_dim], latent], dim=1)


def read_encoder_dir(encoder_dir):
    """(arch, training_args or {}, norm_dict) of a pretraining run folder."""
    ta = {}
    p = os.path.join(encoder_dir, "training_args.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            ta = json.load(f)
    arch = dict(DEFAULT_ARCH)
    arch.update({k: ta[k] for k in ARCH_KEYS if k in ta})
    with open(os.path.join(encoder_dir, "norm_dict.json"), encoding="utf-8") as f:
        nd = json.load(f)
    return arch, ta, nd


def encoder_layout(training_args):
    """Input layout the encoder was pretrained with: 'p1b', 'p1' or 'full'."""
    if training_args.get("add_rebar_features"):
        return "p1b"
    if training_args.get("drop_capacity_features"):
        return "p1"
    return "full"


def build_autoencoder(node_dim, edge_dim, arch, device, state_dict=None):
    gae = GraphAutoEncoder(
        node_dim=node_dim, edge_dim=edge_dim, gnn_num_layers=arch["gnn_num_layers"], head_num=arch["head_num"],
        gnn_hidden_dim=arch["gnn_hidden_dim"], latent_dim=arch["latent_dim"],
        position_dim=arch["position_dim"] if arch["position_feature"] else 0, device=device,
        decoder_hidden_dim=arch["decoder_hidden_dim"], decoder_layers=arch["decoder_layers"],
        decoder_head_num=arch["_decoder_head_num"], norm=arch["norm"], act=arch["act"],
        decoder_type=arch["decoder_type"], position_feature=arch["position_feature"],
        mask_rate=0.7, masking="fixed",  # masking settings do not touch the encoder's parameters
    )
    if state_dict is not None:
        gae.load_state_dict(state_dict, strict=True)
    return gae.to(device)


def load_state_dict(encoder_dir, device):
    ck = torch.load(os.path.join(encoder_dir, "model.pt"), map_location=device, weights_only=False)
    return ck["model"] if isinstance(ck, dict) and "model" in ck else ck


def build_period_model(gae, arch, hidden_dims, output_dim, freeze_encoder, device, head_position=True,
                       head_latent=True):
    # head_position=False: the head sees the pooled latent only (the encoder input keeps the position columns)
    # head_latent=False: the head sees the position columns only (needs head_position)
    pf = arch["position_feature"] and head_position
    if not head_latent and not pf:
        raise ValueError("head_latent=False needs the position columns in the head")
    m = PeriodModel(
        pretrained_encoder=gae.graphLatentEncoder, latent_dim=arch["latent_dim"] if head_latent else 0,
        hidden_dims=list(hidden_dims), output_dim=output_dim, position_dim=arch["position_dim"] if pf else 0,
        position_feature=pf, freeze_encoder=freeze_encoder, graph_level=True,
    )
    m.use_latent = head_latent
    return m.to(device)
