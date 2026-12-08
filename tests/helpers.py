"""Shared helpers for tests: synthetic connected graphs with sentinel features, small models."""
import os
import sys

import torch
from torch_geometric.data import Data, Batch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

NODE_DIM = 73
EDGE_DIM = 11
POS = 6
REAL_DATA = "/path/to/graphs/full"


def make_graph(n_nodes, graph_id, extra_edges=None, seed=0):
    """A connected graph: a chain plus a few extra chords, all edges bidirectional.

    Node features are unique sentinels (graph_id * 1e4 + node * 100 + dim) / 1e5 so every cell
    is distinguishable; edge features likewise.
    """
    g = torch.Generator().manual_seed(seed * 1000 + graph_id)
    und = [(i, i + 1) for i in range(n_nodes - 1)]
    n_extra = extra_edges if extra_edges is not None else max(1, n_nodes // 3)
    for _ in range(n_extra):
        a, b = torch.randint(0, n_nodes, (2,), generator=g).tolist()
        if a != b and (a, b) not in und and (b, a) not in und:
            und.append((a, b))
    src = [a for a, b in und] + [b for a, b in und]
    dst = [b for a, b in und] + [a for a, b in und]
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    node = torch.arange(n_nodes, dtype=torch.float64)[:, None]
    dim = torch.arange(NODE_DIM, dtype=torch.float64)[None, :]
    x = ((graph_id * 1e4 + node * 100 + dim) / 1e5).float()
    e = torch.arange(edge_index.shape[1], dtype=torch.float64)[:, None]
    edim = torch.arange(EDGE_DIM, dtype=torch.float64)[None, :]
    edge_attr = ((graph_id * 1e4 + 5000 + e * 20 + edim) / 1e5).float()
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def make_batch(sizes=(9, 12, 7, 15), seed=0):
    return Batch.from_data_list([make_graph(n, i, seed=seed) for i, n in enumerate(sizes)])


def make_ae(masking="legacy", mask_rate=0.5, seed=0, position_feature=True, **kw):
    from Models.model import GraphAutoEncoder

    torch.manual_seed(seed)
    args = dict(
        node_dim=NODE_DIM, edge_dim=EDGE_DIM, gnn_num_layers=2, head_num=2, gnn_hidden_dim=8,
        latent_dim=8, position_dim=POS if position_feature else 0, device="cpu",
        decoder_hidden_dim=8, decoder_layers=2, decoder_head_num=2, norm=True, act=True,
        decoder_type="GAT", position_feature=position_feature, mask_rate=mask_rate,
    )
    if masking != "legacy-noarg":
        args["masking"] = masking
    args.update(kw)
    return GraphAutoEncoder(**args)
