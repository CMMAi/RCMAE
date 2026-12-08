"""P1b: attach reinforcement-ratio sidecars to (already normalised, P1-dropped) graphs.

Sidecars are produced by DataGeneration/rebar_sidecar.py and stored as
<rebar_root>/<dataset>/<model>/rebar.pt, where dataset/model are the last two components of the
graph's `path` attribute (its raw source frame, e.g. '/path/to/raw_frames/full_2/model29097').
Every mismatch is a hard error: missing file, other frame, node / edge count, edge order
(sha256 of edge_index recorded in the sidecar).

The ratios are normalised like the other pretraining features, value / max over the loaded
dataset, with two constants recorded in norm_dict as [0, max]:
  "rho_col"  : column ratio (edge column rho_col, every face's rho_col)
  "rho_beam" : beam top and bottom ratios (shared, like Mn / Mn_neg share "Mn")
"""
import hashlib
import os

import torch

from Utils import feature_layout as fl

SIDECAR_NAME = "rebar.pt"


def frame_key(graph_path):
    parts = str(graph_path).replace("\\", "/").rstrip("/").split("/")
    if len(parts) < 2:
        raise ValueError(f"cannot derive dataset/model from graph.path {graph_path!r}")
    return parts[-2], parts[-1]


def sidecar_file(rebar_root, graph_path):
    ds, model = frame_key(graph_path)
    return os.path.join(rebar_root, ds, model, SIDECAR_NAME)


def edge_index_sha256(edge_index):
    return hashlib.sha256(edge_index.to(torch.int64).contiguous().cpu().numpy().tobytes()).hexdigest()


def load_sidecar(graph, rebar_root):
    """(rebar_edge [E, 3], rebar_face [N, 18]) for this graph, after the identity checks."""
    path = sidecar_file(rebar_root, graph.path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"no rebar sidecar for graph {graph.path!r}: {path}")
    side = torch.load(path, weights_only=False)
    meta = side["meta"]
    n, e = graph.x.shape[0], graph.edge_index.shape[1]
    if (meta["dataset"], meta["model"]) != frame_key(graph.path):
        raise ValueError(f"sidecar {path} belongs to {meta['dataset']}/{meta['model']}, graph is {graph.path!r}")
    if (meta["num_nodes"], meta["num_edges"]) != (n, e):
        raise ValueError(f"sidecar {path}: N/E {meta['num_nodes']}/{meta['num_edges']} != graph {n}/{e}")
    if tuple(side["rebar_edge"].shape) != (e, 3) or tuple(side["rebar_face"].shape) != (n, 18):
        raise ValueError(f"sidecar {path}: unexpected array shapes")
    if meta["edge_index_sha256"] != edge_index_sha256(graph.edge_index):
        raise ValueError(f"sidecar {path}: edge order differs from the graph (edge_index sha256)")
    return side["rebar_edge"], side["rebar_face"]


def attach_rebar_features(graphs, rebar_root):
    """In place: graphs[i] <- feature_layout.add_rebar_features(graphs[i], ...) with the ratios
    normalised by the dataset maxima. Returns {"rho_col": [0, max], "rho_beam": [0, max]}.

    Single pass over the sidecars (never two copies of the dataset): raw ratios are appended,
    then the six ratio column groups are divided by the maxima."""
    max_col, max_beam = 0.0, 0.0
    for i in range(len(graphs)):
        rebar_edge, rebar_face = load_sidecar(graphs[i], rebar_root)
        graphs[i] = fl.add_rebar_features(graphs[i], rebar_edge, rebar_face)
        max_col = max(max_col, float(rebar_edge[:, 0].abs().max()))
        max_beam = max(max_beam, float(rebar_edge[:, 1:3].abs().max()))
    if max_col <= 0 or max_beam <= 0:
        raise ValueError(f"degenerate ratio maxima: rho_col {max_col}, rho_beam {max_beam}")
    col_node = fl.REBAR_NODE_COLS[0::3]
    beam_node = [c for k, c in enumerate(fl.REBAR_NODE_COLS) if k % 3 != 0]
    col_edge, beam_edge = fl.REBAR_EDGE_COLS[:1], fl.REBAR_EDGE_COLS[1:]
    for g in graphs:
        g.x[:, col_node] = g.x[:, col_node] / max_col
        g.x[:, beam_node] = g.x[:, beam_node] / max_beam
        g.edge_attr[:, col_edge] = g.edge_attr[:, col_edge] / max_col
        g.edge_attr[:, beam_edge] = g.edge_attr[:, beam_edge] / max_beam
    return {"rho_col": [0, max_col], "rho_beam": [0, max_beam]}
