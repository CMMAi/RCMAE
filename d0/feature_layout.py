"""Copy of Utils/feature_layout.py.

Feature layout of the pretraining / natural-period graphs and the P1 capacity-feature drop.

Layout (verified against DataGeneration/structure2graph_pretrain.py, Utils/normalization.py and
real frames):

node x (73) = span counts x/y/z (0-2), grid index x/y/z (3-5), mass (6),
              then 6 faces (x_n, x_p, y_n, y_p, z_n, z_p) x 11 member attributes, face f at 7 + 11 f:
              fc, b, d, length, Mn, Mn_neg, momB, momD, momE, rotC, rotD
edge_attr (11) = length, fc, b, d, Mn, Mn_neg, momB, momD, momE, rotC, rotD

Note the first four member attributes are ordered differently in the face blocks (fc, b, d, length)
and in the edge attributes (length, fc, b, d); the capacity attributes sit at the same offsets 4-10.

P1 removes the hinge / backbone ("capacity") attributes everywhere: edge columns 4-10
and face offsets 4-10 of every face block. Node 73 -> 31, edge 11 -> 4.

P1b (on top of P1) appends the reinforcement ratios read from the per-frame sidecar files
(DataGeneration/rebar_sidecar.py):
  edge (7)  = length, fc, b, d, rho_col, rho_top, rho_bot
  node (49) = columns 0-6, then per face (same face order): fc, b, d, length, rho_col, rho_top, rho_bot
rho_col is the column longitudinal ratio (0 for beams), rho_top / rho_bot the beam top / bottom
ratios (0 for columns), all in percent before normalisation.
"""
from copy import deepcopy

import torch

FACES = ["x_n", "x_p", "y_n", "y_p", "z_n", "z_p"]
FACE_ATTRS = ["fc", "b", "d", "length", "Mn", "Mn_neg", "momB", "momD", "momE", "rotC", "rotD"]
FACE_START = 7
FACE_WIDTH = len(FACE_ATTRS)  # 11
CAPACITY_ATTRS = ["Mn", "Mn_neg", "momB", "momD", "momE", "rotC", "rotD"]

NODE_FEATURE_NAMES = [
    "span_num_x", "span_num_y", "span_num_z", "grid_x", "grid_y", "grid_z", "mass",
] + [f"{face}_{attr}" for face in FACES for attr in FACE_ATTRS]
EDGE_FEATURE_NAMES = ["length", "fc", "b", "d"] + CAPACITY_ATTRS

NODE_DIM_FULL = len(NODE_FEATURE_NAMES)  # 73
EDGE_DIM_FULL = len(EDGE_FEATURE_NAMES)  # 11

CAPACITY_EDGE_COLS = [EDGE_FEATURE_NAMES.index(a) for a in CAPACITY_ATTRS]  # 4..10
CAPACITY_NODE_COLS = [
    FACE_START + f * FACE_WIDTH + FACE_ATTRS.index(a)
    for f in range(len(FACES))
    for a in CAPACITY_ATTRS
]  # 42 columns: 11-17, 22-28, 33-39, 44-50, 55-61, 66-72
KEPT_NODE_COLS = [i for i in range(NODE_DIM_FULL) if i not in CAPACITY_NODE_COLS]  # 31
KEPT_EDGE_COLS = [i for i in range(EDGE_DIM_FULL) if i not in CAPACITY_EDGE_COLS]  # 4

# width of one face block after the drop (fc, b, d, length)
FACE_WIDTH_DROPPED = FACE_WIDTH - len(CAPACITY_ATTRS)  # 4

# P1b: reinforcement ratios appended after the drop
REBAR_ATTRS = ["rho_col", "rho_top", "rho_bot"]
FACE_WIDTH_REBAR = FACE_WIDTH_DROPPED + len(REBAR_ATTRS)  # 7
NODE_DIM_REBAR = FACE_START + FACE_WIDTH_REBAR * len(FACES)  # 49
EDGE_DIM_REBAR = len(KEPT_EDGE_COLS) + len(REBAR_ATTRS)  # 7
# positions of the ratios in the P1b layout
REBAR_NODE_COLS = [
    FACE_START + f * FACE_WIDTH_REBAR + FACE_WIDTH_DROPPED + k
    for f in range(len(FACES))
    for k in range(len(REBAR_ATTRS))
]  # 11-13, 18-20, 25-27, 32-34, 39-41, 46-48
REBAR_EDGE_COLS = [len(KEPT_EDGE_COLS) + k for k in range(len(REBAR_ATTRS))]  # 4-6
# the P1 (31-column) node columns inside the P1b layout
P1_COLS_IN_REBAR_LAYOUT = [i for i in range(NODE_DIM_REBAR) if i not in REBAR_NODE_COLS]


def drop_capacity_features(graph):
    """Return a copy of graph with the capacity columns removed from x and edge_attr.

    Expects the full 73-column node / 11-column edge layout (raw or normalised: the drop is a
    pure column selection, values are copied unchanged). Every other attribute is deep-copied
    unchanged (deepcopy, not Data.clone(), which would turn the sampled_index tuple into a list).
    """
    if graph.x.shape[1] != NODE_DIM_FULL or graph.edge_attr.shape[1] != EDGE_DIM_FULL:
        raise ValueError(
            f"expected x with {NODE_DIM_FULL} and edge_attr with {EDGE_DIM_FULL} columns, "
            f"got {graph.x.shape[1]} and {graph.edge_attr.shape[1]}"
        )
    x, edge_attr = graph.x, graph.edge_attr
    try:  # do not deep-copy the two tensors that are replaced anyway
        graph.x, graph.edge_attr = None, None
        new = deepcopy(graph)
    finally:
        graph.x, graph.edge_attr = x, edge_attr
    new.x = x[:, KEPT_NODE_COLS].clone()
    new.edge_attr = edge_attr[:, KEPT_EDGE_COLS].clone()
    return new


def add_rebar_features(graph, rebar_edge, rebar_face):
    """P1b: return a copy of a P1 graph (31 / 4 columns) with the reinforcement ratios appended:
    edge -> [length, fc, b, d, rho_col, rho_top, rho_bot]; node -> columns 0-6, then per face
    [fc, b, d, length, rho_col, rho_top, rho_bot]. rebar_edge [E, 3] follows the graph's edge
    order, rebar_face [N, 18] the face order x_n, x_p, y_n, y_p, z_n, z_p (3 values per face)."""
    if graph.x.shape[1] != len(KEPT_NODE_COLS) or graph.edge_attr.shape[1] != len(KEPT_EDGE_COLS):
        raise ValueError(
            f"add_rebar_features expects the P1 layout ({len(KEPT_NODE_COLS)} node / "
            f"{len(KEPT_EDGE_COLS)} edge columns), got {graph.x.shape[1]} / {graph.edge_attr.shape[1]}"
        )
    n, e = graph.x.shape[0], graph.edge_attr.shape[0]
    if tuple(rebar_edge.shape) != (e, len(REBAR_ATTRS)) or tuple(rebar_face.shape) != (n, len(REBAR_ATTRS) * len(FACES)):
        raise ValueError(f"rebar shapes {tuple(rebar_edge.shape)} / {tuple(rebar_face.shape)} do not match E={e}, N={n}")
    x, edge_attr = graph.x, graph.edge_attr
    try:
        graph.x, graph.edge_attr = None, None
        new = deepcopy(graph)
    finally:
        graph.x, graph.edge_attr = x, edge_attr
    rf = rebar_face.to(dtype=x.dtype, device=x.device)
    parts = [x[:, :FACE_START]]
    for f in range(len(FACES)):
        parts.append(x[:, FACE_START + f * FACE_WIDTH_DROPPED: FACE_START + (f + 1) * FACE_WIDTH_DROPPED])
        parts.append(rf[:, f * len(REBAR_ATTRS): (f + 1) * len(REBAR_ATTRS)])
    new.x = torch.cat(parts, dim=1)
    new.edge_attr = torch.cat([edge_attr, rebar_edge.to(dtype=edge_attr.dtype, device=edge_attr.device)], dim=1)
    return new


def expand_node_features(x):
    """Inverse layout map for reporting: put reduced (31-column) node rows back into the
    73-column layout with zeros in the dropped columns, so the 73-column denormalisation and
    plotting helpers can be reused. Full-width input is returned unchanged. P1b rows (49 columns)
    are reduced to their 31 P1 columns first (the ratios are not part of the 73-column layout)."""
    if x.shape[1] == NODE_DIM_FULL:
        return x
    if x.shape[1] == NODE_DIM_REBAR:
        x = x[:, P1_COLS_IN_REBAR_LAYOUT]
    if x.shape[1] != len(KEPT_NODE_COLS):
        raise ValueError(f"expected {len(KEPT_NODE_COLS)} or {NODE_DIM_FULL} columns, got {x.shape[1]}")
    full = torch.zeros((x.shape[0], NODE_DIM_FULL), dtype=x.dtype, device=x.device)
    full[:, KEPT_NODE_COLS] = x
    return full


def feature_layout(drop_capacity=False, add_rebar=False):
    """The node / edge feature names (and original column indices) a run was trained with.

    With add_rebar (P1b, requires drop_capacity) the ratio columns are listed with the source
    "rebar_face[:, k]" / "rebar_edge[:, k]" (sidecar columns) instead of a graph column index."""
    if add_rebar:
        if not drop_capacity:
            raise ValueError("add_rebar requires drop_capacity")
        node_names = NODE_FEATURE_NAMES[:FACE_START]
        node_src = list(range(FACE_START))
        for f, face in enumerate(FACES):
            kept = KEPT_NODE_COLS[FACE_START + f * FACE_WIDTH_DROPPED: FACE_START + (f + 1) * FACE_WIDTH_DROPPED]
            node_names += [NODE_FEATURE_NAMES[i] for i in kept] + [f"{face}_{a}" for a in REBAR_ATTRS]
            node_src += kept + [f"rebar_face[:, {f * len(REBAR_ATTRS) + k}]" for k in range(len(REBAR_ATTRS))]
        return {
            "drop_capacity_features": True,
            "add_rebar_features": True,
            "node_dim": NODE_DIM_REBAR,
            "edge_dim": EDGE_DIM_REBAR,
            "node_feature_names": node_names,
            "edge_feature_names": [EDGE_FEATURE_NAMES[i] for i in KEPT_EDGE_COLS] + list(REBAR_ATTRS),
            "node_source_columns": node_src,
            "edge_source_columns": list(KEPT_EDGE_COLS) + [f"rebar_edge[:, {k}]" for k in range(len(REBAR_ATTRS))],
            "dropped_node_columns": CAPACITY_NODE_COLS,
            "dropped_edge_columns": CAPACITY_EDGE_COLS,
            "rebar_node_columns": REBAR_NODE_COLS,
            "rebar_edge_columns": REBAR_EDGE_COLS,
            "face_width": FACE_WIDTH_REBAR,
        }
    node_cols = KEPT_NODE_COLS if drop_capacity else list(range(NODE_DIM_FULL))
    edge_cols = KEPT_EDGE_COLS if drop_capacity else list(range(EDGE_DIM_FULL))
    return {
        "drop_capacity_features": bool(drop_capacity),
        "node_dim": len(node_cols),
        "edge_dim": len(edge_cols),
        "node_feature_names": [NODE_FEATURE_NAMES[i] for i in node_cols],
        "edge_feature_names": [EDGE_FEATURE_NAMES[i] for i in edge_cols],
        "node_source_columns": node_cols,
        "edge_source_columns": edge_cols,
        "dropped_node_columns": CAPACITY_NODE_COLS if drop_capacity else [],
        "dropped_edge_columns": CAPACITY_EDGE_COLS if drop_capacity else [],
        "face_width": FACE_WIDTH_DROPPED if drop_capacity else FACE_WIDTH,
    }
