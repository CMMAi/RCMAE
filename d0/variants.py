"""Input variants (selectable per run; the scratch baseline must use the same variant as the
encoder it is compared with).

  original   graphs as generated (73 node / 11 edge columns)
  corrected  capacity columns re-generated with the exact e2k lookup (transposed-lookup
             fix); same layout, everything else bitwise identical (checked for every frame by
             tools/d0_scan_pools.py)
  p1b        capacity columns dropped and reinforcement ratios appended from the sidecars
             <rebar_root>/<sidecar_pool>/<id>/rebar.pt (49 node / 7 edge columns; layout in
             d0/feature_layout.py). Built from the original graphs: the capacity columns are the
             only difference between original and corrected, and P1b drops them.
"""
import hashlib
import os

import torch

from d0 import feature_layout as fl
from d0 import normalization as N
from d0 import pools

VARIANTS = ("original", "corrected", "p1b")
DIMS = {"original": (73, 11), "corrected": (73, 11), "p1b": (fl.NODE_DIM_REBAR, fl.EDGE_DIM_REBAR)}


def graph_root_for(variant, roots):
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    key = "corrected" if variant == "corrected" else "original"
    r = roots.get(key)
    if not r:
        raise ValueError(f"variant {variant} needs the {key} graph root")
    return r


def edge_index_sha256(edge_index):
    return hashlib.sha256(edge_index.to(torch.int64).contiguous().cpu().numpy().tobytes()).hexdigest()


def load_sidecar(task, fid, rebar_root, n_nodes, edge_index):
    """(rebar_edge [E, 3], rebar_face [N, 18]) after identity checks; every mismatch is an error."""
    p = pools.sidecar_path(task, fid, rebar_root)
    if not os.path.exists(p):
        raise FileNotFoundError(f"no P1b sidecar for {task}/{fid}: {p}")
    side = torch.load(p, weights_only=False)
    m = side["meta"]
    e = int(edge_index.shape[1])
    if m["model"] != fid or m["dataset"] != pools.get_task(task).sidecar_pool:
        raise ValueError(f"sidecar {p} belongs to {m['dataset']}/{m['model']}")
    if (m["num_nodes"], m["num_edges"]) != (n_nodes, e):
        raise ValueError(f"sidecar {p}: N/E {m['num_nodes']}/{m['num_edges']} != graph {n_nodes}/{e}")
    if m["edge_index_sha256"] != edge_index_sha256(edge_index):
        raise ValueError(f"sidecar {p}: edge order differs from the graph")
    re_, rf = side["rebar_edge"], side["rebar_face"]
    if tuple(re_.shape) != (e, 3) or tuple(rf.shape) != (n_nodes, 18):
        raise ValueError(f"sidecar {p}: unexpected shapes")
    return re_.float(), rf.float()


def model_inputs(x_raw, edge_raw, variant, consts, rho=None, side=None):
    """Raw 73 / 11 features -> normalised model inputs of the variant."""
    x, e = N.normalize_inputs(x_raw, edge_raw, consts)
    if variant != "p1b":
        return x, e
    if side is None or rho is None:
        raise ValueError("p1b needs the sidecar and the rho constants")
    re_, rf = side
    x = x[:, fl.KEPT_NODE_COLS]
    e = e[:, fl.KEPT_EDGE_COLS]
    parts = [x[:, :fl.FACE_START]]
    for f in range(len(fl.FACES)):
        parts.append(x[:, fl.FACE_START + f * fl.FACE_WIDTH_DROPPED: fl.FACE_START + (f + 1) * fl.FACE_WIDTH_DROPPED])
        blk = rf[:, 3 * f: 3 * f + 3].to(x.dtype).clone()
        blk[:, 0] /= rho["rho_col"]
        blk[:, 1:] /= rho["rho_beam"]
        parts.append(blk)
    x = torch.cat(parts, dim=1)
    re_n = re_.to(e.dtype).clone()
    re_n[:, 0] /= rho["rho_col"]
    re_n[:, 1:] /= rho["rho_beam"]
    e = torch.cat([e, re_n], dim=1)
    return x, e
