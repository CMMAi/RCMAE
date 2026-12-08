"""Graph loading and dataset building (period task; static tasks are added in d0/static.py).

Frames are loaded one at a time from the variant's graph root (read-only) and only the tensors the
runner needs are kept.
"""
import csv
import os
from dataclasses import dataclass
from typing import Optional

import torch
from torch_geometric.data import Data

from d0 import pools
from d0 import variants as V

LABEL_CSV = pools.REPO / "labels" / "natural_period_TxTyTtheta.csv"
PERIOD_LABEL_SETS = {
    "TxTyTtheta": ["Tx", "Ty", "Ttheta"],  # D0 labels (d0/period_labels.py)
    "T123": ["T1", "T2", "T3"],            # old labels: the three longest periods, sorted
}


@dataclass
class Frame:
    fid: str
    x: torch.Tensor           # raw node features [N, 73]
    edge_index: torch.Tensor  # [2, E]
    edge_attr: torch.Tensor   # raw edge features [E, 11]
    y_graph: torch.Tensor     # raw stored graph y (period: y[0, :3] = T1, T2, T3)
    side: Optional[tuple] = None  # P1b (rebar_edge, rebar_face)


def load_frame(task, fid, variant, roots, subfolders):
    root = V.graph_root_for(variant, roots)
    p = pools.graph_path(task, fid, root, subfolders)
    g = torch.load(p, weights_only=False)
    if g.x.shape[1] != 73 or g.edge_attr.shape[1] != 11:
        raise ValueError(f"{p}: expected 73 / 11 columns, got {g.x.shape[1]} / {g.edge_attr.shape[1]}")
    y = g.y[:, :3]
    if not torch.allclose(y, y[:1].expand_as(y)):
        raise ValueError(f"{p}: periods differ across nodes")
    side = None
    if variant == "p1b":
        side = V.load_sidecar(task, fid, roots["rebar"], int(g.x.shape[0]), g.edge_index)
    return Frame(fid, g.x.float().clone(), g.edge_index.clone(), g.edge_attr.float().clone(), y[0].float().clone(), side)


def load_frames(task, ids, variant, roots, log=None):
    subs = pools.subfolder_map(task)
    out = {}
    for k, fid in enumerate(ids):
        out[fid] = load_frame(task, fid, variant, roots, subs)
        if log and (k + 1) % 200 == 0:
            log(f"loaded {k + 1}/{len(ids)} frames")
    return out


def read_label_csv(path=LABEL_CSV):
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def period_targets(frames, label_set, label_rows=None):
    """{id: tensor [3]} physical periods (s) in the order of the label set.
    T123 comes from the graph itself; TxTyTtheta from the committed label table, cross-checked:
    {Tx, Ty, Ttheta} must equal the graph's {T1, T2, T3} as a set (rel. 1e-4)."""
    if label_set not in PERIOD_LABEL_SETS:
        raise ValueError(f"label_set must be one of {sorted(PERIOD_LABEL_SETS)}")
    out = {}
    if label_set == "T123":
        for fid, fr in frames.items():
            out[fid] = fr.y_graph.clone()
        return out
    rows = label_rows if label_rows is not None else read_label_csv()
    for fid, fr in frames.items():
        r = rows[fid]
        t = torch.tensor([float(r[k]) for k in PERIOD_LABEL_SETS[label_set]], dtype=torch.float32)
        a, b = torch.sort(t).values, torch.sort(fr.y_graph).values
        if not torch.allclose(a, b, rtol=1e-4, atol=0):
            raise ValueError(f"{fid}: label table {t.tolist()} is not a permutation of graph periods {fr.y_graph.tolist()}")
        out[fid] = t
    return out


def build_graph_dataset(frames, ids, targets, consts, variant, rho, target_scales):
    """List of Data(x, edge_index, edge_attr, yg [1, C] normalised, yp [1, C] physical, idx)."""
    s = torch.as_tensor(target_scales, dtype=torch.float32)
    out = []
    for i, fid in enumerate(ids):
        fr = frames[fid]
        x, e = V.model_inputs(fr.x, fr.edge_attr, variant, consts, rho, fr.side)
        y = targets[fid].view(1, -1)
        out.append(Data(x=x.float(), edge_index=fr.edge_index, edge_attr=e.float(), yg=(y / s).float(), yp=y.float(),
                        idx=torch.tensor([i])))
    return out
