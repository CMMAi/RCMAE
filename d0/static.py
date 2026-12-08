"""Static tasks (linear / nonlinear): targets, connectivity mask, edge alignment, data, model
.

Stored y [N, 26] (DataGeneration/structure2graph_static.py): disp x, y (0-1); My, Mz, Sy, Sz each
over the faces x_n, x_p, y_n, y_p, z_n, z_p (2-7, 8-13, 14-19, 20-25). The 11 columns
Z = [2, 6, 8, 12, 14, 15, 16, 17, 18, 20, 24] are zero by construction and are dropped; the 15
kept columns K are the targets. Absolute values are used, as in the original loader.

Valid-cell mask M [N, 15] from the topology only (never from the values): has(f) = node feature
fc of face f > 0 (raw x[:, 7 + 11 f]); ground(i) = no beam on any horizontal face.
  disp x, y          : not ground (fixed supports have zero displacement)
  cols 3, 9, 21      : has(x_n) or has(x_p)   (the "x_p" column holds an x-beam force)
  cols 4, 10, 22     : has(y_n)
  cols 5, 11, 23     : has(y_p)
  cols 7, 13, 19, 25 : has(z_n) or has(z_p)   (the "z_p" column holds a column force)

Edge alignment: static edge_attr has 13 columns
  [length, is_beam, is_column, fc, b, d, Mn, Mn_neg, mom_B, mom_D, mom_E, rot_C, rot_D];
the pretraining layout has 11 [length, fc, b, d, Mn, Mn_neg, momB, momD, momE, rotC, rotD].
STATIC_EDGE_TO_PRETRAIN selects the 11 columns in pretraining order; afterwards every column is
normalised by its own constant exactly like the pretraining graphs. (The original code normalised
the first 11 of the 13 columns by the 11 pretraining constants and cut the rest: is_beam / fc max,
is_column / b max, fc / d max, ..., rot_C and rot_D dropped.)
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from torch_geometric.data import Data

from d0 import pools
from d0 import variants as V
from Models.model import DownstreamTaskModel_w_Load

ZERO_COLS = [2, 6, 8, 12, 14, 15, 16, 17, 18, 20, 24]
KEPT_COLS = [0, 1, 3, 4, 5, 7, 9, 10, 11, 13, 19, 21, 22, 23, 25]
COL_NAMES_26 = ["disp_x", "disp_y"] + [f"{q}_{f}" for q in ("My", "Mz", "Sy", "Sz")
                                       for f in ("x_n", "x_p", "y_n", "y_p", "z_n", "z_p")]
KEPT_NAMES = [COL_NAMES_26[c] for c in KEPT_COLS]
GROUPS_26 = {"disp": [0, 1], "My": [3, 4, 5, 7], "Mz": [9, 10, 11, 13], "Sy": [19], "Sz": [21, 22, 23, 25]}
GROUPS = {g: [KEPT_COLS.index(c) for c in cols] for g, cols in GROUPS_26.items()}  # indices into the 15 columns
UNITS = {"disp": "cm", "My": "kgf*cm", "Mz": "kgf*cm", "Sy": "kgf", "Sz": "kgf"}  # stored model units (kgf, cm)

STATIC_EDGE_NAMES = ["length", "is_beam", "is_column", "fc", "b", "d", "Mn", "Mn_neg", "mom_B", "mom_D", "mom_E",
                     "rot_C", "rot_D"]
STATIC_EDGE_TO_PRETRAIN = [0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
LEGACY_TRUNCATION = list(range(11))  # what the original normalize_Static effectively used


def labels_tag(static_labels="v1"):
    """Record field 'labels' of a static run: 'static_15_columns' for the v1 labels (unchanged), a
    suffixed tag for any other label version so tables never mix the versions."""
    return "static_15_columns" if static_labels == "v1" else f"static_15_columns_{static_labels}"


def align_edge_attr(edge_attr13):
    if edge_attr13.shape[1] != 13:
        raise ValueError(f"static edge_attr must have 13 columns, got {edge_attr13.shape[1]}")
    return edge_attr13[:, STATIC_EDGE_TO_PRETRAIN]


def face_present(x_raw):
    """has[N, 6]: raw fc of face f (x_n, x_p, y_n, y_p, z_n, z_p) > 0."""
    return x_raw[:, [7 + 11 * f for f in range(6)]] > 0


def valid_mask(x_raw):
    """M [N, 15] bool (column order KEPT_COLS)."""
    has = face_present(x_raw)
    beam_x = has[:, 0] | has[:, 1]
    ground = ~(has[:, 0] | has[:, 1] | has[:, 2] | has[:, 3])
    col = has[:, 4] | has[:, 5]
    rule26 = {0: ~ground, 1: ~ground, 3: beam_x, 9: beam_x, 21: beam_x, 4: has[:, 2], 10: has[:, 2], 22: has[:, 2],
              5: has[:, 3], 11: has[:, 3], 23: has[:, 3], 7: col, 13: col, 19: col, 25: col}
    return torch.stack([rule26[c] for c in KEPT_COLS], dim=1)


def targets(y26):
    """|y| on the 15 kept columns."""
    if y26.shape[1] != 26:
        raise ValueError(f"static y must have 26 columns, got {y26.shape[1]}")
    return y26[:, KEPT_COLS].abs()


def exclusion_fractions(masks, n_nodes):
    """Fraction of cells that are not real targets: over all 26 columns (the 11 zero columns count
    as excluded) and over the 15 kept columns; plus per kept column."""
    tot = sum(int(m.sum()) for m in masks)
    per = torch.stack([m.sum(0) for m in masks]).sum(0).double() / n_nodes
    return {"excluded_26": 1 - tot / (26 * n_nodes), "excluded_15": 1 - tot / (15 * n_nodes),
            "excluded_per_col": {KEPT_NAMES[k]: float(1 - per[k]) for k in range(15)}}


@dataclass
class StaticFrame:
    fid: str
    x: torch.Tensor           # raw [N, 73]
    edge_index: torch.Tensor
    edge_attr: torch.Tensor   # raw, aligned to the 11 pretraining columns (or legacy truncation)
    y: torch.Tensor           # |y| [N, 15] physical
    mask: torch.Tensor        # [N, 15] bool
    load: torch.Tensor        # [1, 2] x_load, y_load (kgf)
    side: Optional[tuple] = None


def load_static_frame(task, fid, variant, roots, subfolders, edge_fix=True):
    root = V.graph_root_for(variant, roots)
    p = pools.graph_path(task, fid, root, subfolders)
    g = torch.load(p, weights_only=False)
    if g.x.shape[1] != 73 or g.edge_attr.shape[1] != 13 or g.y.shape[1] != 26:
        raise ValueError(f"{p}: unexpected shapes x {tuple(g.x.shape)} edge {tuple(g.edge_attr.shape)} y {tuple(g.y.shape)}")
    x = g.x.float().clone()
    ea = g.edge_attr.float()
    ea = align_edge_attr(ea) if edge_fix else ea[:, LEGACY_TRUNCATION]
    side = None
    if variant == "p1b":
        side = V.load_sidecar(task, fid, roots["rebar"], int(x.shape[0]), g.edge_index)
    load = torch.tensor([[float(g.x_load), float(g.y_load)]], dtype=torch.float32)
    return StaticFrame(fid, x, g.edge_index.clone(), ea.clone(), targets(g.y.float()), valid_mask(x), load, side)


def load_static_frames(task, ids, variant, roots, edge_fix=True, log=None):
    subs = pools.subfolder_map(task)
    out = {}
    for k, fid in enumerate(ids):
        out[fid] = load_static_frame(task, fid, variant, roots, subs, edge_fix)
        if log and (k + 1) % 200 == 0:
            log(f"loaded {k + 1}/{len(ids)} frames")
    return out


def fit_load_scale(frames, ids):
    s = max(float(frames[f].load.abs().max()) for f in ids)
    if s <= 0:
        raise ValueError("zero load in the training frames")
    return s


def build_static_dataset(frames, ids, consts, variant, rho, target_scales, load_scale):
    s = torch.as_tensor(target_scales, dtype=torch.float32)
    out = []
    for i, fid in enumerate(ids):
        fr = frames[fid]
        x, e = V.model_inputs(fr.x, fr.edge_attr, variant, consts, rho, fr.side)
        out.append(Data(x=x.float(), edge_index=fr.edge_index, edge_attr=e.float(), load=fr.load / load_scale,
                        yn=(fr.y / s).float(), mask=fr.mask, idx=torch.tensor([i])))
    return out


class StaticModel(DownstreamTaskModel_w_Load):
    """Node-level DownstreamTaskModel_w_Load with a vectorised create_x_graph (the parent loops
    over graphs); input per node = [position features, latent, load of its graph]."""

    use_latent = True  # False: the head sees [position, load] only (E6 position-only baseline)

    def create_x_graph(self, node, ptr, latent, load):
        if self.graph_level:
            return super().create_x_graph(node, ptr, latent, load)
        counts = (ptr[1:] - ptr[:-1]).long()
        load_rep = torch.repeat_interleave(load, counts, dim=0)
        parts = [latent, load_rep] if self.use_latent else [load_rep]
        if self.position_feature:
            parts.insert(0, node[:, : self.position_dim])
        return torch.cat(parts, dim=1)


def build_static_model(gae, arch, hidden_dims, freeze_encoder, device, head_position=True, head_latent=True):
    # head_position=False: the head sees [latent, load] only (the encoder input keeps the position columns)
    # head_latent=False: the head sees [position, load] only (needs head_position)
    pf = arch["position_feature"] and head_position
    if not head_latent and not pf:
        raise ValueError("head_latent=False needs the position columns in the head")
    m = StaticModel(
        pretrained_encoder=gae.graphLatentEncoder, latent_dim=arch["latent_dim"] if head_latent else 0,
        hidden_dims=list(hidden_dims), output_dim=len(KEPT_COLS), position_dim=arch["position_dim"] if pf else 0,
        position_feature=pf, freeze_encoder=freeze_encoder, graph_level=False, load_dim=2,
    )
    m.use_latent = head_latent
    return m.to(device)


def static_step(model, b):
    out = model(b.x, b.edge_index, b.edge_attr, b.batch, b.ptr, b.load)
    return out, b.yn, b.mask


def stack_train_targets(frames, ids):
    Y = np.concatenate([frames[f].y.numpy() for f in ids])
    Mk = np.concatenate([frames[f].mask.numpy() for f in ids])
    return Y, Mk
