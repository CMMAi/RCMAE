"""Dynamic (NRHA) downstream task: story displacement time histories under a bidirectional ground motion.

Data: tools/d0_build_dynamic.py -> <root>/<pool>/<id>/dynamic.pt with the corrected graph (x [N, 73], edge_attr
[E, 11]), disp [T, S, 2] (story master-node displacement X / Y, cm, t = 0.02 k) and gm [T, 2] (applied ground
acceleration FN / FP at the same instants).

Time grid of the task: STEP = 5 analysis steps (0.1 s). Step j (j = 1 .. T // STEP) predicts the displacement at
t = 0.1 j from the ground-motion patch of the interval (0.1 (j - 1), 0.1 j] (5 samples x 2 directions = 10 inputs),
so the input is causal.

Model: graph encoder (pretrained or random GraphLatentEncoder) -> node latent; story embedding = mean latent of the
nodes of that story level; graph embedding = mean latent of all nodes. A GRU reads the ground-motion patches
(initial state from the graph embedding); an MLP maps [GRU state at t, story embedding, story height fraction] to
the story displacement (X, Y) at t. Loss: MSE on the normalised displacement over valid (unpadded) cells.
"""
import os

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data
from torch_geometric.utils import scatter

STEP = 5
GM_DIM = 2 * STEP


def story_index(x_raw):
    """long [N]: story of each node (0 = first story above the ground level), -1 for the ground level.
    Level order from the raw z coordinate (column 5)."""
    levels, inv = torch.unique(x_raw[:, 5], return_inverse=True)
    return inv - 1


def downsample(rec):
    """(gm patches [T5, 10], disp [T5, S, 2]) on the task grid t = 0.1 j."""
    T5 = rec["disp"].shape[0] // STEP
    gm = rec["gm"][: T5 * STEP].reshape(T5, STEP, 2).transpose(1, 2).reshape(T5, GM_DIM)
    disp = rec["disp"][STEP - 1: T5 * STEP: STEP]
    return gm.float(), disp.float()


def load_records(root, ids):
    """{frame key 'pool/id': (raw record without the full-rate arrays, gm patches, disp)}."""
    out = {}
    for key in ids:
        rec = torch.load(os.path.join(root, key, "dynamic.pt"), weights_only=False)
        gm, disp = downsample(rec)
        small = {k: rec[k] for k in ("x", "edge_index", "edge_attr", "grid_num", "eq", "pool", "id")}
        out[key] = (small, gm, disp)
    return out


def fit_scales(recs, ids):
    """Ground-motion scale (max |gm| over the training frames) and displacement scales per direction."""
    g = max(float(recs[k][1].abs().max()) for k in ids)
    d = torch.stack([recs[k][2].abs().amax(dim=(0, 1)) for k in ids]).amax(0)
    if g <= 0 or (d <= 0).any():
        raise ValueError("zero scale in the training frames")
    return g, d


def build_items(recs, ids, consts, gm_scale, disp_scale, normalize_inputs):
    items = []
    for i, k in enumerate(ids):
        small, gm, disp = recs[k]
        x, e = normalize_inputs(small["x"].float(), small["edge_attr"].float(), consts)
        st = story_index(small["x"])
        S = int(st.max()) + 1
        if S != disp.shape[1]:
            raise ValueError(f"{k}: {S} story levels in the graph, {disp.shape[1]} in the displacements")
        items.append({"graph": Data(x=x.float(), edge_index=small["edge_index"], edge_attr=e.float(), story=st),
                      "gm": gm / gm_scale, "y": disp / disp_scale, "S": S, "key": k, "idx": i})
    return items


def collate(items):
    """Batch of graphs + zero-padded sequences: gm [B, T, 10], y [B, T, S, 2], mask [B, T, S] (valid cells)."""
    B = len(items)
    T = max(it["gm"].shape[0] for it in items)
    S = max(it["S"] for it in items)
    gm = torch.zeros(B, T, GM_DIM)
    y = torch.zeros(B, T, S, 2)
    mask = torch.zeros(B, T, S, dtype=torch.bool)
    lengths = torch.zeros(B, dtype=torch.long)
    for b, it in enumerate(items):
        t, s = it["gm"].shape[0], it["S"]
        gm[b, :t] = it["gm"]
        y[b, :t, :s] = it["y"]
        mask[b, :t, :s] = True
        lengths[b] = t
    g = Batch.from_data_list([it["graph"] for it in items])
    stories = torch.tensor([it["S"] for it in items])
    return {"graph": g, "gm": gm, "y": y, "mask": mask, "lengths": lengths, "stories": stories,
            "idx": torch.tensor([it["idx"] for it in items])}


class DynModel(nn.Module):
    def __init__(self, encoder, latent_dim, freeze_encoder, hidden=128, layers=2, head_hidden=128):
        super().__init__()
        self.encoder = encoder
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad_(False)
        self.layers = layers
        self.h0 = nn.Linear(latent_dim, hidden * layers)
        self.gru = nn.GRU(GM_DIM, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + latent_dim + 1, head_hidden), nn.ReLU(),
                                  nn.Linear(head_hidden, head_hidden), nn.ReLU(), nn.Linear(head_hidden, 2))

    def embeddings(self, g, S_max):
        if self.freeze_encoder:
            self.encoder.eval()
            with torch.no_grad():
                lat, _, _ = self.encoder(g.x, g.edge_index, g.edge_attr, g.batch)
        else:
            lat, _, _ = self.encoder(g.x, g.edge_index, g.edge_attr, g.batch)
        B = int(g.num_graphs)
        graph_emb = scatter(lat, g.batch, dim=0, dim_size=B, reduce="mean")
        keep = g.story >= 0
        slot = g.batch[keep] * S_max + g.story[keep]
        story_emb = scatter(lat[keep], slot, dim=0, dim_size=B * S_max, reduce="mean").view(B, S_max, -1)
        return graph_emb, story_emb

    def forward(self, batch):
        g, gm = batch["graph"], batch["gm"]
        B, T, _ = gm.shape
        S = int(batch["y"].shape[2])
        graph_emb, story_emb = self.embeddings(g, S)
        h0 = torch.tanh(self.h0(graph_emb)).view(B, self.layers, -1).transpose(0, 1).contiguous()
        packed = nn.utils.rnn.pack_padded_sequence(gm, batch["lengths"].cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed, h0)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=T)  # [B, T, H]
        frac = (torch.arange(1, S + 1, device=gm.device)[None, :].float() / batch["stories"].to(gm.device)[:, None])
        z = torch.cat([out[:, :, None, :].expand(B, T, S, out.shape[-1]),
                       story_emb[:, None, :, :].expand(B, T, S, story_emb.shape[-1]),
                       frac[:, None, :, None].expand(B, T, S, 1)], dim=-1)
        return self.head(z)  # [B, T, S, 2]


def masked_mse(pred, y, mask):
    m = mask[..., None].expand_as(y)
    return ((pred - y) ** 2)[m].mean()


def metrics(preds, items, disp_scale):
    """Physical-unit metrics over a list of frames (preds: list of [T, S, 2] normalised predictions).
    series_R2: mean over every (frame, story, direction) series of its R2 over time; overall_R2: R2 of all valid
    cells; peak_R2 / peak_NRMSE: over the peak |displacement| of every (frame, story, direction);
    roof_peak_rel_err: mean |peak_pred / peak_true - 1| of the top story."""
    sc = disp_scale.view(1, 1, 2)
    r2s, all_p, all_t, pk_p, pk_t, roof = [], [], [], [], [], []
    for p, it in zip(preds, items):
        p = p * sc
        t = it["y"] * sc
        all_p.append(p.reshape(-1))
        all_t.append(t.reshape(-1))
        ss_res = ((p - t) ** 2).sum(0)
        ss_tot = ((t - t.mean(0, keepdim=True)) ** 2).sum(0)
        r2s.append((1 - ss_res / ss_tot.clamp_min(1e-12)).reshape(-1))
        pp, pt = p.abs().amax(0), t.abs().amax(0)
        pk_p.append(pp.reshape(-1))
        pk_t.append(pt.reshape(-1))
        roof.append(((pp[-1] / pt[-1].clamp_min(1e-9)) - 1).abs())
    ap, at = torch.cat(all_p), torch.cat(all_t)
    kp, kt = torch.cat(pk_p), torch.cat(pk_t)
    r2 = lambda a, b: float(1 - ((a - b) ** 2).sum() / ((b - b.mean()) ** 2).sum())  # noqa: E731
    return {"series_R2": float(torch.cat(r2s).mean()), "series_R2_median": float(torch.cat(r2s).median()),
            "overall_R2": r2(ap, at), "peak_R2": r2(kp, kt),
            "peak_NRMSE": float(((kp - kt) ** 2).mean().sqrt() / kt.abs().max()),
            "roof_peak_rel_err": float(torch.stack(roof).mean()), "n_frames": len(items)}


def predict(model, items, batch_size, device):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(items), batch_size):
            chunk = items[i:i + batch_size]
            b = to_device(collate(chunk), device)
            p = model(b).cpu()
            for k, it in enumerate(chunk):
                out.append(p[k, : it["gm"].shape[0], : it["S"]])
    return out


def to_device(b, device):
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in b.items()}
