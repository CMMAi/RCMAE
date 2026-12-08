"""Build the dynamic (NRHA) downstream data in the corrected pretraining format.

Sources (read-only), per frame /path/to/raw_frames/<pool>/<modelN>/:
  structure + Section + Results/MasterNode (eigen*.csv) -> corrected graph x [N, 73], edge_attr [E, 11]
      (DataGeneration/structure2graph_pretrain.build_graph, the builder of the pretraining
      graphs; it only returns the graph, nothing is written into the frame folder)
  Results/MasterNode/dis.csv   floor master-node displacements, columns <node>dof1 (X), <node>dof2 (Y), cm,
                               one row per analysis step; interpolated onto t = 0.02 k (the 100 % DBE runs cut
                               the step where convergence is hard, so their rows are irregular)
  GroundMotion/*_FN.txt, *_FP.txt   input accelerations (X = FN, Y = FP), sample i at t = 0.02 i, applied with
                               factor 0.1 (generate_OpenSees Path series); zero after the record ends
  Results/finish_dynamic.txt   analysis finished

Per frame, written to <out>/<pool>/<modelN>/dynamic.pt (never over an existing different file):
  x, edge_index, edge_attr, grid_num   corrected graph
  disp  float32 [T, S, 2]   master-node displacement of each story level (S = number of stories, ordered by
                            height) in X and Y at t = dt, 2 dt, ..., T dt
  gm    float32 [T, 2]      applied ground acceleration (FN, FP; file value x 0.1) at the same instants
  dt, eq (ground-motion record name), pool, id, master_nodes, source
Frames without a finished or complete analysis, or with inconsistent files, are skipped and logged.
Progress: <out>/_build/<pool>.jsonl (resumable).

usage: python tools/d0_build_dynamic.py --out /path/to/d0_data/dynamic [--pools ...] [--limit n]
"""
import argparse
import contextlib
import csv
import io
import json
import os
import re
import sys
import time

import numpy as np
import torch

RAW = "/path/to/raw_frames"
POOLS = ("full_100DBE_515_dynamic", "RC_fixed_100DBE_dynamic", "full_50DBE_501_dynamic", "full_50DBE_400_dynamic",
         "full_dynamic")
BUILDER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "DataGeneration")
GM_DT, GM_FACTOR = 0.02, 0.1  # generate_OpenSees: timeSeries('Path', ..., '-dt', dt, '-factor', 0.1), dt = 0.02


def read_disp(path, dt):
    """(disp [T, S, 2] on t = dt, 2 dt, ..., T dt, master nodes, number of irregular steps, end time) from
    MasterNode/dis.csv. Every column is linearly interpolated onto the uniform grid (the analysis starts
    from rest at t = 0)."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    cols = rows[0][2:]
    nodes = []
    for k in range(0, len(cols), 2):
        m1, m2 = re.fullmatch(r"(\d+)dof1", cols[k]), re.fullmatch(r"(\d+)dof2", cols[k + 1])
        if not m1 or not m2 or m1.group(1) != m2.group(1):
            raise ValueError(f"unexpected header {cols[k]} {cols[k + 1]}")
        nodes.append(int(m1.group(1)))
    a = np.array([[float(v) for v in r[1:]] for r in rows[1:] if r], dtype=np.float64)
    t = a[:, 0]
    if np.any(np.diff(t) < 0):
        raise ValueError("Time column decreases")
    # very small sub-steps can print the same (rounded) time twice: keep the last row of each time
    last = np.r_[np.diff(t) > 0, True]
    a, t = a[last], t[last]
    irregular = int((np.abs(np.diff(t) - dt) > 1e-6).sum())
    T = int(np.floor(t[-1] / dt + 1e-6))
    grid = dt * np.arange(1, T + 1)
    v = a[:, 1:]
    t0, v0 = np.concatenate([[0.0], t]), np.vstack([np.zeros((1, v.shape[1])), v])
    out = np.stack([np.interp(grid, t0, v0[:, c]) for c in range(v.shape[1])], 1)
    return out.reshape(T, len(nodes), 2), nodes, irregular, float(t[-1])


def read_gm(folder):
    fn = fp = None
    for f in os.listdir(folder):
        d = f.split(".")[0].split("_")[-1]
        if d == "FN":
            fn = f
        elif d == "FP":
            fp = f
    if fn is None or fp is None:
        raise ValueError("FN / FP record missing")
    load = lambda f: np.array([float(v) for v in open(os.path.join(folder, f)).read().split()])  # noqa: E731
    return load(fn), load(fp), fn.rsplit("_", 1)[0]


def build_one(pool, fid, out, S2G):
    src = os.path.join(RAW, pool, fid)
    if not os.path.exists(os.path.join(src, "Results", "finish_dynamic.txt")):
        return {"id": fid, "status": "skip", "why": "no finish_dynamic.txt"}
    disp, nodes, irregular, t_end = read_disp(os.path.join(src, "Results", "MasterNode", "dis.csv"), GM_DT)
    gx, gy, eq = read_gm(os.path.join(src, "GroundMotion"))
    T = disp.shape[0]
    duration = GM_DT * (max(len(gx), len(gy)) - 1)
    if t_end < 0.95 * duration:
        return {"id": fid, "status": "skip", "why": f"analysis ended at {t_end:.2f} s of {duration:.2f} s"}
    # OpenSees Path series: sample i at t = i * GM_DT, zero after the last sample
    grid = GM_DT * np.arange(1, T + 1)
    gm = np.stack([np.interp(grid, GM_DT * np.arange(len(g)), g, right=0.0) for g in (gx, gy)], 1) * GM_FACTOR
    with contextlib.redirect_stdout(io.StringIO()):
        g = S2G.build_graph((src, None, 0.1, 0.1, 1 / 2))
    stories = int(torch.as_tensor(g.grid_num).flatten()[2])
    if disp.shape[1] != stories:
        return {"id": fid, "status": "skip", "why": f"{disp.shape[1]} master nodes for {stories} stories"}
    if g.x.shape[1] != 73 or g.edge_attr.shape[1] != 11:
        return {"id": fid, "status": "skip", "why": f"graph shapes {tuple(g.x.shape)} {tuple(g.edge_attr.shape)}"}
    if not np.isfinite(disp).all() or not np.isfinite(gm).all():
        return {"id": fid, "status": "skip", "why": "non-finite values"}
    rec = {"x": g.x.float(), "edge_index": g.edge_index, "edge_attr": g.edge_attr.float(),
           "grid_num": torch.as_tensor(g.grid_num), "disp": torch.from_numpy(disp.astype(np.float32)),
           "gm": torch.from_numpy(gm.astype(np.float32)), "dt": GM_DT, "eq": eq, "pool": pool, "id": fid,
           "master_nodes": nodes, "source": src}
    d = os.path.join(out, pool, fid)
    p = os.path.join(d, "dynamic.pt")
    if os.path.exists(p):
        old = torch.load(p, weights_only=False)
        same = all(torch.equal(old[k], rec[k]) for k in ("x", "edge_index", "edge_attr", "disp", "gm"))
        return {"id": fid, "status": "exists" if same else "conflict"}
    os.makedirs(d, exist_ok=True)
    torch.save(rec, p)
    return {"id": fid, "status": "ok", "T": T, "irregular_steps": irregular, "stories": stories, "eq": eq,
            "peak_disp": float(np.abs(disp).max()), "peak_gm": float(np.abs(gm).max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pools", nargs="+", default=list(POOLS))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    sys.path.insert(0, BUILDER)
    import structure2graph_pretrain as S2G
    os.makedirs(os.path.join(a.out, "_build"), exist_ok=True)
    for pool in a.pools:
        logp = os.path.join(a.out, "_build", pool + ".jsonl")
        done = set()
        if os.path.exists(logp):
            # frames that ended with an error are tried again (the new line supersedes the old one)
            last = {}
            for line in open(logp):
                if line.strip():
                    r = json.loads(line)
                    last[r["id"]] = r["status"]
            done = {k for k, s in last.items() if s != "error"}
        ids = sorted((f for f in os.listdir(os.path.join(RAW, pool)) if re.fullmatch(r"model\d+", f)),
                     key=lambda s: int(s[5:]))
        if a.limit:
            ids = ids[:a.limit]
        t0, n = time.time(), 0
        with open(logp, "a") as log:
            for fid in ids:
                if fid in done:
                    continue
                try:
                    r = build_one(pool, fid, a.out, S2G)
                except Exception as e:  # noqa: BLE001  (logged, frame skipped)
                    r = {"id": fid, "status": "error", "why": f"{type(e).__name__}: {e}"}
                log.write(json.dumps(r) + "\n")
                log.flush()
                n += 1
                if n % 50 == 0:
                    print(f"{pool}: {n} frames, {time.time() - t0:.0f} s", flush=True)
        print(f"{pool}: done ({n} new)", flush=True)


if __name__ == "__main__":
    main()
