"""Scan the three downstream pools once (read-only) and write the pool manifests
splits/<task>/pool.json used by the split generator and the id -> path resolver.

For every frame: subfolder, node / edge counts, spans (bx, by) and stories (st) from grid_num,
sha256 of the original graph file and of the corrected graph file, and checks that
  * the corrected graph has the same node count and the same edge_index as the original,
  * the P1b sidecar exists, belongs to this frame and has the same edge order.
For natural_period the stored periods y[0, :3] (= T1, T2, T3) are recorded too.

Resumable: per-frame results are appended to <work>/<task>.jsonl and skipped on a rerun.
Memory: one graph at a time.

usage:
  python tools/d0_scan_pools.py --tasks natural_period static_linear static_nonlinear \
      --graph_root /path/to/graphs \
      --corrected_root /path/to/corrected_graphs \
      --rebar_root /path/to/rebar_sidecars \
      --work /path/to/d0_data/scan
"""
import argparse
import hashlib
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from d0 import pools  # noqa: E402


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def edge_sha(ei):
    return hashlib.sha256(ei.to(torch.int64).contiguous().cpu().numpy().tobytes()).hexdigest()


def scan_frame(task, sub, fid, a):
    tp = pools.get_task(task)
    rec = {"id": fid, "subfolder": sub}
    p = os.path.join(a.graph_root, sub, fid, tp.graph_file)
    g = torch.load(p, weights_only=False)
    gn = [int(v) for v in g.grid_num.tolist()]
    rec.update(n_nodes=int(g.x.shape[0]), n_edges=int(g.edge_index.shape[1]), bx=gn[0], by=gn[1], st=gn[2],
               x_dim=int(g.x.shape[1]), edge_dim=int(g.edge_attr.shape[1]), y_dim=int(g.y.shape[1]),
               path_attr=str(getattr(g, "path", "")), sha256_original=sha256_file(p))
    if task == "natural_period":
        y = g.y[:, :3]
        if not torch.allclose(y, y[:1].expand_as(y)):
            raise ValueError(f"{fid}: periods differ across nodes")
        rec["T123"] = [float(v) for v in y[0].tolist()]
    es = edge_sha(g.edge_index)
    rec["edge_index_sha256"] = es
    # corrected graph
    pc = os.path.join(a.corrected_root, sub, fid, tp.graph_file)
    if os.path.exists(pc):
        gc = torch.load(pc, weights_only=False)
        rec["sha256_corrected"] = sha256_file(pc)
        rec["corrected_same_topology"] = bool(gc.x.shape == g.x.shape and edge_sha(gc.edge_index) == es
                                              and gc.edge_attr.shape == g.edge_attr.shape)
        rec["corrected_same_y"] = bool(torch.equal(gc.y, g.y))
        del gc
    else:
        rec["sha256_corrected"] = None
    # P1b sidecar
    ps = pools.sidecar_path(task, fid, a.rebar_root)
    if os.path.exists(ps):
        side = torch.load(ps, weights_only=False)
        m = side["meta"]
        rec["sidecar_ok"] = bool(m["model"] == fid and m["edge_index_sha256"] == es
                                 and m["num_nodes"] == rec["n_nodes"] and m["num_edges"] == rec["n_edges"])
        rec["sidecar_sha256"] = sha256_file(ps)
    else:
        rec["sidecar_ok"] = False
        rec["sidecar_sha256"] = None
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=list(pools.TASKS))
    ap.add_argument("--graph_root", default="/path/to/graphs")
    ap.add_argument("--corrected_root", default="/path/to/corrected_graphs")
    ap.add_argument("--rebar_root", default="/path/to/rebar_sidecars")
    ap.add_argument("--work", default="/path/to/d0_data/scan")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    for task in a.tasks:
        tp = pools.get_task(task)
        jl = os.path.join(a.work, f"{task}.jsonl")
        done = {}
        if os.path.exists(jl):
            with open(jl, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    done[r["id"]] = r
        t0 = time.time()
        todo = []
        for sub in tp.subfolders:
            for fid in os.listdir(os.path.join(a.graph_root, sub)):
                todo.append((sub, fid))
        with open(jl, "a", encoding="utf-8") as f:
            for k, (sub, fid) in enumerate(todo):
                if fid in done:
                    continue
                rec = scan_frame(task, sub, fid, a)
                done[fid] = rec
                f.write(json.dumps(rec) + "\n")
                f.flush()
                if k % 100 == 0:
                    print(f"{task} {k}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
        ids = [fid for _, fid in todo]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{task}: duplicate ids across subfolders")
        if len(ids) != tp.pool_size:
            raise ValueError(f"{task}: expected {tp.pool_size} frames, found {len(ids)}")
        frames = {fid: {k: v for k, v in done[fid].items() if k != "id"} for fid in pools.sort_ids(ids)}
        bad = [fid for fid, r in frames.items()
               if r["sha256_corrected"] is None or not r.get("corrected_same_topology") or not r["sidecar_ok"]]
        man = {
            "task": task,
            "id_scheme": "modelN = OpenSees raw folder name",
            "graph_file": tp.graph_file,
            "subfolders": list(tp.subfolders),
            "sidecar_pool": tp.sidecar_pool,
            "source_roots": {"original": a.graph_root, "corrected": a.corrected_root, "rebar": a.rebar_root},
            "n_frames": len(frames),
            "problems": bad,
            "frames": frames,
        }
        out = pools.pool_manifest_path(task)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(man, f, indent=1)
        print(f"{task}: {len(frames)} frames, problems {len(bad)} -> {out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
