"""T3 / T11 real-data check over the static pools (read-only, one graph at a time).

Per frame:
  * the 11 dropped columns are exactly zero;
  * the topology mask equals (y[:, K] != 0) cell by cell (counts of disagreements);
  * every aligned edge (13 -> 11 columns) equals the face attributes of its source node
    (the relation that holds in the pretraining graphs); the legacy truncation is checked too;
  * valid / total cell counts per kept column (exclusion fractions).
Outputs a JSON summary (per task: all frames and each split's test set).

usage: python tools/d0_check_static.py [--out /path/to/d0_data/static_check.json]

--static_labels tri: the inverted-triangle pools (static_linear_tri, static_nonlinear_tri) and their
15-story OOD sets, for the original AND the corrected graphs (roots of the tri build); in addition per
frame: 26 stored / 15 target columns, the original and corrected graph share edge_index, y and loads,
and the load range. The v1 default run is unchanged.
  python tools/d0_check_static.py --static_labels tri --out /path/to/d0_data/static_tri/static_check.json
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from d0 import pools, splits  # noqa: E402
from d0 import static as ST  # noqa: E402

FACE_TO_EDGE = [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10]  # face block (fc, b, d, length, ...) -> edge order


def edge_face_match(x, ea11, ei):
    fb = torch.stack([x[:, 7 + 11 * f: 18 + 11 * f] for f in range(6)], 1)[:, :, FACE_TO_EDGE]
    cand = fb[ei[0]]
    return int(torch.isclose(cand, ea11[:, None, :], rtol=1e-5, atol=1e-8).all(-1).any(-1).sum())


TRI_ROOT = "/path/to/d0_data/static_tri"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph_root", default=None, help="default /path/to/graphs "
                    "(tri: <tri root>/original and <tri root>/corrected)")
    ap.add_argument("--out", default="/path/to/d0_data/static_check.json")
    ap.add_argument("--static_labels", default="v1", choices=list(pools.STATIC_LABEL_VERSIONS))
    ap.add_argument("--tri_root", default=TRI_ROOT)
    a = ap.parse_args()
    if a.static_labels == "v1":
        runs = [(task, task, a.graph_root or "/path/to/graphs", None)
                for task in ("static_linear", "static_nonlinear")]
    else:
        runs = []
        for task in pools.STATIC_TASKS:
            pool = pools.static_pool(task, a.static_labels)
            for p in (pool, pools.ood15f_static_pool(pool)):
                for v in ("original", "corrected"):
                    root = a.graph_root or os.path.join(a.tri_root, v)
                    other = os.path.join(a.tri_root, "corrected" if v == "original" else "original")
                    runs.append((f"{p}:{v}", p, root, other))
    res = {}
    for name, task, graph_root, other_root in runs:
        subs = pools.subfolder_map(task)
        per = {}
        t0 = time.time()
        for k, fid in enumerate(pools.sort_ids(subs)):
            g = torch.load(pools.graph_path(task, fid, graph_root, subs), weights_only=False)
            x, y = g.x.float(), g.y.float()
            m = ST.valid_mask(x)
            nz = y[:, ST.KEPT_COLS] != 0
            per[fid] = {
                "n": int(x.shape[0]), "e": int(g.edge_index.shape[1]),
                "zero_cols_max_abs": float(y[:, ST.ZERO_COLS].abs().max()),
                "valid_but_zero": int((m & ~nz).sum()), "invalid_but_nonzero": int((~m & nz).sum()),
                "valid_per_col": m.sum(0).tolist(),
                "edge_match_aligned": edge_face_match(x, ST.align_edge_attr(g.edge_attr.float()), g.edge_index),
                "edge_match_legacy": edge_face_match(x, g.edge_attr.float()[:, :11], g.edge_index),
                "col_max_abs": y[:, ST.KEPT_COLS].abs().max(0).values.tolist(),
            }
            if other_root is not None:  # tri: shapes, the twin variant, loads
                o = torch.load(pools.graph_path(task, fid, other_root, subs), weights_only=False)
                per[fid].update({
                    "shapes_ok": (x.shape[1], g.edge_attr.shape[1], y.shape[1], len(ST.KEPT_COLS)) == (73, 13, 26, 15),
                    "targets_15": int(ST.targets(y).shape[1]),
                    "twin_same_edge_index": bool(torch.equal(o.edge_index, g.edge_index)),
                    "twin_same_y": bool(torch.equal(o.y, g.y)),
                    "twin_same_loads": float(o.x_load) == float(g.x_load) and float(o.y_load) == float(g.y_load),
                    "load": [float(g.x_load), float(g.y_load)],
                })
                del o
            if k % 100 == 0:
                print(f"{task} {k}/{len(subs)} {time.time() - t0:.0f}s", flush=True)

        def summarise(ids):
            n = sum(per[f]["n"] for f in ids)
            valid = [sum(per[f]["valid_per_col"][c] for f in ids) for c in range(15)]
            tot = sum(valid)
            e = sum(per[f]["e"] for f in ids)
            mom = max(max(per[f]["col_max_abs"][c] for f in ids) for c in range(2, 10))
            return {
                "frames": len(ids), "nodes": n, "edges": e,
                "zero_cols_max_abs": max(per[f]["zero_cols_max_abs"] for f in ids),
                "valid_but_zero": sum(per[f]["valid_but_zero"] for f in ids),
                "invalid_but_nonzero": sum(per[f]["invalid_but_nonzero"] for f in ids),
                "edge_match_aligned_frac": sum(per[f]["edge_match_aligned"] for f in ids) / e,
                "edge_match_legacy_frac": sum(per[f]["edge_match_legacy"] for f in ids) / e,
                "excluded_26": 1 - tot / (26 * n), "excluded_15": 1 - tot / (15 * n),
                "excluded_per_col": {ST.KEPT_NAMES[c]: 1 - valid[c] / n for c in range(15)},
                "col_max_over_moment_max": {ST.KEPT_NAMES[c]: max(per[f]["col_max_abs"][c] for f in ids) / mom
                                            for c in range(2, 10)},
            }
        out = {"all": summarise(list(per))}
        if other_root is not None:
            ids = list(per)
            loads = [per[f]["load"] for f in ids]
            out["all"].update({
                "shapes_ok_frames": sum(per[f]["shapes_ok"] for f in ids),
                "targets_15_frames": sum(per[f]["targets_15"] == 15 for f in ids),
                "twin_same_edge_index_frames": sum(per[f]["twin_same_edge_index"] for f in ids),
                "twin_same_y_frames": sum(per[f]["twin_same_y"] for f in ids),
                "twin_same_loads_frames": sum(per[f]["twin_same_loads"] for f in ids),
                "x_load_min_max": [min(v[0] for v in loads), max(v[0] for v in loads)],
                "y_load_min_max": [min(v[1] for v in loads), max(v[1] for v in loads)],
                "abs_load_max": max(max(abs(v[0]), abs(v[1])) for v in loads),
            })
        if pools.get_task(task).test_size:
            for k in range(3):
                s = splits.load_split(task, k)
                out[f"split_{k}:test"] = summarise(s["test"])
        res[name] = out
        print(name, json.dumps(out["all"], indent=1), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
