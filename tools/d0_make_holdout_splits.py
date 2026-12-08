"""P4: geometry manifests and OOD hold-out split files (d0/holdout.py).

Step 1 (--scan, needs the graph files): read every frame of the task pool once and write
  splits/<task>/geometry.json = {id: {st, bx, by, xspan, yspan}}
  st / bx / by are cross-checked against grid_num and against splits/<task>/pool.json.
Step 2 (default): from the base split files splits/<task>/split_{0,1,2}.json and geometry.json write
  splits/<task>/holdout_<group>/split_{0,1,2}.json for every group, and print the counts.
The base split files and pool.json are only read, never written.

usage:
  python tools/d0_make_holdout_splits.py --scan --graph_root /path/to/graphs
  python tools/d0_make_holdout_splits.py [--tasks ...] [--groups ...]
  python tools/d0_make_holdout_splits.py --check     # regenerate in memory and compare with the files
  --static_labels tri: the same for the inverted-triangle static pools (splits/<task>_tri/...), e.g.
  python tools/d0_make_holdout_splits.py --static_labels tri --scan --graph_root <tri root>/original
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from d0 import holdout as H  # noqa: E402
from d0 import pools, splits  # noqa: E402


def git_hash():
    try:
        return subprocess.check_output(["git", "-C", str(pools.REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def scan(task, graph_root):
    import torch

    man = pools.load_pool_manifest(task)
    subs = pools.subfolder_map(task, man)
    frames = {}
    for k, fid in enumerate(pools.sort_ids(man["frames"])):
        g = torch.load(pools.graph_path(task, fid, graph_root, subs), weights_only=False)
        geo = H.frame_geometry(g.x, g.grid_num)
        rec = man["frames"][fid]
        if (geo["st"], geo["bx"], geo["by"]) != (rec["st"], rec["bx"], rec["by"]):
            raise ValueError(f"{task} {fid}: geometry {geo} disagrees with pool.json {rec}")
        frames[fid] = geo
        del g
        if (k + 1) % 250 == 0:
            print(f"  {task}: {k + 1}/{len(man['frames'])}", flush=True)
    d = {"task": task, "source_root": str(graph_root), "generator": f"tools/d0_make_holdout_splits.py@{git_hash()}",
         "fields": {"st": "stories = grid_num[2]", "bx": "X bays = grid_num[0]", "by": "Y bays = grid_num[1]",
                    "xspan": "X span (cm) = nonzero x_n/x_p face length", "yspan": "Y span (cm) = nonzero y_n/y_p face length"},
         "n_frames": len(frames), "frames": frames}
    p = H.geometry_path(task)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(d, indent=1) + "\n")
    print(f"{p}: {len(frames)} frames")


def generate(task, group, generator):
    geo = H.load_geometry(task)
    return [H.build_holdout_file(task, splits.load_split(task, k), geo, group, generator) for k in range(3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=list(pools.TASKS))
    ap.add_argument("--groups", nargs="+", default=list(H.GROUPS))
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--graph_root", default=os.environ.get("D0_GRAPH_ROOT", "/path/to/graphs"))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--static_labels", default="v1", choices=list(pools.STATIC_LABEL_VERSIONS))
    a = ap.parse_args()
    if a.static_labels != "v1":
        a.tasks = [pools.static_pool(t, a.static_labels) for t in a.tasks if t in pools.STATIC_TASKS]
    if a.scan:
        for task in a.tasks:
            scan(task, a.graph_root)
        return
    gen = f"tools/d0_make_holdout_splits.py@{git_hash()}"
    print(f"{'task':18s} {'group':10s} k  train_pool  val  ID-test  OOD-test")
    for task in a.tasks:
        for group in a.groups:
            for d in generate(task, group, gen):
                p = H.holdout_split_path(task, group, d["split_index"])
                if a.check:
                    old = json.load(open(p, encoding="utf-8"))
                    same = all(old[k] == d[k] for k in ("test", "val", "train_pool", "ood_test", "sha256", "ood_sha256"))
                    print(f"{p}: {'identical lists' if same else 'DIFFERENT'}")
                    if not same:
                        raise SystemExit(1)
                    continue
                os.makedirs(p.parent, exist_ok=True)
                with open(p, "w", encoding="utf-8", newline="\n") as f:
                    f.write(splits.dumps(d))
                s = d["sizes"]
                print(f"{task:18s} {group:10s} {d['split_index']}  {s['train_pool']:10d} {s['val']:4d} {s['test']:8d} "
                      f"{s['ood_test']:9d}")


if __name__ == "__main__":
    main()
