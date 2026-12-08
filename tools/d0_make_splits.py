"""Write splits/<task>/split_{0,1,2}.json from the pool manifests (splits/<task>/pool.json).

The generator is deterministic: the same manifest and seed give byte-identical files.
The `generator` field records this script and the git commit it was run from, so rerunning on a
later commit changes only that field (the lists and their sha256 stay the same).

usage: python tools/d0_make_splits.py [--tasks ...] [--seed 20260929] [--check]
  --check   regenerate in memory and compare the lists with the committed files (no writing)
  --static_labels tri   the inverted-triangle static pools (static_linear_tri, static_nonlinear_tri):
            same rule, sizes and seed, files splits/<task>_tri/split_{0,1,2}.json (v1 files untouched)
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from d0 import pools, splits  # noqa: E402

SEED = 20260929


def git_hash():
    try:
        return subprocess.check_output(["git", "-C", str(pools.REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def generate(task, seed, generator):
    tp = pools.get_task(task)
    man = pools.load_pool_manifest(task)
    ids = list(man["frames"])
    strata = {fid: r["st"] for fid, r in man["frames"].items()}
    out = []
    for s in splits.make_splits(ids, strata, tp.test_size, tp.val_size, n_splits=3, seed=seed):
        out.append(splits.build_split_file(task, s, seed, generator))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=list(pools.TASKS))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--static_labels", default="v1", choices=list(pools.STATIC_LABEL_VERSIONS))
    a = ap.parse_args()
    if a.static_labels != "v1":
        a.tasks = [pools.static_pool(t, a.static_labels) for t in a.tasks if t in pools.STATIC_TASKS]
    gen = f"tools/d0_make_splits.py@{git_hash()}"
    for task in a.tasks:
        for d in generate(task, a.seed, gen):
            p = splits.split_path(task, d["split_index"])
            if a.check:
                old = json.load(open(p, encoding="utf-8"))
                same = all(old[k] == d[k] for k in ("test", "val", "train_pool", "sha256"))
                print(f"{p}: {'identical lists' if same else 'DIFFERENT'}")
                if not same:
                    raise SystemExit(1)
                continue
            with open(p, "w", encoding="utf-8", newline="\n") as f:
                f.write(splits.dumps(d))
            print(f"{p}: sizes {d['sizes']} sha256 {d['sha256'][:12]}")


if __name__ == "__main__":
    main()
