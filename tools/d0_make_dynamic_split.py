"""Splits of the dynamic (NRHA) frames built by tools/d0_build_dynamic.py (frames with status ok).

split0 (random, stratified by pool): test and val drawn per pool in proportion to the pool size; the remaining
frames, shuffled, form the training order (n_train takes a prefix, so smaller training sets are nested).
split1 (ground-motion held out): whole ground-motion records are held out; test = every frame whose record is in a
random set of records covering about the test fraction; val and train as split0 on the other frames.
Keys are '<pool>/<id>'.

usage: python tools/d0_make_dynamic_split.py --root <D0_data/dynamic> --out splits/dynamic [--test 400 --val 200]
"""
import argparse
import json
import os
import random


def ok_frames(root):
    out = {}
    for f in sorted(os.listdir(os.path.join(root, "_build"))):
        pool = f[:-6]
        last = {}
        for line in open(os.path.join(root, "_build", f)):
            if line.strip():
                r = json.loads(line)
                last[r["id"]] = r  # a later line (retry) supersedes an earlier one
        for fid, r in last.items():
            if r["status"] in ("ok", "exists"):
                out[f"{pool}/{fid}"] = r.get("eq")
    return out


def stratified(keys, n_test, n_val, rng):
    by = {}
    for k in keys:
        by.setdefault(k.split("/")[0], []).append(k)
    tot = len(keys)
    test, val, rest = [], [], []
    for pool in sorted(by):
        ks = sorted(by[pool])
        rng.shuffle(ks)
        nt, nv = round(n_test * len(ks) / tot), round(n_val * len(ks) / tot)
        test += ks[:nt]
        val += ks[nt:nt + nv]
        rest += ks[nt + nv:]
    rng.shuffle(rest)
    return sorted(test), sorted(val), rest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", type=int, default=400)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    frames = ok_frames(a.root)
    keys = sorted(frames)
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(a.seed)
    te, va, tr = stratified(keys, a.test, a.val, rng)
    s0 = {"name": "split0", "kind": "random, stratified by pool", "test": te, "val": va, "train": tr}
    # split1: hold out whole ground-motion records
    eqs = sorted({e for e in frames.values()})
    rng = random.Random(a.seed + 1)
    rng.shuffle(eqs)
    held, n = set(), 0
    for e in eqs:
        if n >= a.test:
            break
        held.add(e)
        n += sum(1 for v in frames.values() if v == e)
    te1 = sorted(k for k in keys if frames[k] in held)
    other = [k for k in keys if frames[k] not in held]
    _, va1, tr1 = stratified(other, 0, a.val, rng)
    s1 = {"name": "split1", "kind": "ground-motion records held out", "held_out_records": sorted(held),
          "test": te1, "val": va1, "train": tr1}
    for s in (s0, s1):
        assert not (set(s["test"]) & set(s["val"])) and not (set(s["test"]) & set(s["train"]))
        assert not (set(s["val"]) & set(s["train"]))
        json.dump(s, open(os.path.join(a.out, s["name"] + ".json"), "w"), indent=0)
        print(s["name"], {k: len(s[k]) for k in ("test", "val", "train")})


if __name__ == "__main__":
    main()
