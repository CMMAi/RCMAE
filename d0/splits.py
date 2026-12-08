"""Split files.

Generation:
  * three splits k = 0, 1, 2 whose test sets are pairwise disjoint;
  * stratified by story count (st): a stratified order is built by giving the i-th frame of a
    shuffled stratum of size n_s the key (i + u) / n_s, u ~ U[0, 1), and sorting by key, so every
    contiguous block of the order has (almost) the pool's story mix;
  * test_k = block k of the global stratified order (disjoint by construction);
  * val_k and train_pool_k: the remaining frames re-ordered with a split-specific stratified
    order; val_k = first V, train_pool_k = the rest, in order. train_pool[:n] is the training set
    for n frames, so smaller training sets are nested in larger ones and are stratified too.
All randomness comes from random.Random(seed) / random.Random(seed * 1000 + k + 1).
"""
import hashlib
import json
import random
from collections import defaultdict

from d0 import pools

SCHEMA = 1


def stratified_order(ids, strata, rng):
    """ids sorted (deterministic input order) -> stratified random order."""
    groups = defaultdict(list)
    for fid in pools.sort_ids(ids):
        groups[strata[fid]].append(fid)
    keyed = []
    for s in sorted(groups):
        g = groups[s][:]
        rng.shuffle(g)
        n = len(g)
        for i, fid in enumerate(g):
            keyed.append(((i + rng.random()) / n, fid))
    keyed.sort()
    return [fid for _, fid in keyed]


def lists_sha256(test, val, train_pool):
    payload = json.dumps({"test": test, "val": val, "train_pool": train_pool}, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_splits(ids, strata, test_size, val_size, n_splits=3, seed=0):
    ids = pools.sort_ids(ids)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate ids")
    if n_splits * test_size + val_size > len(ids):
        raise ValueError(f"pool of {len(ids)} too small for {n_splits} disjoint tests of {test_size} + val {val_size}")
    order = stratified_order(ids, strata, random.Random(seed))
    out = []
    for k in range(n_splits):
        test = order[k * test_size:(k + 1) * test_size]
        tset = set(test)
        rest = [fid for fid in ids if fid not in tset]
        order_k = stratified_order(rest, strata, random.Random(seed * 1000 + k + 1))
        val, train_pool = order_k[:val_size], order_k[val_size:]
        out.append({"split_index": k, "test": test, "val": val, "train_pool": train_pool})
    return out


def build_split_file(task, split, seed, generator, stratify_by="st", pool_name=None):
    tp = pools.get_task(task)
    d = {
        "schema": SCHEMA,
        "task": task,
        "pool": pool_name or "+".join(tp.subfolders),
        "id_scheme": "modelN = OpenSees raw folder name",
        "split_index": split["split_index"],
        "generator": generator,
        "rng_seed": seed,
        "stratify_by": [stratify_by] if stratify_by else None,
        "test_disjoint_across_splits": True,
        "test": split["test"],
        "val": split["val"],
        "train_pool": split["train_pool"],
        "sizes": {"test": len(split["test"]), "val": len(split["val"]), "train_pool": len(split["train_pool"])},
    }
    d["sha256"] = lists_sha256(d["test"], d["val"], d["train_pool"])
    return d


def dumps(d):
    return json.dumps(d, indent=1) + "\n"


def split_path(task, k):
    return pools.SPLIT_DIR / task / f"split_{k}.json"


def load_split(task, k):
    with open(split_path(task, k), encoding="utf-8") as f:
        d = json.load(f)
    validate_split(d)
    if d["task"] != task or d["split_index"] != k:
        raise ValueError(f"split file {split_path(task, k)} holds task {d['task']} split {d['split_index']}")
    return d


def validate_split(d):
    t, v, p = d["test"], d["val"], d["train_pool"]
    if lists_sha256(t, v, p) != d["sha256"]:
        raise ValueError("split file sha256 does not match its lists (edited by hand?)")
    st, sv, sp = set(t), set(v), set(p)
    if len(st) != len(t) or len(sv) != len(v) or len(sp) != len(p):
        raise ValueError("duplicate ids inside a split list")
    if st & sv or st & sp or sv & sp:
        raise ValueError("test / val / train_pool overlap")
    if d["sizes"] != {"test": len(t), "val": len(v), "train_pool": len(p)}:
        raise ValueError("sizes field does not match the lists")
    return True


def train_ids(split, n_train):
    if n_train > len(split["train_pool"]):
        raise ValueError(f"n_train {n_train} > train_pool {len(split['train_pool'])}")
    return split["train_pool"][:n_train]
