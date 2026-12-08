"""Split generation, split files, id -> path resolution."""
import json
import os
import random
from collections import Counter

import pytest

from d0 import pools, splits


def toy_pool(n=120, seed=0):
    rng = random.Random(seed)
    ids = [f"model{i}" for i in range(1, n + 1)]
    return ids, {fid: rng.choice([11, 12, 13, 14]) for fid in ids}


def test_disjoint_cover_sizes_and_nested():
    ids, st = toy_pool()
    out = splits.make_splits(ids, st, test_size=20, val_size=10, n_splits=3, seed=5)
    tests = [set(s["test"]) for s in out]
    assert not (tests[0] & tests[1] or tests[0] & tests[2] or tests[1] & tests[2])
    for s in out:
        t, v, p = set(s["test"]), set(s["val"]), set(s["train_pool"])
        assert len(t) == 20 and len(v) == 10 and len(p) == 90
        assert not (t & v or t & p or v & p)
        assert t | v | p == set(ids)
        assert set(splits.train_ids(s, 10)) <= set(splits.train_ids(s, 25))
    assert out[0]["val"] != out[1]["val"]


def test_deterministic_and_input_order_independent():
    ids, st = toy_pool()
    a = splits.make_splits(ids, st, 20, 10, seed=7)
    b = splits.make_splits(list(reversed(ids)), st, 20, 10, seed=7)
    c = splits.make_splits(ids, st, 20, 10, seed=8)
    assert a == b and a != c
    fa = splits.dumps(splits.build_split_file("natural_period", a[0], 7, "gen@x"))
    fb = splits.dumps(splits.build_split_file("natural_period", b[0], 7, "gen@x"))
    assert fa == fb  # byte-identical


def test_stratification_keeps_story_mix():
    ids, st = toy_pool(1000, seed=1)
    out = splits.make_splits(ids, st, 200, 100, seed=3)
    pool_mix = Counter(st.values())
    for s in out:
        mix = Counter(st[f] for f in s["test"])
        for k in pool_mix:
            assert abs(mix[k] / 200 - pool_mix[k] / 1000) < 0.02
        small = Counter(st[f] for f in s["train_pool"][:40])
        assert min(small.values()) >= 8  # a 40-frame training set still has every story count


def test_pool_too_small_raises():
    ids, st = toy_pool(50)
    with pytest.raises(ValueError):
        splits.make_splits(ids, st, 20, 10)


def test_validate_split_detects_edits():
    ids, st = toy_pool()
    d = splits.build_split_file("natural_period", splits.make_splits(ids, st, 20, 10)[0], 0, "g")
    assert splits.validate_split(d)
    bad = json.loads(json.dumps(d))
    bad["val"][0] = bad["test"][0]
    with pytest.raises(ValueError):
        splits.validate_split(bad)
    bad["sha256"] = splits.lists_sha256(bad["test"], bad["val"], bad["train_pool"])
    with pytest.raises(ValueError):  # overlap caught even with a matching hash
        splits.validate_split(bad)


def test_train_ids_limit():
    ids, st = toy_pool()
    s = splits.make_splits(ids, st, 20, 10)[0]
    with pytest.raises(ValueError):
        splits.train_ids(s, 91)


def test_graph_path_resolution():
    subs = {"model1": "full_modal_no_PH", "model105": "full_natural_period_test_no_PH"}
    p = pools.graph_path("natural_period", "model105", "/root", subs).replace("\\", "/")
    assert p == "/root/full_natural_period_test_no_PH/model105/structure_graph_NodeAsNode.pt"
    with pytest.raises(ValueError):
        pools.graph_path("natural_period", "x105", "/root", {"x105": "full_modal_no_PH"})
    with pytest.raises(ValueError):
        pools.graph_path("natural_period", "model7", "/root", {"model7": "full_test_natural_period"})
    s = pools.sidecar_path("natural_period", "model105", "/side").replace("\\", "/")
    assert s == "/side/full_modal_no_PH/model105/rebar.pt"


# ---------------------------------------------------------------- committed files
EXPECTED = {"natural_period": (200, 100, 700), "static_linear": (200, 100, 700), "static_nonlinear": (100, 50, 350)}


@pytest.mark.parametrize("task", list(EXPECTED))
def test_committed_split_files(task):
    if not splits.split_path(task, 0).exists():
        pytest.skip("split files not generated")
    man = pools.load_pool_manifest(task)
    pool = set(man["frames"])
    assert len(pool) == pools.get_task(task).pool_size
    tests = []
    for k in range(3):
        d = splits.load_split(task, k)
        assert (d["sizes"]["test"], d["sizes"]["val"], d["sizes"]["train_pool"]) == EXPECTED[task]
        assert set(d["test"]) | set(d["val"]) | set(d["train_pool"]) == pool
        tests.append(set(d["test"]))
    assert not (tests[0] & tests[1] or tests[0] & tests[2] or tests[1] & tests[2])


@pytest.mark.parametrize("task", list(EXPECTED))
def test_committed_split_files_regenerate(task):
    if not splits.split_path(task, 0).exists():
        pytest.skip("split files not generated")
    import importlib.util
    spec = importlib.util.spec_from_file_location("mk", pools.REPO / "tools" / "d0_make_splits.py")
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    for d in mk.generate(task, mk.SEED, "x"):
        old = splits.load_split(task, d["split_index"])
        assert old["sha256"] == d["sha256"]


@pytest.mark.parametrize("task", list(EXPECTED))
def test_ids_resolve_to_existing_files(task):
    root = "/path/to/graphs"
    if not os.path.isdir(root) or not pools.pool_manifest_path(task).exists():
        pytest.skip("E: not available")
    subs = pools.subfolder_map(task)
    for fid in list(subs)[::25]:
        assert os.path.exists(pools.graph_path(task, fid, root, subs))
