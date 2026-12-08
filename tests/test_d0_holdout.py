"""P4 OOD hold-out: geometry, hold-out split files, runner OOD evaluation, summary filtering."""
import json
import os

import pytest
import torch

import run_d0
from d0 import data as D
from d0 import holdout as H
from d0 import pools
from d0 import splits as S
from d0 import summary as SM
from d0 import trainer as T

from test_d0_training import smoke_args, synthetic_frames

GRAPH_ROOT = "/path/to/graphs"
MIN_OOD = 50


def fake_x(st=12, bx=3, by=4, xspan=800.0, yspan=600.0, n=6):
    x = torch.zeros(n, 73)
    x[:, 0], x[:, 1], x[:, 2] = bx, by, st
    x[0, 10] = xspan  # x_n length
    x[1, 21] = xspan  # x_p length
    x[2, 32] = yspan  # y_n length
    x[3, 43] = yspan  # y_p length
    x[4, 65] = 450.0  # z_p length must not matter
    return x


# ---------------------------------------------------------------- geometry
def test_frame_geometry_reads_counts_and_spans():
    g = H.frame_geometry(fake_x(), torch.tensor([3, 4, 12]))
    assert g == {"st": 12, "bx": 3, "by": 4, "xspan": 800, "yspan": 600}


def test_frame_geometry_rejects_mixed_spans_and_grid_mismatch():
    x = fake_x()
    x[5, 21] = 1000.0
    with pytest.raises(ValueError):
        H.frame_geometry(x)
    with pytest.raises(ValueError):
        H.frame_geometry(fake_x(), torch.tensor([3, 4, 13]))


def test_group_rules():
    g = {"st": 13, "bx": 5, "by": 2, "xspan": 1000, "yspan": 600}
    assert H.is_held_out(g, "story13") and H.is_held_out(g, "xbay5") and H.is_held_out(g, "xspan1000")
    g2 = {"st": 12, "bx": 4, "by": 5, "xspan": 800, "yspan": 1000}  # Y properties never count
    assert not any(H.is_held_out(g2, k) for k in H.GROUPS)
    with pytest.raises(KeyError):
        H.is_held_out(g, "story12")


# ---------------------------------------------------------------- split derivation (toy pool)
def toy():
    ids = [f"model{i}" for i in range(1, 61)]
    geo = {f: {"st": 11 + i % 4, "bx": 2 + i % 4, "by": 2, "xspan": [600, 800, 1000][i % 3], "yspan": 600}
           for i, f in enumerate(ids)}
    st = {f: g["st"] for f, g in geo.items()}
    base = [S.build_split_file("natural_period", s, 1, "t") for s in S.make_splits(ids, st, 10, 8, seed=1)]
    return ids, geo, base


@pytest.mark.parametrize("group", list(H.GROUPS))
def test_make_holdout_split_filters_and_keeps_order(group):
    ids, geo, base = toy()
    out_ids = set(H.held_out_ids(geo, group))
    for b in base:
        d = H.build_holdout_file("natural_period", b, geo, group, "t")
        H.validate_holdout_split(d)
        for k in ("test", "val", "train_pool"):
            assert d[k] == [f for f in b[k] if f not in out_ids]
            assert not set(d[k]) & out_ids
        assert d["ood_test"] == pools.sort_ids(out_ids)
        assert set(d["test"] + d["val"] + d["train_pool"] + d["ood_test"]) == set(ids)
        assert d["holdout"]["base_split_sha256"] == b["sha256"]
        assert set(S.train_ids(d, 5)) <= set(S.train_ids(d, 12))  # nested prefixes


def test_validate_holdout_rejects_edits():
    ids, geo, base = toy()
    d = H.build_holdout_file("natural_period", base[0], geo, "story13", "t")
    bad = json.loads(json.dumps(d))
    bad["ood_test"] = bad["ood_test"][1:]
    bad["sizes"]["ood_test"] -= 1
    with pytest.raises(ValueError):
        H.validate_holdout_split(bad)
    bad = json.loads(json.dumps(d))
    bad["ood_test"].append(bad["test"][0])
    with pytest.raises(ValueError):
        H.validate_holdout_split(bad)


# ---------------------------------------------------------------- committed files
@pytest.mark.parametrize("task", list(pools.TASKS))
def test_geometry_manifest_matches_pool_manifest(task):
    geo = H.load_geometry(task)
    man = pools.load_pool_manifest(task)["frames"]
    assert set(geo) == set(man)
    for fid, g in geo.items():
        assert (g["st"], g["bx"], g["by"]) == (man[fid]["st"], man[fid]["bx"], man[fid]["by"])
        assert g["xspan"] in (600, 800, 1000) and g["yspan"] in (600, 800, 1000)
        assert 11 <= g["st"] <= 14 and 2 <= g["bx"] <= 5 and 2 <= g["by"] <= 5


@pytest.mark.parametrize("task", list(pools.TASKS))
@pytest.mark.parametrize("group", list(H.GROUPS))
def test_committed_holdout_files(task, group):
    geo = H.load_geometry(task)
    out_ids = set(H.held_out_ids(geo, group))
    for k in range(3):
        base = S.load_split(task, k)  # base files untouched (sha256 still valid)
        d = H.load_holdout_split(task, group, k)
        assert d == H.build_holdout_file(task, base, geo, group, d["generator"])  # regenerable
        assert set(d["ood_test"]) == out_ids and len(out_ids) >= MIN_OOD
        for key in ("test", "val", "train_pool"):
            assert not set(d[key]) & out_ids
            assert set(d[key]) <= set(base[key])
        assert len(d["train_pool"]) >= 100 and len(d["test"]) >= 50


# ---------------------------------------------------------------- real graphs (skipped without the data)
@pytest.mark.skipif(not os.path.isdir(GRAPH_ROOT), reason="original graphs not available")
@pytest.mark.parametrize("task", list(pools.TASKS))
def test_geometry_on_real_graphs(task):
    geo = H.load_geometry(task)
    subs = pools.subfolder_map(task)
    for fid in pools.sort_ids(geo)[:: max(1, len(geo) // 15)]:
        g = torch.load(pools.graph_path(task, fid, GRAPH_ROOT, subs), weights_only=False)
        assert H.frame_geometry(g.x, g.grid_num) == geo[fid]


# ---------------------------------------------------------------- runner with a hold-out split
@pytest.fixture
def holdout_env(monkeypatch, tmp_path):
    ids = [f"model{i}" for i in range(1, 47)]
    base = S.build_split_file("natural_period", {"split_index": 0, "test": ids[:10], "val": ids[10:18],
                                                 "train_pool": ids[18:40]}, 0, "test")
    # ids 41-46 are the held-out frames (pool of 46; never in the base lists)
    split = dict(base)
    split.update(ood_test=ids[40:], holdout={"group": "story13", "rule": "st == 13",
                                             "base_split_sha256": base["sha256"], "base_sizes": base["sizes"]})
    split["sizes"] = dict(base["sizes"], ood_test=6)
    split["ood_sha256"] = H.ood_sha256(split["ood_test"])
    H.validate_holdout_split(split)
    frames = synthetic_frames(ids)
    rows = {}
    for fid, fr in frames.items():
        t = fr.y_graph.tolist()
        rows[fid] = {"Tx": str(t[1]), "Ty": str(t[0]), "Ttheta": str(t[2]), "degenerate": str(fid in ids[40:42])}
    monkeypatch.setattr(S, "load_split", lambda task, k: pytest.fail("base split must not be read"))
    monkeypatch.setattr(H, "load_holdout_split", lambda task, group, k: split)
    monkeypatch.setattr(D, "load_frames", lambda task, want, variant, roots, log=None: {f: frames[f] for f in want})
    monkeypatch.setattr(D, "read_label_csv", lambda path=None: rows)
    calls = {"test": 0, "ood": 0}
    real = T.predict_all

    def counting(model, data, step_fn, bs, device):
        if len(data) == 10:
            calls["test"] += 1
        if len(data) == 6:
            calls["ood"] += 1
        return real(model, data, step_fn, bs, device)
    monkeypatch.setattr(T, "predict_all", counting)
    return tmp_path, calls, split


def test_runner_holdout_records_ood_test(holdout_env):
    out, calls, split = holdout_env
    run_d0.main(smoke_args(out, holdout="story13"))
    assert calls == {"test": 2, "ood": 2}  # each once per run (2 seeds)
    f = out / "natural_period" / "TxTyTtheta" / "original" / "holdout_story13" / "smoke" / "split0_seed0_n12_lr0.01.json"
    rec = json.load(open(f))
    assert rec["sizes"] == {"train": 12, "val": 8, "test": 10, "test_ood": 6}
    assert rec["holdout"]["group"] == "story13" and rec["holdout"]["ood_sha256"] == split["ood_sha256"]
    assert "macro_R2" in rec["test_ood"] and rec["test_ood"]["subset:degenerate"]["n_frames"] == 2
    assert "_ood" not in rec["test"]
    assert not any("test" in k for k in rec["history"])
    # the hold-out records stay out of the main summary
    assert SM.load_records(str(out)) == []
    got = SM.load_records(str(out), holdout="story13")
    assert len(got) == 2 and "test_ood.macro_R2" in SM.flat_row(got[0])


def test_runner_holdout_constants_ignore_ood_frames(holdout_env, monkeypatch):
    out, calls, split = holdout_env
    a = run_d0.parse_args(smoke_args(out, holdout="story13"))
    P1 = run_d0.prepare_period(a, split, "cpu")
    frames2 = synthetic_frames([f"model{i}" for i in range(1, 47)])
    for fid in split["ood_test"]:
        frames2[fid].x = frames2[fid].x * 50
    monkeypatch.setattr(D, "load_frames", lambda task, want, variant, roots, log=None: {f: frames2[f] for f in want})
    P2 = run_d0.prepare_period(a, split, "cpu")
    assert P1["consts"] == P2["consts"]
    assert P1["ids"]["test_ood"] == split["ood_test"]


def test_default_holdout_is_none_and_path_unchanged(tmp_path):
    a = run_d0.parse_args(smoke_args(tmp_path))
    assert a.holdout == "none"
    assert run_d0.run_path(a, 0, 0.01) == os.path.join(str(tmp_path), "natural_period", "TxTyTtheta", "original",
                                                       "smoke", "split0_seed0_n12_lr0.01.json")


def test_static_runner_holdout(monkeypatch, tmp_path):
    from d0 import static as ST
    from test_d0_static import static_args, synthetic_static
    ids = [f"model{i}" for i in range(1, 36)]
    base = S.build_split_file("static_linear", {"split_index": 0, "test": ids[:6], "val": ids[6:10],
                                                "train_pool": ids[10:30]}, 0, "test")
    split = dict(base, ood_test=ids[30:], holdout={"group": "xspan1000", "rule": "xspan == 1000",
                                                    "base_split_sha256": base["sha256"], "base_sizes": base["sizes"]})
    split["sizes"] = dict(base["sizes"], ood_test=5)
    split["ood_sha256"] = H.ood_sha256(split["ood_test"])
    frames = synthetic_static(ids)
    monkeypatch.setattr(H, "load_holdout_split", lambda task, group, k: split)
    monkeypatch.setattr(ST, "load_static_frames",
                        lambda task, want, variant, roots, edge_fix=True, log=None: {f: frames[f] for f in want})
    run_d0.main(static_args(tmp_path, holdout="xspan1000"))
    f = tmp_path / "static_linear" / "static" / "original" / "holdout_xspan1000" / "smoke" / "split0_seed0_n10_lr0.001.json"
    rec = json.load(open(f))
    assert rec["sizes"]["test_ood"] == 5 and "test_ood_exclusion" in rec
    assert rec["test_ood"]["n_valid"] == sum(int(frames[x].mask.sum()) for x in split["ood_test"])
