"""Inverted-triangle static labels (--static_labels tri): switch, pools, split files, hold-out files,
variants (on the real data when present) and the 15-story static OOD sets."""
import hashlib
import importlib.util
import json
import os
from collections import Counter

import pytest
import torch

import run_d0
from d0 import holdout as H
from d0 import ood15f_static as OS15
from d0 import pools
from d0 import splits as S
from d0 import static as ST
from d0 import trainer as T
from d0 import variants as V
from test_d0_static import static_args, synthetic_static

TRI = {"static_linear": "static_linear_tri", "static_nonlinear": "static_nonlinear_tri"}
SIZES = {"static_linear_tri": (200, 100, 700), "static_nonlinear_tri": (100, 50, 296)}
TRI_ROOT = "/path/to/d0_data/static_tri"
V1_ORIGINAL = "/path/to/graphs"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# v1 split files: committed sha256 of the lists (splits/README.md); the tri work must not touch them
V1_SHA = {("static_linear", 0): "5972a59d2d91", ("static_linear", 1): "5b0114a1d716",
          ("static_linear", 2): "2002ad3a0bd5", ("static_nonlinear", 0): "79a769c9f664",
          ("static_nonlinear", 1): "0cd40984b5ac", ("static_nonlinear", 2): "afffb3ce36b3"}
has_tri_data = pytest.mark.skipif(not os.path.isdir(os.path.join(TRI_ROOT, "original")), reason="tri data not local")


# ---------------------------------------------------------------- switch
def test_static_pool_mapping_and_tasks_unchanged():
    assert list(pools.TASKS) == ["natural_period", "static_linear", "static_nonlinear"]
    for t, p in TRI.items():
        assert pools.static_pool(t) == t and pools.static_pool(t, "v1") == t
        assert pools.static_pool(t, "tri") == p and pools.base_task(p) == t
        assert pools.get_task(p).graph_file == pools.get_task(t).graph_file
        assert pools.get_task(p).sidecar_pool == pools.get_task(t).sidecar_pool  # v1 sidecars reused
        assert pools.base_task(pools.ood15f_static_pool(p)) == t
    assert pools.static_pool("natural_period", "tri") == "natural_period"
    with pytest.raises(ValueError):
        pools.static_pool("static_linear", "v2")
    with pytest.raises(KeyError):
        pools.ood15f_static_pool("static_linear")


def test_default_is_v1_and_paths_unchanged(tmp_path):
    a = run_d0.parse_args(static_args(tmp_path))
    assert a.static_labels == "v1" and a.pool == "static_linear"
    assert run_d0.run_path(a, 0, 0.001) == os.path.join(str(tmp_path), "static_linear", "static", "original", "smoke",
                                                        "split0_seed0_n10_lr0.001.json")
    b = run_d0.parse_args(static_args(tmp_path, static_labels="tri"))
    assert b.pool == "static_linear_tri"
    assert run_d0.run_path(b, 0, 0.001) == os.path.join(str(tmp_path), "static_linear", "static_tri", "original",
                                                        "smoke", "split0_seed0_n10_lr0.001.json")
    c = run_d0.parse_args(static_args(tmp_path, static_labels="tri", edge_fix="false"))
    assert "static_tri_legacyedge" in run_d0.run_path(c, 0, 0.001)
    assert ST.labels_tag("v1") == "static_15_columns" and ST.labels_tag("tri") == "static_15_columns_tri"


def test_switch_rejections(tmp_path):
    with pytest.raises(SystemExit):  # period has no static label version
        run_d0.parse_args(["--task", "natural_period", "--variant", "original", "--encoder", "none", "--config", "x",
                           "--static_labels", "tri", "--out_root", str(tmp_path)])
    with pytest.raises(SystemExit):  # v1 static has no 15-story set
        run_d0.parse_args(static_args(tmp_path, ood15f="true"))
    a = run_d0.parse_args(static_args(tmp_path, static_labels="tri", ood15f="true"))
    assert a.ood15f and a.pool == "static_linear_tri"


# ---------------------------------------------------------------- runner (synthetic frames)
@pytest.fixture
def tri_env(monkeypatch):
    ids = [f"model{i}" for i in range(1, 31)]
    ood_ids = [f"model{i}" for i in range(1, 8)]  # same names as pool frames, different frames
    split = S.build_split_file("static_linear_tri", {"split_index": 0, "test": ids[:6], "val": ids[6:10],
                                                     "train_pool": ids[10:]}, 0, "test")
    frames = synthetic_static(ids)
    ood = synthetic_static(ood_ids, seed=9)
    for fr in ood.values():  # larger loads and inputs than any training frame
        fr.load *= 3
        fr.x[:, 3:6] *= 2
    seen = {"split": [], "pools": []}

    def load_split(task, k):
        seen["split"].append(task)
        return split

    def load_frames(task, want, variant, roots, edge_fix=True, log=None):
        seen["pools"].append((task, tuple(want)))
        src = ood if task.endswith("_ood15f") else frames
        return {f: src[f] for f in want}
    monkeypatch.setattr(S, "load_split", load_split)
    monkeypatch.setattr(ST, "load_static_frames", load_frames)
    monkeypatch.setattr(OS15, "load_ids", lambda p: list(ood_ids))
    monkeypatch.setattr(OS15, "check_disjoint", lambda p, o: True)
    monkeypatch.setattr(OS15, "file_sha256", lambda p: "0" * 64)
    calls = {"n": []}
    real = T.predict_all

    def counting(model, data, step_fn, bs, device):
        calls["n"].append(len(data))
        return real(model, data, step_fn, bs, device)
    monkeypatch.setattr(T, "predict_all", counting)
    return split, frames, ood, seen, calls


def rec_path(out, kind="static_tri"):
    return out / "static_linear" / kind / "original" / "smoke" / "split0_seed0_n10_lr0.001.json"


def test_runner_tri_reads_tri_pool_and_tags_record(tri_env, tmp_path):
    split, frames, ood, seen, calls = tri_env
    run_d0.main(static_args(tmp_path, static_labels="tri"))
    rec = json.load(open(rec_path(tmp_path)))
    assert seen["split"] == ["static_linear_tri"] and {p for p, _ in seen["pools"]} == {"static_linear_tri"}
    assert rec["static_labels"] == "tri" and rec["pool"] == "static_linear_tri"
    assert rec["labels"] == "static_15_columns_tri" and rec["task"] == "static_linear"
    assert "ood15f" not in rec and "test_ood15f" not in rec
    tr = split["train_pool"][:10]
    assert rec["load_scale_kgf"] == max(float(frames[f].load.abs().max()) for f in tr)


def test_runner_v1_record_has_no_tri_fields(tri_env, tmp_path):
    run_d0.main(static_args(tmp_path))
    rec = json.load(open(rec_path(tmp_path, "static")))
    assert rec["labels"] == "static_15_columns" and "static_labels" not in rec and "pool" not in rec


def test_runner_tri_ood15f_eval_only(tri_env, tmp_path):
    split, frames, ood, seen, calls = tri_env
    run_d0.main(static_args(tmp_path, static_labels="tri", ood15f="true"))
    rec = json.load(open(rec_path(tmp_path)))
    run_d0.main(static_args(tmp_path / "plain", static_labels="tri"))
    plain = json.load(open(rec_path(tmp_path / "plain")))
    # training, selection, constants and the in-distribution test are unchanged by the OOD set
    for k in ("history", "best_epoch", "val", "test", "normalization", "load_scale_kgf"):
        assert rec[k] == plain[k], k
    assert ("static_linear_tri_ood15f", tuple(ood)) in seen["pools"]
    m = rec["ood15f"]
    assert m["pool"] == "static_linear_tri_ood15f" and m["n_frames"] == len(ood)
    assert m["input_out_of_range"]["load_max_over_load_scale"] > 1  # loads beyond the training scale, not clipped
    assert rec["test_ood15f"]["n_valid"] == sum(int(ood[f].mask.sum()) for f in ood)
    assert calls["n"].count(len(ood)) >= 1


def test_eval_only_tool_matches_in_run(tri_env, tmp_path):
    split, frames, ood, seen, calls = tri_env
    root = tmp_path / "res"
    run_d0.main(static_args(root, static_labels="tri", ood15f="true"))
    rec = json.load(open(rec_path(root)))
    spec = importlib.util.spec_from_file_location("ev", os.path.join(REPO, "tools", "d0_eval_ood15f_static.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    out = tmp_path / "ev"
    ev.main(["--root", str(root), "--out_root", str(out), "--device", "cpu"])
    got = json.load(open(out / os.path.relpath(rec_path(root), root)))
    assert got["protocol"] == "D0-ood15f-static-eval" and got["pool"] == "static_linear_tri"
    assert got["id_test_check"]["ok"]
    for k in ("macro_R2", "overall_R2", "n_valid"):
        assert abs(got["test_ood15f"][k] - rec["test_ood15f"][k]) < 1e-6


# ---------------------------------------------------------------- committed split files
@pytest.mark.parametrize("pool", list(SIZES))
def test_tri_split_files(pool):
    man = pools.load_pool_manifest(pool)
    ids = set(man["frames"])
    tp = pools.get_task(pool)
    assert len(ids) == tp.pool_size
    tests = []
    st = {f: r["st"] for f, r in man["frames"].items()}
    mix = Counter(st.values())
    for k in range(3):
        d = S.load_split(pool, k)
        assert (len(d["test"]), len(d["val"]), len(d["train_pool"])) == SIZES[pool]
        assert set(d["test"]) | set(d["val"]) | set(d["train_pool"]) == ids
        assert d["rng_seed"] == 20260929 and d["stratify_by"] == ["st"] and d["task"] == pool
        tests.append(set(d["test"]))
        n = len(d["test"])
        tm = Counter(st[f] for f in d["test"])
        for s_ in mix:
            assert abs(tm[s_] / n - mix[s_] / len(ids)) < 0.02
    assert not (tests[0] & tests[1] or tests[0] & tests[2] or tests[1] & tests[2])
    # regenerated with the same rule and seed -> the same lists
    regen = S.make_splits(list(ids), st, tp.test_size, tp.val_size, n_splits=3, seed=20260929)
    for k in range(3):
        d = S.load_split(pool, k)
        assert [regen[k][x] for x in ("test", "val", "train_pool")] == [d["test"], d["val"], d["train_pool"]]


def test_v1_split_files_untouched_and_linear_lists_equal():
    for (task, k), h in V1_SHA.items():
        assert S.load_split(task, k)["sha256"].startswith(h)
    for k in range(3):  # same 1000 frames, same strata, same seed -> same lists
        assert S.load_split("static_linear_tri", k)["sha256"] == S.load_split("static_linear", k)["sha256"]
    v1 = set(pools.load_pool_manifest("static_nonlinear")["frames"])
    tri = set(pools.load_pool_manifest("static_nonlinear_tri")["frames"])
    assert tri < v1 and len(tri) == 446


@pytest.mark.parametrize("pool", list(SIZES))
@pytest.mark.parametrize("group", list(H.GROUPS))
def test_tri_holdout_files(pool, group):
    geo = H.load_geometry(pool)
    for k in range(3):
        d = H.load_holdout_split(pool, group, k)
        base = S.load_split(pool, k)
        assert d["holdout"]["base_split_sha256"] == base["sha256"]
        assert set(d["ood_test"]) == set(H.held_out_ids(geo, group))
        exp = H.make_holdout_split(base, geo, group)
        assert [exp[x] for x in ("test", "val", "train_pool", "ood_test")] == \
            [d["test"], d["val"], d["train_pool"], d["ood_test"]]


def test_tri_geometry_equals_v1_geometry():
    for t, p in TRI.items():
        v1, tri = H.load_geometry(t), H.load_geometry(p)
        assert all(tri[f] == v1[f] for f in tri)


# ---------------------------------------------------------------- OOD manifests
@pytest.mark.parametrize("pool", list(TRI))
def test_ood15f_manifest(pool):
    tri = TRI[pool]
    ood = pools.ood15f_static_pool(tri)
    ids = OS15.load_ids(ood)
    assert len(ids) == pools.get_task(ood).pool_size > 0
    assert OS15.check_disjoint(tri, ood)
    assert all(k.startswith(pools.get_task(ood).subfolders[0] + "/") for k in OS15.keys_of(ood, ids))


# ---------------------------------------------------------------- real data (local tri build)
def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@has_tri_data
@pytest.mark.parametrize("pool", list(SIZES))
def test_variants_on_real_frames(pool):
    task = pools.base_task(pool)
    man = pools.load_pool_manifest(pool)
    subs = pools.subfolder_map(pool, man)
    v1subs = pools.subfolder_map(task)
    roots = {"original": os.path.join(TRI_ROOT, "original"), "corrected": os.path.join(TRI_ROOT, "corrected"),
             "rebar": os.path.join(TRI_ROOT, "p1b_rebar")}
    for fid in pools.sort_ids(man["frames"])[:: max(1, len(man["frames"]) // 5)]:
        o = torch.load(pools.graph_path(pool, fid, roots["original"], subs), weights_only=False)
        c = torch.load(pools.graph_path(pool, fid, roots["corrected"], subs), weights_only=False)
        if os.path.isdir(V1_ORIGINAL):
            o1 = torch.load(pools.graph_path(task, fid, V1_ORIGINAL, v1subs), weights_only=False)
            assert torch.equal(o.x, o1.x) and torch.equal(o.edge_attr, o1.edge_attr)
            assert torch.equal(o.edge_index, o1.edge_index)
        assert torch.equal(o.y, c.y) and float(o.x_load) == float(c.x_load) and float(o.y_load) == float(c.y_load)
        assert torch.equal(o.edge_index, c.edge_index)
        assert man["frames"][fid]["sha256_original"] == sha(pools.graph_path(pool, fid, roots["original"], subs))
        for v in V.VARIANTS:
            fr = ST.load_static_frame(pool, fid, v, roots, subs)
            assert fr.y.shape[1] == 15 and fr.mask.shape == fr.y.shape
            if v == "p1b":
                assert fr.side is not None


@has_tri_data
@pytest.mark.parametrize("pool", list(TRI))
def test_ood15f_real_frames_load(pool):
    ood = pools.ood15f_static_pool(TRI[pool])
    roots = {"original": os.path.join(TRI_ROOT, "original"), "corrected": os.path.join(TRI_ROOT, "corrected"),
             "rebar": os.path.join(TRI_ROOT, "p1b_rebar")}
    ids = OS15.load_ids(ood)[:3]
    for v in V.VARIANTS:
        fr = ST.load_static_frames(ood, ids, v, roots)
        for f in ids:
            assert int(fr[f].x[0, 2]) == 15 and fr[f].y.shape[1] == 15


# ---------------------------------------------------------------- job lists and packaging
def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, "tools", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def body(path):
    with open(path, encoding="utf-8") as f:
        return [ln.rstrip("\n") for ln in f if ln.strip() and not ln.startswith("#")]


def test_joblist_default_unchanged_and_tri_lists():
    jl = load_tool("d0_make_joblist")
    enc = "$R/RCMAE_bugfix/results/pretrain_fix/M70/full/*"
    v1 = jl.lines_for("static_linear", ["original"], [("scratch", "none"), ("fix_M70", enc)], "TxTyTtheta", [0], [50],
                      [0.0003, 0.001, 0.003], [0, 1, 2, 3, 4], lr_per_line=True)
    assert v1 == body(os.path.join(REPO, "jobs", "d0_lists", "linear_lr_search_original.txt"))
    for t in ("linear", "nonlinear"):
        for v in ("original", "corrected", "p1b"):
            p = os.path.join(REPO, "jobs", "d0_lists", f"{t}_lr_search_{v}_tri.txt")
            old = body(os.path.join(REPO, "jobs", "d0_lists", f"{t}_lr_search_{v}.txt"))
            new = body(p)
            assert new == [ln + "  --static_labels tri" for ln in old]
            head = open(p, encoding="utf-8").read()
            assert "D0_DATA=/path/to/datasets/d0_downstream_static_tri," in head
            for ln in new:  # the job script's read: 9 fields + extra flags; run_d0 accepts them
                f = ln.split()
                assert len(f) == 11 and f[0] == f"static_{t}" and f[1] == v
                a = run_d0.parse_args(["--task", f[0], "--variant", f[1], "--config", f[2], "--encoder", "none",
                                       "--labels", f[4], "--split", f[5], "--n_train", f[6], "--lrs", f[7]] + f[9:])
                assert a.pool == f"static_{t}_tri"
                assert int(f[6]) <= len(S.load_split(a.pool, 0)["train_pool"])


def test_package_entries_tri_and_default():
    pk = load_tool("d0_package_data")

    class A:
        graph_root, corrected_root, rebar_root, label_root = "G", "C", "R", "L"
    a = A()
    a.pools = None
    dflt = pk.entries(a)
    assert {e[2].split("/")[1] for e in dflt if e[0] == "original"} == \
        {s for t in pools.TASKS for s in pools.get_task(t).subfolders}
    a.pools = list(pools.TRI_TASKS) + list(pools.OOD15F_STATIC)
    tri = pk.entries(a)
    subs = {e[2].split("/")[1] for e in tri if e[0] == "original"}
    assert subs == {"full_static_1_tri", "full_ph_2_static_tri", "ood15F_static_linear_tri",
                    "ood15F_static_nonlinear_tri"}
    n = sum(pools.get_task(p).pool_size for p in a.pools)
    assert sum(e[0] == "corrected" for e in tri) == n == 1000 + 446 + 200 + 150
    sides = {e[2].split("/")[1] for e in tri if e[0] == "p1b_rebar"}
    assert sides == {"full_static_1", "full_ph_2_static", "ood15F_static_linear_tri", "ood15F_static_nonlinear_tri"}
    assert all(e[3] for e in tri if e[0] in ("original", "corrected", "p1b_rebar"))  # every file sha-checked
    assert not any(e[0] == "period_labels" for e in tri)


def test_retry_ids_sort_after_their_base():
    assert pools.sort_ids(["model10", "model2_retry1", "model2", "model1"]) == ["model1", "model2", "model2_retry1",
                                                                              "model10"]
    assert pools.frame_key("model7") == (7, 0) and pools.frame_key("model7_retry3") == (7, 3)
    for bad in ("model7_retry", "model_retry1", "x7", "model7_retryA"):
        with pytest.raises(ValueError):
            pools.frame_key(bad)
    with pytest.raises(ValueError):
        pools.id_number("model7_retry1")  # strict modelN check unchanged
