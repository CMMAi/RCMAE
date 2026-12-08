"""15-story OOD test set: id scheme, label join, no leakage, record blocks, eval-only tool, summary,
default path unchanged. Synthetic data everywhere; the real-data checks skip without the data."""
import csv
import json
import os

import pytest
import torch
from torch_geometric.data import Data

import run_d0
from d0 import data as D
from d0 import ood15f as O15
from d0 import pools
from d0 import splits as S
from d0 import summary as SM
from d0 import trainer as T
from helpers import make_graph

from test_d0_training import smoke_args, synthetic_frames

F0, F1 = O15.SUBFOLDERS
# 6 OOD frames; model7 exists in both folders (and as a pool id) like the real collisions
OOD_KEYS = [f"{F0}/model7", f"{F0}/model3", f"{F0}/model12", f"{F1}/model7", f"{F1}/model2", f"{F1}/model40"]
VOLATILE = ("env", "wall_min")


# ---------------------------------------------------------------- id scheme
def test_id_scheme():
    assert O15.make_key(F0, "model5") == f"{F0}/model5"
    assert O15.split_key(f"{F1}/model503") == (F1, "model503")
    for bad in ("model5", f"{F0}/m5", f"other/model5", f"{F0}/model5/x", ""):
        with pytest.raises(ValueError):
            O15.split_key(bad)
    assert O15.sort_keys(OOD_KEYS) == [f"{F0}/model3", f"{F0}/model7", f"{F0}/model12",
                                       f"{F1}/model2", f"{F1}/model7", f"{F1}/model40"]


def test_paths_follow_folder_and_variant(tmp_path):
    k = f"{F1}/model7"
    assert O15.graph_path(tmp_path, "original", k) == os.path.join(str(tmp_path), "original", F1, "model7", O15.GRAPH_FILE)
    assert O15.graph_path(tmp_path, "p1b", k) == O15.graph_path(tmp_path, "original", k)
    assert O15.graph_path(tmp_path, "corrected", k) == os.path.join(str(tmp_path), "corrected", F1, "model7", O15.GRAPH_FILE)
    assert O15.sidecar_path(tmp_path, k) == os.path.join(str(tmp_path), "p1b_rebar", F1, "model7", "rebar.pt")


# ---------------------------------------------------------------- fake OOD root on disk
def periods(k):
    return [2.0 + 0.1 * k, 1.8 + 0.1 * k, 1.5 + 0.1 * k]


def write_csv(path, rows):
    cols = ["key", "id", "subfolder", "T1", "T2", "T3", "Tx", "Ty", "Ttheta", "degenerate"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def label_row(key, T, rel=0.0):
    f, m = key.split("/")
    t = [v * (1 + rel) for v in T]  # graph y = T1 >= T2 >= T3; Tx = T2, Ty = T1, Ttheta = T3
    return {"key": key, "id": m, "subfolder": f, "T1": t[0], "T2": t[1], "T3": t[2], "Tx": t[1], "Ty": t[0],
            "Ttheta": t[2], "degenerate": str(m == "model7")}


def make_root(root, keys=OOD_KEYS, noph_rel=4e-4, scale_x=1.0):
    frames = {}
    for k, key in enumerate(keys):
        f, m = key.split("/")
        gr = make_graph(6 + k % 3, 100 + k)
        x = gr.x.clone() * 10 + 0.1
        x = x * scale_x
        y = torch.zeros(x.shape[0], 12)
        y[:, :3] = torch.tensor(periods(k))
        d = os.path.join(str(root), "original", f, m)
        os.makedirs(d, exist_ok=True)
        torch.save(Data(x=x, edge_index=gr.edge_index, edge_attr=gr.edge_attr.clone() * 10 + 0.1, y=y),
                   os.path.join(d, O15.GRAPH_FILE))
        frames[key] = {"id": m, "subfolder": f}
    os.makedirs(os.path.join(str(root), "splits"), exist_ok=True)
    with open(os.path.join(str(root), O15.MANIFEST), "w", encoding="utf-8") as fh:
        json.dump({"task": O15.MANIFEST_TASK, "frames": frames}, fh)
    write_csv(os.path.join(str(root), O15.LABEL_CSV_PH), [label_row(key, periods(k)) for k, key in enumerate(keys)])
    write_csv(os.path.join(str(root), O15.LABEL_CSV),
              [label_row(key, periods(k), noph_rel) for k, key in enumerate(keys)])
    return root


@pytest.fixture
def ood_root(tmp_path, monkeypatch):
    monkeypatch.setattr(O15, "N_FRAMES", len(OOD_KEYS))
    return make_root(tmp_path / "ood")


# ---------------------------------------------------------------- label join
def test_label_join_uses_key_not_id(ood_root):
    rows = O15.read_labels(os.path.join(str(ood_root), O15.LABEL_CSV))
    assert set(rows) == set(OOD_KEYS)  # model7 twice (two folders): both rows kept
    assert rows[f"{F0}/model7"]["Ty"] != rows[f"{F1}/model7"]["Ty"]


def test_label_join_rejects_duplicates_and_mismatches(tmp_path):
    k = f"{F0}/model7"
    p = str(tmp_path / "l.csv")
    write_csv(p, [label_row(k, periods(0)), label_row(k, periods(1))])
    with pytest.raises(ValueError):
        O15.read_labels(p)
    bad = label_row(k, periods(0))
    bad["id"] = "model8"
    write_csv(p, [bad])
    with pytest.raises(ValueError):
        O15.read_labels(p)


def test_targets_report_noph_and_check_both_tables(ood_root):
    keys = O15.manifest_keys(O15.load_manifest(ood_root))
    frames = O15.load_frames(ood_root, keys, "original")
    rows = O15.read_labels(os.path.join(str(ood_root), O15.LABEL_CSV))
    rows_ph = O15.read_labels(os.path.join(str(ood_root), O15.LABEL_CSV_PH))
    tg, chk = O15.targets(frames, "TxTyTtheta", rows, rows_ph)
    for key in keys:  # reported = no-PH values, in Tx, Ty, Ttheta order
        assert torch.equal(tg[key], torch.tensor([float(rows[key][c]) for c in ("Tx", "Ty", "Ttheta")]))
    assert chk["max_rel_dev_PH_vs_graph"] < 1e-6 and 3e-4 < chk["max_rel_dev_noPH_vs_graph"] < 1e-3
    # a no-PH table 0.2 % off the graph fails the 1e-3 check; a PH table 0.04 % off fails the 1e-4 check
    off = {k: label_row(k, frames[k].y_graph.tolist(), 2e-3) for k in keys}
    with pytest.raises(ValueError):
        O15.targets(frames, "TxTyTtheta", off, rows_ph)
    with pytest.raises(ValueError):
        O15.targets(frames, "TxTyTtheta", rows, rows)


def test_prepare_rejects_pool_overlap(ood_root):
    with pytest.raises(RuntimeError):
        O15.prepare(ood_root, "original", "TxTyTtheta", None, None, [1.0, 1.0, 1.0], pool_ids=[OOD_KEYS[0]])


def test_out_of_range_counts_without_clipping(ood_root):
    keys = O15.manifest_keys(O15.load_manifest(ood_root))
    frames = O15.load_frames(ood_root, keys, "original")
    from d0 import normalization as N
    consts = N.fit_input_constants(frames[k].x for k in keys)
    r = O15.out_of_range(frames, keys, consts, "original")
    assert r["node_frac_over"] == 0  # node constants fitted on these frames (edges reuse them, may exceed)
    half = {k: v / 2 for k, v in consts.items()}
    r2 = O15.out_of_range(frames, keys, half, "original")
    assert r2["node_frac_over"] > 0 and r2["groups"]["grid_num"]["max_norm_abs"] == pytest.approx(2.0)
    x, _ = N.normalize_inputs(frames[keys[0]].x, frames[keys[0]].edge_attr, half)
    assert float(x.abs().max()) > 1.0  # the model inputs are not clipped


# ---------------------------------------------------------------- runner
@pytest.fixture
def run_env(monkeypatch, tmp_path, ood_root):
    ids = [f"model{i}" for i in range(1, 41)]
    split = S.build_split_file("natural_period", {"split_index": 0, "test": ids[:10], "val": ids[10:18],
                                                  "train_pool": ids[18:]}, 0, "test")
    frames = synthetic_frames(ids)
    rows = {}
    for fid, fr in frames.items():
        t = fr.y_graph.tolist()
        rows[fid] = {"Tx": str(t[1]), "Ty": str(t[0]), "Ttheta": str(t[2]), "degenerate": str(fid in ids[:4])}
    monkeypatch.setattr(S, "load_split", lambda task, k: split)
    monkeypatch.setattr(D, "load_frames", lambda task, want, variant, roots, log=None: {f: frames[f] for f in want})
    monkeypatch.setattr(D, "read_label_csv", lambda path=None: rows)
    seen = {"fit": [], "predict": []}
    real_fit, real_pred = T.fit, T.predict_all

    def fit(model, train_data, val_data, *a, **kw):
        seen["fit"].append(([d.yp.clone() for d in train_data], [d.yp.clone() for d in val_data]))
        return real_fit(model, train_data, val_data, *a, **kw)

    def pred(model, data, step_fn, bs, device):
        seen["predict"].append(len(data))
        return real_pred(model, data, step_fn, bs, device)
    monkeypatch.setattr(T, "fit", fit)
    monkeypatch.setattr(T, "predict_all", pred)
    return tmp_path, seen, split


def rec_path(out, seed=0):
    return out / "natural_period" / "TxTyTtheta" / "original" / "smoke" / f"split0_seed{seed}_n12_lr0.01.json"


def test_runner_ood15f_record_block_and_no_leakage(run_env, ood_root):
    out, seen, split = run_env
    run_d0.main(smoke_args(out / "on", ood15f="true", ood15f_root=str(ood_root)))
    rec = json.load(open(rec_path(out / "on")))
    assert rec["sizes"] == {"train": 12, "val": 8, "test": 10}  # main fields untouched
    m = rec["test_ood15f"]
    for k in ("R2_Tx", "R2_Ty", "R2_Ttheta", "macro_R2", "NRMSE", "overall_R2"):
        assert k in m
    assert m["n_rows"] == len(OOD_KEYS) and m["subset:degenerate"]["n_frames"] == 2
    assert m[f"subset:{F0}"]["n_frames"] == 3
    meta = rec["ood15f"]
    assert meta["n_frames"] == len(OOD_KEYS) and meta["ids_sha256"] == O15.keys_sha256(O15.sort_keys(OOD_KEYS))
    assert "input_out_of_range" in meta and "use" in meta
    assert "_ood15f" not in rec["test"] and not any("ood" in k for k in rec["history"])
    # leakage: OOD targets never reach fit (train / val), OOD set predicted exactly once per run, after fit
    ood_y = {round(v, 5) for k in range(len(OOD_KEYS)) for v in periods(k)}
    for tr, va in seen["fit"]:
        assert len(tr) == 12 and len(va) == 8
        got = {round(float(v), 5) for t in tr + va for v in t.flatten()}
        assert not got & ood_y
    assert seen["predict"].count(len(OOD_KEYS)) == 2


def test_runner_ood15f_does_not_change_training_or_main_record(run_env, ood_root):
    out, seen, split = run_env
    run_d0.main(smoke_args(out / "off"))
    run_d0.main(smoke_args(out / "on", ood15f="true", ood15f_root=str(ood_root)))
    for s in (0, 1):
        a = json.load(open(rec_path(out / "off", s)))
        b = json.load(open(rec_path(out / "on", s)))
        assert set(b) - set(a) == {"ood15f", "test_ood15f"}
        strip = lambda r: {k: v for k, v in r.items() if k not in VOLATILE + ("ood15f", "test_ood15f")}  # noqa: E731
        assert strip(a) == strip(b)
        ca = torch.load(str(rec_path(out / "off", s))[:-5] + ".pt")
        cb = torch.load(str(rec_path(out / "on", s))[:-5] + ".pt")
        assert all(torch.equal(ca["model"][k], cb["model"][k]) for k in ca["model"])


def test_runner_constants_ignore_ood15f_frames(run_env, tmp_path, monkeypatch):
    out, seen, split = run_env
    big = make_root(tmp_path / "ood_big", scale_x=50.0)
    a1 = run_d0.parse_args(smoke_args(out, ood15f="true", ood15f_root=str(tmp_path / "ood")))
    a2 = run_d0.parse_args(smoke_args(out, ood15f="true", ood15f_root=str(big)))
    P1, P2 = run_d0.prepare_period(a1, split, "cpu"), run_d0.prepare_period(a2, split, "cpu")
    assert P1["consts"] == P2["consts"] and list(P1["scales"]) == list(P2["scales"])
    assert P2["ood15f_meta"]["input_out_of_range"]["node_frac_over"] > 0.5
    assert "test_ood15f" not in P1["ids"]


def test_default_path_unchanged(run_env, monkeypatch):
    out, seen, split = run_env
    a = run_d0.parse_args(smoke_args(out))
    assert a.ood15f is False
    assert run_d0.run_path(a, 0, 0.01) == os.path.join(str(out), "natural_period", "TxTyTtheta", "original",
                                                       "smoke", "split0_seed0_n12_lr0.01.json")
    monkeypatch.setattr(O15, "prepare", lambda *a, **k: pytest.fail("OOD-15F must not be touched by default"))
    run_d0.main(smoke_args(out))
    rec = json.load(open(rec_path(out)))
    assert "ood15f" not in rec and "test_ood15f" not in rec
    assert len(OOD_KEYS) not in seen["predict"]


def test_ood15f_rejected_for_static(tmp_path):
    with pytest.raises(SystemExit):
        run_d0.parse_args(["--task", "static_linear", "--variant", "original", "--encoder", "none",
                           "--config", "x", "--ood15f", "true", "--out_root", str(tmp_path)])


# ---------------------------------------------------------------- eval-only tool + summary
def test_eval_only_matches_in_run_and_summary_lists_only_when_asked(run_env, ood_root):
    import importlib.util
    spec = importlib.util.spec_from_file_location("d0_eval_ood15f", os.path.join(run_d0.os.path.dirname(
        run_d0.__file__), "tools", "d0_eval_ood15f.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    out, seen, split = run_env
    run_d0.main(smoke_args(out / "off"))
    run_d0.main(smoke_args(out / "on", ood15f="true", ood15f_root=str(ood_root)))
    before = {s: open(rec_path(out / "off", s), "rb").read() for s in (0, 1)}
    ev.main(["--root", str(out / "off"), "--out_root", str(out / "eval"), "--ood15f_root", str(ood_root),
             "--device", "cpu"])
    for s in (0, 1):
        assert open(rec_path(out / "off", s), "rb").read() == before[s]  # records never modified
        e = json.load(open(rec_path(out / "eval", s)))
        b = json.load(open(rec_path(out / "on", s)))
        assert e["protocol"] == "D0-ood15f-eval" and e["test_ood15f"] == b["test_ood15f"]
        assert e["ood15f"] == b["ood15f"]
        assert e["id_test_check"]["ok"] and e["id_test_check"]["max_abs_metric_diff"] < 1e-9
    # summary: eval outputs are never read as main records; OOD only when asked
    assert SM.load_records(str(out / "eval")) == []
    recs_on = SM.load_records(str(out / "on"))
    assert not any("ood15f" in k for k in SM.flat_row(recs_on[0]))
    lr_sel = SM.select_lrs(recs_on)
    t_on = SM.ood15f_table(recs_on, lr_sel, SM.load_ood15f(recs_on))
    recs_off = SM.load_records(str(out / "off"))
    assert SM.load_ood15f(recs_off) == {}
    t_off = SM.ood15f_table(recs_off, SM.select_lrs(recs_off), SM.load_ood15f(recs_off, str(out / "eval")))
    assert len(t_on) == 1 and t_on == t_off and t_on[0]["n_seeds"] == 2
    assert {r["source"] for r in SM.ood15f_rows(recs_off, SM.load_ood15f(recs_off, str(out / "eval")))} == {"eval-only"}


# ---------------------------------------------------------------- real data (skipped without it)
REAL = O15.LOCAL_ROOT


@pytest.mark.skipif(not os.path.isdir(REAL), reason="OOD-15F data not available")
def test_real_manifest_labels_and_disjointness():
    keys = O15.manifest_keys(O15.load_manifest(REAL))
    assert len(keys) == 204
    folders = [O15.split_key(k)[0] for k in keys]
    assert folders.count(F0) == 98 and folders.count(F1) == 106
    models = [O15.split_key(k)[1] for k in keys]
    assert len(set(models)) < len(models)  # modelN collides between the folders
    rows = O15.read_labels(os.path.join(REAL, O15.LABEL_CSV))
    rows_ph = O15.read_labels(os.path.join(REAL, O15.LABEL_CSV_PH))
    assert set(rows) == set(rows_ph) == set(keys)
    pool = set(pools.subfolder_map("natural_period"))
    assert not set(keys) & pool
    assert set(models) & pool  # bare modelN would have collided with the pool
    for task in pools.TASKS:
        for k in range(3):
            sp = S.load_split(task, k)
            assert not set(keys) & set(sp["test"] + sp["val"] + sp["train_pool"])


@pytest.mark.skipif(not os.path.isdir(REAL), reason="OOD-15F data not available")
@pytest.mark.parametrize("variant", ["original", "corrected", "p1b"])
def test_real_frames_load_and_targets_check(variant):
    keys = O15.manifest_keys(O15.load_manifest(REAL))
    sub = [k for k in keys if O15.split_key(k)[1] == "model37"] + keys[::50]
    frames = O15.load_frames(REAL, sub, variant)
    rows = O15.read_labels(os.path.join(REAL, O15.LABEL_CSV))
    rows_ph = O15.read_labels(os.path.join(REAL, O15.LABEL_CSV_PH))
    tg, chk = O15.targets(frames, "TxTyTtheta", rows, rows_ph)
    assert chk["max_rel_dev_noPH_vs_graph"] < 1e-3 and chk["max_rel_dev_PH_vs_graph"] < 1e-4
    for k, fr in frames.items():
        assert int(fr.x[0, 2]) == 15
        if variant == "p1b":
            assert fr.side is not None
