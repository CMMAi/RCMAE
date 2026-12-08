"""P4 OOD hold-out for pretraining: geometry of a frame, the drop, train.py wiring, job scripts."""
import glob
import json
import os
import re
import sys
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Data

from helpers import ROOT
from Utils import holdout as H

BUNDLED = os.path.join(ROOT, "tests", "fixtures", "legacy_data", "natural_period")
E2K_ROOT = "/path/to/graphs"  # local copy of the 50,000 pretraining frames (with e2k)
CORRECTED = "/path/to/datasets/graph_representation_corrected"


def fake_graph(st=12, bx=3, by=4, xspan=800.0, yspan=600.0, n=6, grid=True):
    x = torch.zeros(n, 73)
    x[:, 0], x[:, 1], x[:, 2] = bx, by, st
    x[0, 10] = xspan
    x[1, 21] = xspan
    x[2, 32] = yspan
    x[3, 43] = yspan
    x[4, 65] = 450.0  # column (z) length must not matter
    g = Data(x=x)
    if grid:
        g.grid_num = torch.tensor([bx, by, st])
    return g


def test_columns_follow_feature_layout():
    assert H.X_LENGTH_COLS == (10, 21) and H.Y_LENGTH_COLS == (32, 43)


def test_frame_geometry_synthetic():
    assert H.frame_geometry(fake_graph()) == {"st": 12, "bx": 3, "by": 4, "xspan": 800, "yspan": 600}
    g = fake_graph()
    g.x[5, 10] = 1000.0
    with pytest.raises(ValueError):
        H.frame_geometry(g)
    g = fake_graph()
    g.grid_num = torch.tensor([3, 4, 13])
    with pytest.raises(ValueError):
        H.frame_geometry(g)


def test_group_rules_and_drop():
    gs = [fake_graph(st=13), fake_graph(bx=5), fake_graph(xspan=1000.0), fake_graph(yspan=1000.0, by=5)]
    assert H.drop_held_out(gs, "none") == (gs, 0) and H.drop_held_out(gs, "none")[0] is gs
    kept, n = H.drop_held_out(gs, "story13")
    assert n == 1 and kept == gs[1:]
    kept, n = H.drop_held_out(gs, "xbay5")
    assert n == 1 and kept == [gs[0], gs[2], gs[3]]
    kept, n = H.drop_held_out(gs, "xspan1000")  # a Y span of 1000 is not held out
    assert n == 1 and kept == [gs[0], gs[1], gs[3]]
    with pytest.raises(KeyError):
        H.drop_held_out(gs, "story12")


def test_frame_geometry_on_bundled_frames():
    files = sorted(glob.glob(os.path.join(BUNDLED, "*", "*", "structure_graph_NodeAsNode.pt")))
    assert len(files) >= 100
    seen = {"st": set(), "bx": set(), "xspan": set()}
    for f in files:
        g = torch.load(f, weights_only=False)
        geo = H.frame_geometry(g)
        assert 11 <= geo["st"] <= 14 and 2 <= geo["bx"] <= 5 and 2 <= geo["by"] <= 5
        assert geo["xspan"] in (600, 800, 1000) and geo["yspan"] in (600, 800, 1000)
        # node grid indices cover exactly the bay / story counts
        assert int(g.x[:, 3].max()) == geo["bx"] and int(g.x[:, 4].max()) == geo["by"]
        assert int(g.x[:, 5].max()) == geo["st"] + 1  # floor index 1 = base
        for k in seen:
            seen[k].add(geo[k])
    assert seen["st"] == {11, 12, 13, 14} and seen["bx"] == {2, 3, 4, 5} and seen["xspan"] == {600, 800, 1000}


def _e2k_geometry(path):
    t = open(path, encoding="utf-8", errors="replace").read()
    st = len(re.findall(r'STORY "\d+F"\s+HEIGHT', t))  # 1F is the base (ELEV 0)
    xc = [float(c) for c in re.findall(r'DIR "X"\s+COORD (\S+)', t)]
    dx = {round(b - a, 3) for a, b in zip(xc, xc[1:])}
    assert len(dx) == 1
    return st, len(xc) - 1, int(dx.pop())


@pytest.mark.skipif(not os.path.isdir(E2K_ROOT), reason="local pretraining frames with e2k not available")
def test_frame_geometry_matches_e2k_on_sampled_pretraining_frames():
    for sub in ("full", "full_2"):
        models = sorted(os.listdir(os.path.join(E2K_ROOT, sub)))
        for m in models[:: len(models) // 20]:
            d = os.path.join(E2K_ROOT, sub, m)
            geo = H.frame_geometry(torch.load(os.path.join(d, "structure_graph_NodeAsNode.pt"), weights_only=False))
            assert (geo["st"], geo["bx"], geo["xspan"]) == _e2k_geometry(os.path.join(d, "etabs_model.e2k")), d


# ---------------------------------------------------------------- train.py
def parse(argv, monkeypatch):
    import train
    monkeypatch.setattr(sys, "argv", ["train.py"] + argv)
    return train.parse_args()


TINY = ["--data_root", BUNDLED, "--dataset_name", "test", "--data_num", "40", "--epoch_num", "1",
        "--batch_size", "4", "--mask_rate", "0.7", "--latent_dim", "8", "--gnn_hidden_dim", "8",
        "--decoder_hidden_dim", "8", "--masking", "fixed", "--post_analysis", "False"]


def test_holdout_default_is_none(monkeypatch):
    assert parse([], monkeypatch).holdout == "none"
    with pytest.raises(SystemExit):
        parse(["--holdout", "story12"], monkeypatch)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="train.main queries the GPU name")
@pytest.mark.parametrize("group", ["none", "story13", "xspan1000"])
def test_train_drops_held_out_frames(group, tmp_path, monkeypatch):
    import train
    from Utils.dataset import GraphModalDataset
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    ds = GraphModalDataset(root=BUNDLED, folder="test", data_num=40)
    held = {g.path for g in ds if group != "none" and H.is_held_out(H.frame_geometry(g), group)}
    seen = []
    from Utils import normalization
    orig = normalization.normalize_graphs_in_place

    def spy(graphs):
        seen.extend(g.path for g in graphs)  # what the norm constants and the split see
        return orig(graphs)
    monkeypatch.setattr(normalization, "normalize_graphs_in_place", spy)
    a = parse(TINY + ["--holdout", group, "--ckpt_dir", str(tmp_path / "Results")], monkeypatch)
    train.main(a)
    run = Path(list((tmp_path / "Results" / "test").iterdir())[0])
    assert len(seen) == len(ds) - len(held) and not (set(seen) & held)
    targs = json.loads((run / "training_args.json").read_text())
    assert targs["holdout"] == group
    if group == "none":
        assert not (run / "holdout.json").exists()
    else:
        assert held, "bundled test frames should contain held-out frames"
        info = json.loads((run / "holdout.json").read_text())
        assert info == {"group": group, "rule": "{} == {}".format(*H.GROUPS[group]), "n_loaded": len(ds),
                        "n_removed": len(held), "n_kept": len(ds) - len(held)}
        test_paths = json.loads((run / "test_data_path.json").read_text())
        assert not (set(test_paths) & held)


# ---------------------------------------------------------------- job scripts
def job_argv(name, subs):
    text = Path(ROOT, "jobs", name).read_text()
    start = text.index("python train.py")
    cmd = text[start: text.index("\n", text.index("--ckpt_dir", start))]
    argv = cmd.replace(chr(92), " ").split()[2:]
    for k, v in subs.items():
        argv = [a.replace(k, v) for a in argv]
    return text, argv


@pytest.mark.parametrize("letter,group", [("a", "story13"), ("b", "xbay5"), ("c", "xspan1000")])
def test_fixc_p4_jobs(letter, group, monkeypatch):
    name = f"fixC_P4{letter}.sh"
    text, argv = job_argv(name, {"$DATA": "/d", "$OUT": "/o", "$HOLDOUT": group, "$MASK_RATE": "0.7"})
    for line in [f'--job-name="fixC_P4{letter}"', "--partition=v100-32g", "--ntasks=4", "--gres=gpu:1",
                 "--time=1-00:00", "conda activate myenv3.10", "export PYTHONDONTWRITEBYTECODE=1",
                 "source jobs/mem_monitor.sh", "stop_mem_monitor", "SOURCE_COMMIT.txt",
                 f"DATA={CORRECTED}", f"OUT=results/pretrain_fix_corr/P4{letter}\n", f"HOLDOUT={group}\n",
                 "MASK_RATE=${MASK_RATE:-0.7}", "m*"]:
        assert line in text, line
    assert "#SBATCH --array" not in text and "git rev-parse" not in text
    a = parse(argv, monkeypatch)
    assert a.holdout == group and a.masking == "fixed" and a.mask_rate == 0.7
    _, sweep = job_argv("pretrain_fix_masking_sweep_corrected.sh",
                        {"$DATA": "/d", "$RATE": "0.7", "results/pretrain_fix_corr/$TAG": "/o"})
    va, vb = vars(a), vars(parse(sweep, monkeypatch))
    assert {k for k in va if va[k] != vb[k]} == {"holdout"}
