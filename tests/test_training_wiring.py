"""Pretraining wiring — --masking, bool flags, exclusive run folders, end-to-end main()."""
import importlib
import json
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path

import pytest
import torch

from helpers import ROOT, make_ae
from Utils import training
from Utils.training import make_run_dir, check_output_root

train = importlib.import_module("train")


def parse(argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train.py"] + argv)
    return train.parse_args()


# ---------------------------------------------------------------- CLI

def test_masking_defaults_to_fixed_and_legacy_selectable(monkeypatch):
    assert parse([], monkeypatch).masking == "fixed"
    assert parse(["--masking", "legacy"], monkeypatch).masking == "legacy"
    with pytest.raises(SystemExit):
        parse(["--masking", "vectorised"], monkeypatch)


def test_bool_flags_parse_false(monkeypatch):
    args = parse(["--position_feature", "False", "--norm", "0"], monkeypatch)
    assert args.position_feature is False and args.norm is False
    args = parse([], monkeypatch)
    assert args.position_feature is True and args.norm is True and args.random_sample is False


def test_list_arguments_and_data_root_parse(monkeypatch):
    # bug E: type=list turned "full_2" into ['f', 'u', 'l', 'l', '_', '2']
    args = parse(["--other_datasets", "full_2", "--train_split_ratio", "0.8", "0.1", "0.1",
                  "--data_root", "/some/where"], monkeypatch)
    assert args.other_datasets == ["full_2"]
    assert args.train_split_ratio == [0.8, 0.1, 0.1]
    assert args.data_root == "/some/where"
    args = parse([], monkeypatch)
    assert args.other_datasets == [] and args.train_split_ratio == [0.7, 0.2, 0.1]
    assert args.data_root == "./Data/" and args.post_analysis is True


def test_dataset_reads_from_given_root():
    from Utils.dataset import GraphModalDataset
    ds = GraphModalDataset(root=os.path.join(ROOT, "tests", "fixtures", "legacy_data"), folder="natural_period/test", data_num=3)
    assert len(ds) == 3


# ---------------------------------------------------------------- run folders

def test_run_dir_never_reuses_existing_folder(tmp_path):
    now = datetime(2026, 9, 28, 12, 0, 0)
    clash = tmp_path / "2026_09_28__12_00_00__pid42"
    clash.mkdir()
    marker = clash / "model.pt"
    marker.write_bytes(b"precious")
    mtime = marker.stat().st_mtime_ns
    path, date_str = make_run_dir(tmp_path, now=now, pid=42)
    assert path != clash and path.parent == tmp_path and path.name.startswith(clash.name + "__")
    assert date_str == "2026_09_28__12_00_00"
    assert marker.read_bytes() == b"precious" and marker.stat().st_mtime_ns == mtime
    assert list(path.iterdir()) == []


def test_run_dir_gives_up_after_repeated_clashes(tmp_path, monkeypatch):
    now = datetime(2026, 9, 28, 12, 0, 0)
    fixed = uuid.UUID("12345678123456781234567812345678")
    monkeypatch.setattr(training.uuid, "uuid4", lambda: fixed)
    (tmp_path / "2026_09_28__12_00_00__pid7").mkdir()
    (tmp_path / "2026_09_28__12_00_00__pid7__12345678").mkdir()
    before = sorted(p.name for p in tmp_path.iterdir())
    with pytest.raises(FileExistsError):
        make_run_dir(tmp_path, now=now, pid=7)
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_same_second_different_pid_gives_two_folders(tmp_path):
    now = datetime(2026, 9, 28, 12, 0, 0)
    a, _ = make_run_dir(tmp_path, now=now, pid=1)
    b, _ = make_run_dir(tmp_path, now=now, pid=2)
    assert a != b and a.exists() and b.exists()


def test_output_root_guard(tmp_path):
    check_output_root(tmp_path, repo_root=ROOT)
    with pytest.raises(ValueError):
        check_output_root(Path(ROOT) / "weights" / "x", repo_root=ROOT)
    with pytest.raises(ValueError):
        check_output_root(Path(ROOT) / "Data", repo_root=ROOT)


# ---------------------------------------------------------------- checkpoint compatibility

def test_released_checkpoint_keys_match_both_modes():
    ckpt = os.path.join(ROOT, "weights", "M99_latent128", "model.pt")
    if not os.path.exists(ckpt):
        pytest.skip("released checkpoint not present")
    keys = set(torch.load(ckpt, map_location="cpu")["model"].keys())
    for mode in ("legacy", "fixed"):
        assert set(make_ae(mode).state_dict().keys()) == keys


# ---------------------------------------------------------------- end to end

DATA_OK = os.path.isdir(os.path.join(ROOT, "tests", "fixtures", "legacy_data", "natural_period", "test"))


def run_main(tmp_path, monkeypatch, masking, extra=()):
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    # t-SNE of graph embeddings needs > 50 frames per split (perplexity 50) and only uses the
    # encoder, not the masking path; skip it so a 24-frame run can finish. plot_reconstruction,
    # which does consume the mask, still runs.
    from Utils import visualize
    monkeypatch.setattr(visualize, "visualize_graph_embedding", lambda *a, **k: None)
    argv = ["--data_root", os.path.join(ROOT, "tests", "fixtures", "legacy_data"),
            "--dataset_name", "natural_period/test", "--data_num", "24", "--epoch_num", "1",
            "--batch_size", "8", "--gnn_hidden_dim", "16", "--latent_dim", "8", "--decoder_hidden_dim", "16",
            "--head_num", "2", "--_decoder_head_num", "2", "--mask_rate", "0.5",
            "--plot_num", "1", "--ckpt_dir", str(tmp_path), "--masking", masking, *extra]
    args = parse(argv, monkeypatch)
    train.main(args)
    return args


def _no_bool_mask_into_retrieve(monkeypatch):
    from Utils import utils
    orig = utils.retrieve_masked_y

    def guarded(y, masked_index, ptr, position_dim):
        if isinstance(masked_index, torch.Tensor):
            raise AssertionError("bool mask passed to retrieve_masked_y")
        return orig(y, masked_index, ptr, position_dim)

    monkeypatch.setattr(utils, "retrieve_masked_y", guarded)


@pytest.mark.skipif(not (DATA_OK and torch.cuda.is_available()), reason="needs bundled data and CUDA (visualize uses cuda)")
@pytest.mark.parametrize("masking", ["fixed", "legacy"])
def test_main_end_to_end(tmp_path, monkeypatch, masking):
    _no_bool_mask_into_retrieve(monkeypatch)
    from Utils import utils
    orig_select = utils.select_reconstruction
    mask_kinds = set()

    def recording(y, output, mask, ptr, position_dim):
        mask_kinds.add("bool" if isinstance(mask, torch.Tensor) else "indexes")
        return orig_select(y, output, mask, ptr, position_dim)

    monkeypatch.setattr(utils, "select_reconstruction", recording)
    args = run_main(tmp_path, monkeypatch, masking)
    # the model really runs in the requested mode
    assert mask_kinds == ({"bool"} if masking == "fixed" else {"indexes"})
    run_dir = Path(args.ckpt_dir)
    assert run_dir.parent == tmp_path / "natural_period" / "test"
    saved = json.load(open(run_dir / "training_args.json"))
    assert saved["masking"] == masking
    assert (run_dir / "model.pt").exists()
    assert list(run_dir.glob("**/*.csv")), "post-training test CSVs missing"


@pytest.mark.skipif(not DATA_OK, reason="needs bundled data")
def test_main_with_data_root_and_no_post_analysis(tmp_path, monkeypatch):
    from Utils import visualize

    def boom(*a, **k):
        raise AssertionError("post analysis should be skipped")

    monkeypatch.setattr(visualize, "plot_reconstruction", boom)
    monkeypatch.setattr(visualize, "output_and_truth_2_csv", boom)
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    args = run_main(tmp_path / "out", monkeypatch, "fixed",
                    extra=("--data_root", os.path.join(ROOT, "tests", "fixtures", "legacy_data"), "--post_analysis", "False"))
    monkeypatch.chdir(elsewhere)
    run_dir = Path(args.ckpt_dir)
    assert (run_dir / "model.pt").exists() and (run_dir / "loss.json").exists()
    assert not list(run_dir.glob("**/*.csv"))


@pytest.mark.skipif(not (DATA_OK and torch.cuda.is_available()), reason="needs bundled data and CUDA")
def test_empty_reconstruction_batch_skips_optimizer_step(tmp_path, monkeypatch):
    from Utils import utils
    orig_select = utils.select_reconstruction
    calls = {"n": 0}

    def first_train_call_empty(y, output, mask, ptr, position_dim):
        calls["n"] += 1
        if calls["n"] == 1:
            return None
        return orig_select(y, output, mask, ptr, position_dim)

    steps = {"n": 0}
    orig_step = torch.optim.Adam.step

    def counting_step(self, *a, **k):
        steps["n"] += 1
        return orig_step(self, *a, **k)

    monkeypatch.setattr(utils, "select_reconstruction", first_train_call_empty)
    monkeypatch.setattr(torch.optim.Adam, "step", counting_step)
    run_main(tmp_path, monkeypatch, "fixed")
    # 24 frames -> 16 train -> 2 batches of 8; the first one is skipped
    assert steps["n"] == 1
