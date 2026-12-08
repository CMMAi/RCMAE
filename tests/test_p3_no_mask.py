"""P3: plain graph autoencoder baseline = fixed code with --mask_rate 0.0 (no masking; the fixed path
reconstructs every node from the unmasked input). Tiny end-to-end runs of train.main on the bundled
frames (training only, and with the post analysis) and the command line of jobs/fixC_P3.sh."""
import json
import math
import os
import re
import sys
from pathlib import Path

import pytest
import torch

from helpers import ROOT

CORRECTED = "/path/to/datasets/graph_representation_corrected"

TINY = ["--data_root", os.path.join(ROOT, "tests", "fixtures", "legacy_data", "natural_period"), "--dataset_name", "test",
        "--data_num", "6", "--epoch_num", "2", "--batch_size", "2", "--mask_rate", "0.0",
        "--latent_dim", "8", "--gnn_hidden_dim", "8", "--decoder_hidden_dim", "8", "--masking", "fixed"]


def parse(argv, monkeypatch):
    import train
    monkeypatch.setattr(sys, "argv", ["train.py"] + argv)
    return train.parse_args()


def run_tiny(tmp_path, monkeypatch, post):
    import train
    from Utils import utils
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    calls = []
    orig = utils.select_reconstruction

    def recording(y, output, mask, ptr, position_dim):
        res = orig(y, output, mask, ptr, position_dim)
        # every node is reconstructed, never a skipped batch
        assert isinstance(mask, torch.Tensor) and mask.dtype == torch.bool and bool(mask.all())
        assert res is not None and res[1].shape[0] == y.shape[0]
        calls.append(position_dim)
        return res

    monkeypatch.setattr(utils, "select_reconstruction", recording)
    a = parse(TINY + ["--ckpt_dir", str(tmp_path / "Results"), "--post_analysis", str(post)], monkeypatch)
    train.main(a)
    run = Path(list((tmp_path / "Results" / "test").iterdir())[0])
    return run, calls


@pytest.mark.skipif(not torch.cuda.is_available(), reason="train.main queries the GPU name")
def test_p3_tiny_run_training_only(tmp_path, monkeypatch):
    run, calls = run_tiny(tmp_path, monkeypatch, False)
    assert calls  # train / valid / test batches all went through the loss
    loss = json.loads((run / "loss.json").read_text())
    assert len(loss) == 3 and all(len(r) == 2 for r in loss)
    assert all(math.isfinite(v) and v > 0 for r in loss for v in r)
    log = (run / "record.log").read_text()
    skipped = [int(s) for s in re.findall(r"skipped batches \(no node to reconstruct\): (\d+)", log)]
    assert skipped == [0, 0]
    for name in ("b", "d", "fc"):
        vals = re.findall(rf"Tarining MSE of {name}: ([^,\s]+), Validation MSE of {name}: ([^,\s]+), "
                          rf"Test MSE of {name}: ([^,\s]+)", log)
        assert len(vals) == 2 and all(math.isfinite(float(v)) for row in vals for v in row)
    assert "Trained model saved" in log and (run / "model.pt").exists()
    feat = (run / "feature_MSE.txt").read_text().splitlines()
    assert len(feat) == 73
    # utils.normalized_MSE divides by max |y|: a target column that is all zero gives 0/0 = nan.
    # Pre-existing and independent of the mask rate (same with --mask_rate 0.7); in the bundled
    # frames only momE of the z_n / z_p faces (node columns 59, 70 = target columns 53, 64) is all zero.
    nan_feats = {i for i, line in enumerate(feat) if "nan" in line}
    from Utils.dataset import GraphModalDataset
    ds = GraphModalDataset(root=os.path.join(ROOT, "tests", "fixtures", "legacy_data", "natural_period"), folder="test", data_num=6)
    zero_cols = {c - 6 for c in range(6, 73) if all(bool((g.x[:, c] == 0).all()) for g in ds)}
    assert nan_feats <= zero_cols
    targs = json.loads((run / "training_args.json").read_text())
    assert targs["mask_rate"] == 0.0 and targs["masking"] == "fixed"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="post analysis runs on cuda")
def test_p3_tiny_run_with_post_analysis(tmp_path, monkeypatch):
    """Post analysis with mask_rate 0: test CSVs and plot_reconstruction (all nodes 'masked').
    t-SNE needs > 50 frames per split and only uses the encoder, so it is skipped."""
    from Utils import visualize
    monkeypatch.setattr(visualize, "visualize_graph_embedding", lambda *a, **k: None)
    run, _ = run_tiny(tmp_path, monkeypatch, True)
    assert list(run.glob("output_and_truth*.csv"))
    assert (run / "loss_curve.png").exists() or list(run.glob("*.png"))
    for split in ("train", "valid", "test"):
        assert (run / split / "structure_0" / "original_structure.png").exists()


# ---------------------------------------------------------------- job script
def job_argv(name, subs):
    text = Path(ROOT, "jobs", name).read_text()
    start = text.index("python train.py")
    cmd = text[start: text.index("\n", text.index("--ckpt_dir", start))]
    argv = cmd.replace(chr(92), " ").split()[2:]  # drop the line-continuation backslashes
    for k, v in subs.items():
        argv = [a.replace(k, v) for a in argv]
    return text, argv


def test_fixc_p3_job_parses(monkeypatch):
    text, argv = job_argv("fixC_P3.sh", {"$DATA": "/share/data", "$OUT": "results/pretrain_fix_corr/P3"})
    a = parse(argv, monkeypatch)
    for line in ['--job-name="fixC_P3"', "--partition=v100-32g", "--ntasks=4", "--gres=gpu:1",
                 "--time=1-00:00", "conda activate myenv3.10", "export PYTHONDONTWRITEBYTECODE=1",
                 "source jobs/mem_monitor.sh", "stop_mem_monitor", "SOURCE_COMMIT.txt",
                 f"DATA={CORRECTED}", "OUT=results/pretrain_fix_corr/P3\n"]:
        assert line in text, line
    assert "start_mem_monitor $OUT/" in text and "git rev-parse" not in text
    assert "#SBATCH --array" not in text and "SLURM_ARRAY_TASK_ID" not in text
    assert a.masking == "fixed" and a.mask_rate == 0.0
    assert a.latent_dim == 128 and a.gnn_hidden_dim == 96 and a.decoder_hidden_dim == 96
    assert a.data_root == "/share/data" and Path(a.ckpt_dir) == Path("results/pretrain_fix_corr/P3")
    assert a.drop_capacity_features is False and a.add_rebar_features is False


def test_fixc_p3_common_args_match_corrected_sweep(monkeypatch):
    """Everything except the mask rate equals the corrected-graph masking sweep."""
    _, p3 = job_argv("fixC_P3.sh", {"$DATA": "/d", "$OUT": "/o"})
    _, sweep = job_argv("pretrain_fix_masking_sweep_corrected.sh",
                        {"$DATA": "/d", "$RATE": "0.7", "results/pretrain_fix_corr/$TAG": "/o"})
    a, b = vars(parse(p3, monkeypatch)), vars(parse(sweep, monkeypatch))
    assert {k for k in a if a[k] != b[k]} == {"mask_rate"}
