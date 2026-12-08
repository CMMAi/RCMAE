"""jobs/fix_P1b.sh: the python command line parses with train.parse_args and gives the intended
P1b run with the fixed masking (common arguments as jobs/pretrain_fix_masking_sweep.sh)."""
import sys
from pathlib import Path

from helpers import ROOT

DATA = "/path/to/datasets/graph_representation"
REBAR = "/path/to/datasets/graph_representation_p1b_rebar"


def job_argv(name, subs):
    text = Path(ROOT, "jobs", name).read_text()
    start = text.index("python train.py")
    cmd = text[start: text.index("\n", text.index("--ckpt_dir", start))]
    argv = cmd.replace(chr(92), " ").split()[2:]  # drop the line-continuation backslashes
    for k, v in subs.items():
        argv = [a.replace(k, v) for a in argv]
    return text, argv


def parse(argv, monkeypatch):
    import train
    monkeypatch.setattr(sys, "argv", ["train.py"] + argv)
    return train.parse_args()


def test_fix_p1b_job_parses(monkeypatch):
    text, argv = job_argv("fix_P1b.sh", {"$DATA": "/share/data", "$OUT": "results/pretrain_fix_p1b",
                                         "$REBAR": "/share/rebar"})
    a = parse(argv, monkeypatch)
    # Slurm header and environment
    for line in ['--job-name="fix_P1b"', "--partition=v100-32g", "--ntasks=4", "--gres=gpu:1",
                 "--time=1-00:00", "conda activate myenv3.10", "export PYTHONDONTWRITEBYTECODE=1",
                 "source jobs/mem_monitor.sh", "stop_mem_monitor", "SOURCE_COMMIT.txt",
                 f"DATA={DATA}\n", f"REBAR={REBAR}\n", "OUT=results/pretrain_fix_p1b\n"]:
        assert line in text, line
    assert "start_mem_monitor $OUT/" in text and "git rev-parse" not in text
    assert "#SBATCH --array" not in text
    # the P1b-specific arguments
    assert a.masking == "fixed" and a.mask_rate == 0.7
    assert a.latent_dim == 128 and a.gnn_hidden_dim == 96 and a.decoder_hidden_dim == 96
    assert a.drop_capacity_features is True and a.add_rebar_features is True
    assert a.rebar_root == "/share/rebar" and a.data_root == "/share/data"
    assert Path(a.ckpt_dir) == Path("results/pretrain_fix_p1b")
    assert a.post_analysis is True


def test_fix_p1b_common_args_match_sweep(monkeypatch):
    """Every argument other than the P1b / mask-rate / output ones equals the masking sweep's."""
    _, p1b = job_argv("fix_P1b.sh", {"$DATA": "/d", "$OUT": "/o", "$REBAR": "/r"})
    _, sweep = job_argv("pretrain_fix_masking_sweep.sh",
                        {"$DATA": "/d", "$RATE": "0.7", "results/pretrain_fix/$TAG": "/o"})
    a, b = vars(parse(p1b, monkeypatch)), vars(parse(sweep, monkeypatch))
    differ = {k for k in a if a[k] != b[k]}
    assert differ == {"drop_capacity_features", "add_rebar_features", "rebar_root"}
