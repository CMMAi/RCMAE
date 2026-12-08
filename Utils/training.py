"""Small training helpers shared by the training scripts.

str2bool          argparse type for boolean flags (fixes bug D: type=bool turns "False" into True)
build_optimizer   Adam over every trainable parameter of the model (fixes bug A)
make_run_dir      exclusive creation of a new output folder; never reuses an existing one
check_output_root refuse output roots inside protected data folders
"""
import argparse
import os
import uuid
from datetime import datetime
from pathlib import Path

import torch

_TRUE = {"true", "1", "yes", "y", "t"}
_FALSE = {"false", "0", "no", "n", "f"}


def str2bool(value):
    if isinstance(value, bool):
        return value
    v = str(value).strip().lower()
    if v in _TRUE:
        return True
    if v in _FALSE:
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean (true/false/1/0/yes/no), got {value!r}")


def build_optimizer(model, lr):
    """Adam over all parameters with requires_grad (encoder and prediction head alike)."""
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.Adam(params, lr=lr)


def make_run_dir(root, now=None, pid=None, max_tries=5):
    """Create a brand-new folder under `root` named <YYYY_mm_dd__HH_MM_SS>__pid<pid>.

    Uses mkdir(exist_ok=False) so an existing folder is never reused. On a name clash a short
    UUID suffix is added; after `max_tries` clashes a FileExistsError is raised and nothing is
    written. Returns (path, date_str).
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    now = now or datetime.now()
    pid = os.getpid() if pid is None else pid
    date_str = now.strftime("%Y_%m_%d__%H_%M_%S")
    base = f"{date_str}__pid{pid}"
    names = [base] + [f"{base}__{uuid.uuid4().hex[:8]}" for _ in range(max_tries - 1)]
    for name in names:
        path = root / name
        try:
            path.mkdir(exist_ok=False)
            return path, date_str
        except FileExistsError:
            continue
    raise FileExistsError(f"could not create a new run folder under {root} after {max_tries} attempts")


PROTECTED_PARTS = ("weights", "Data")


def check_output_root(root, repo_root=None):
    """Raise ValueError when `root` lies inside the repo's weights/ or Data/."""
    p = Path(root).resolve()
    if repo_root is not None:
        repo = Path(repo_root).resolve()
        for part in PROTECTED_PARTS:
            prot = repo / part
            if p == prot or prot in p.parents:
                raise ValueError(f"refusing to write outputs inside {prot}")
    return p
