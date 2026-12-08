"""Run records: one JSON per run, written atomically; environment and provenance."""
import hashlib
import json
import math
import os
import platform
import socket
import subprocess

import torch

from d0 import pools


def git_commit():
    try:
        h = subprocess.check_output(["git", "-C", str(pools.REPO), "rev-parse", "HEAD"], text=True,
                                    stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.call(["git", "-C", str(pools.REPO), "diff", "--quiet", "HEAD", "--", "d0", "run_d0.py"],
                                stderr=subprocess.DEVNULL) != 0
        return h + ("+dirty" if dirty else "")
    except Exception:
        p = pools.REPO / "SOURCE_COMMIT.txt"  # written when the code is copied to the HPC
        return p.read_text().strip() if p.exists() else "unknown"


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ids_sha256(ids):
    return hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()


def environment():
    import torch_geometric
    return {
        "git_commit": git_commit(),
        "host": socket.gethostname(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "python": platform.python_version(),
    }


def _clean(o):
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item") and getattr(o, "ndim", 1) == 0:
        return _clean(o.item())
    return o


def write_json_atomic(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(_clean(obj), f, indent=1)
    os.replace(tmp, path)
