"""15-story out-of-distribution test sets for the static tasks, inverted-triangle labels (evaluation only).

Pretraining and every downstream pool hold 11-14 story frames. With --static_labels tri each static
task has one 15-story set, analysed with exactly the same settings as its pool:
  static_linear_tri    -> static_linear_tri_ood15f     (ood15F_static_linear_tri, 200 frames)
  static_nonlinear_tri -> static_nonlinear_tri_ood15f  (ood15F_static_nonlinear_tri, the valid pushover
                                                         frames, same validity rule as the pool)
The sets are NEVER used for training, validation, lr selection or model selection: run_d0.py
(--ood15f true) evaluates the already selected model on them once, after the in-distribution test,
and tools/d0_eval_ood15f_static.py does the same from a saved checkpoint.

Data: the same roots as the run (the tri package), layout of a pool (d0/pools.py), manifest
splits/<ood pool>/pool.json (written by tools/d0_scan_pools.py). Frame ids inside the set are the raw
folder names modelN; they repeat the pool's names but are different (15-story) frames from another
folder, so the set is loaded into its own frame dict and reported with keys '<folder>/<modelN>'.

Normalisation: the run's training constants (inputs, rho, target scales, load scale), never refitted
and never clipped; out_of_range() records how far the 15-story inputs, targets and loads go past them.
"""
import hashlib

import numpy as np

from d0 import ood15f as O15
from d0 import pools
from d0 import static as ST

NAME = "ood15f_static"
STORIES = 15


def keys_of(ood_pool, ids):
    sub = pools.get_task(ood_pool).subfolders[0]
    return [f"{sub}/{fid}" for fid in ids]


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_ids(ood_pool):
    """Ids of the OOD set from its manifest, with the 15-story and size checks."""
    man = pools.load_pool_manifest(ood_pool)
    tp = pools.get_task(ood_pool)
    ids = pools.sort_ids(man["frames"])
    if len(ids) != tp.pool_size:
        raise ValueError(f"{ood_pool}: manifest has {len(ids)} frames, the pool definition {tp.pool_size}")
    bad = [f for f in ids if man["frames"][f]["st"] != STORIES]
    if bad:
        raise ValueError(f"{ood_pool}: frames without {STORIES} stories, e.g. {bad[:3]}")
    if man.get("problems"):
        raise ValueError(f"{ood_pool}: manifest lists problems {man['problems'][:3]}")
    return ids


def check_disjoint(pool, ood_pool):
    """The OOD set lives in other raw folders than the pool and every pool frame has 11-14 stories."""
    a, b = set(pools.get_task(pool).subfolders), set(pools.get_task(ood_pool).subfolders)
    if a & b:
        raise RuntimeError(f"{ood_pool} shares folders {a & b} with {pool}")
    man = pools.load_pool_manifest(pool)
    st = {r["st"] for r in man["frames"].values()}
    if STORIES in st:
        raise RuntimeError(f"{pool} holds {STORIES}-story frames")
    return True


def out_of_range(frames, ids, consts, variant, rho, target_scales, load_scale):
    """Inputs (as the period OOD set), plus valid target cells and loads beyond the training scales."""
    out = O15.out_of_range(frames, ids, consts, variant, rho)
    s = np.asarray(target_scales, dtype=np.float64)
    n_over, n_cells, mx = 0, 0, 0.0
    lmax = 0.0
    for f in ids:
        fr = frames[f]
        y = fr.y.double().numpy() / s[None, :]
        m = fr.mask.numpy()
        v = np.abs(y[m])
        n_over += int((v > 1).sum())
        n_cells += int(v.size)
        mx = max(mx, float(v.max()) if v.size else 0.0)
        lmax = max(lmax, float(fr.load.abs().max()) / float(load_scale))
    out["target_frac_over_train_scale"] = n_over / max(n_cells, 1)
    out["target_max_over_train_scale"] = mx
    out["load_max_over_load_scale"] = lmax
    return out


def prepare(pool, variant, roots, consts, rho, target_scales, load_scale, edge_fix=True, frames=None, log=None):
    """dict(ds, keys, ids, meta) of the 15-story set of `pool`, normalised with the run's constants."""
    ood_pool = pools.ood15f_static_pool(pool)
    check_disjoint(pool, ood_pool)
    ids = load_ids(ood_pool)
    if frames is None:
        frames = ST.load_static_frames(ood_pool, ids, variant, roots, edge_fix=edge_fix, log=log)
    ds = ST.build_static_dataset(frames, ids, consts, variant, rho, target_scales, load_scale)
    keys = keys_of(ood_pool, ids)
    n_nodes = sum(int(frames[f].x.shape[0]) for f in ids)
    meta = {
        "name": NAME, "pool": ood_pool, "of_pool": pool, "stories": STORIES,
        "id_scheme": "<folder>/<modelN>", "n_frames": len(ids),
        "ids_sha256": O15.keys_sha256(keys),
        "manifest_sha256": file_sha256(pools.pool_manifest_path(ood_pool)),
        "exclusion": ST.exclusion_fractions([frames[f].mask for f in ids], n_nodes),
        "input_out_of_range": out_of_range(frames, ids, consts, variant, rho, target_scales, load_scale),
        "use": "evaluation only; never used for training, validation, lr or model selection",
    }
    return {"ds": ds, "keys": keys, "ids": ids, "meta": meta}

