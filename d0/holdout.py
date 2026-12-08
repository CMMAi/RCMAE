"""P4 out-of-distribution hold-out splits.

Three hold-out groups, each defined by one geometric property of the frame:
  story13    stories == 13             (interpolation inside the 11-14 story range)
  xbay5      X-direction bays == 5     (extrapolation in bay count, design space 2-5)
  xspan1000  X-direction span == 1000 cm (extrapolation in span, design space 600/800/1000 cm)
A held-out frame is removed from pretraining (train.py --holdout) and from downstream
train / val; downstream test then reports the in-distribution test (the base test set minus the
held-out frames) and, separately, the OOD test set = every held-out frame of the task pool.

Geometry (verified on real graphs and e2k files, see splits/README.md):
  stories = x[:, 2] = grid_num[2]   (number of storeys above the base; e2k STORY lines minus 1F)
  X bays  = x[:, 0] = grid_num[0]   (len(x_grid) - 1)
  Y bays  = x[:, 1] = grid_num[1]
  X span  = the nonzero values of the x_n / x_p face "length" columns (10, 21) = X-beam length
  Y span  = the nonzero values of the y_n / y_p face "length" columns (32, 43)
Spans are equal inside a direction in every frame, so each frame has exactly one X and one Y span.

Hold-out split files: splits/<task>/holdout_<group>/split_{k}.json, derived from the base split
splits/<task>/split_{k}.json and the geometry manifest splits/<task>/geometry.json by
tools/d0_make_holdout_splits.py. The base split files are never modified.
  test       = base test minus held-out frames (in-distribution test), order kept
  val        = base val minus held-out frames, order kept
  train_pool = base train_pool minus held-out frames, order kept (prefixes stay nested)
  ood_test   = every held-out frame of the pool, sorted by id (the same for k = 0, 1, 2)
"""
import hashlib
import json

import torch

from d0 import pools, splits

GROUPS = {
    "story13": ("st", 13),
    "xbay5": ("bx", 5),
    "xspan1000": ("xspan", 1000),
}
CHOICES = ["none"] + list(GROUPS)

COL_SPAN_X, COL_SPAN_Y, COL_STORIES = 0, 1, 2
X_LENGTH_COLS = (7 + 0 * 11 + 3, 7 + 1 * 11 + 3)  # x_n, x_p face length -> 10, 21
Y_LENGTH_COLS = (7 + 2 * 11 + 3, 7 + 3 * 11 + 3)  # y_n, y_p face length -> 32, 43


def _single_span(x, cols, name):
    v = x[:, list(cols)].flatten()
    vals = sorted({round(float(t), 3) for t in v[v > 0]})
    if len(vals) != 1:
        raise ValueError(f"expected one {name} span per frame, got {vals}")
    s = vals[0]
    return int(s) if s == int(s) else s


def frame_geometry(x, grid_num=None):
    """{st, bx, by, xspan, yspan} of one frame from its raw (unnormalised) 73-column node features."""
    x = torch.as_tensor(x)
    if x.dim() != 2 or x.shape[1] < 44:
        raise ValueError(f"expected raw node features with >= 44 columns, got shape {tuple(x.shape)}")
    head = x[:, :3]
    if not torch.equal(head, head[:1].expand_as(head)):
        raise ValueError("span / story counts differ across nodes")
    st, bx, by = int(x[0, COL_STORIES]), int(x[0, COL_SPAN_X]), int(x[0, COL_SPAN_Y])
    if grid_num is not None and [int(t) for t in grid_num] != [bx, by, st]:
        raise ValueError(f"grid_num {list(grid_num)} disagrees with x[:, :3] = {[bx, by, st]}")
    return {"st": st, "bx": bx, "by": by,
            "xspan": _single_span(x, X_LENGTH_COLS, "X"), "yspan": _single_span(x, Y_LENGTH_COLS, "Y")}


def is_held_out(geom, group):
    if group not in GROUPS:
        raise KeyError(f"unknown hold-out group {group!r}; expected one of {sorted(GROUPS)}")
    key, value = GROUPS[group]
    return geom[key] == value


def held_out_ids(geometry, group):
    return pools.sort_ids([fid for fid, g in geometry.items() if is_held_out(g, group)])


# ---------------------------------------------------------------- geometry manifest
def geometry_path(task):
    return pools.SPLIT_DIR / task / "geometry.json"


def load_geometry(task):
    with open(geometry_path(task), encoding="utf-8") as f:
        man = json.load(f)
    if man["task"] != task:
        raise ValueError(f"{geometry_path(task)} belongs to {man['task']}")
    return man["frames"]


# ---------------------------------------------------------------- hold-out split files
def make_holdout_split(base, geometry, group):
    """Hold-out lists derived from one base split dict (see module docstring)."""
    pool = base["test"] + base["val"] + base["train_pool"]
    missing = [f for f in pool if f not in geometry]
    if missing:
        raise ValueError(f"{len(missing)} frames have no geometry, e.g. {missing[:3]}")
    out = set(f for f in pool if is_held_out(geometry[f], group))
    return {
        "split_index": base["split_index"],
        "test": [f for f in base["test"] if f not in out],
        "val": [f for f in base["val"] if f not in out],
        "train_pool": [f for f in base["train_pool"] if f not in out],
        "ood_test": pools.sort_ids(out),
    }


def build_holdout_file(task, base, geometry, group, generator):
    h = make_holdout_split(base, geometry, group)
    key, value = GROUPS[group]
    d = {
        "schema": splits.SCHEMA,
        "task": task,
        "pool": base["pool"],
        "id_scheme": base["id_scheme"],
        "split_index": base["split_index"],
        "generator": generator,
        "holdout": {"group": group, "rule": f"{key} == {value}",
                    "base_split_sha256": base["sha256"], "base_sizes": base["sizes"]},
        "rng_seed": base["rng_seed"],
        "stratify_by": base["stratify_by"],
        "test_disjoint_across_splits": True,
        "test": h["test"],
        "val": h["val"],
        "train_pool": h["train_pool"],
        "ood_test": h["ood_test"],
        "sizes": {"test": len(h["test"]), "val": len(h["val"]), "train_pool": len(h["train_pool"]),
                  "ood_test": len(h["ood_test"])},
    }
    d["sha256"] = splits.lists_sha256(d["test"], d["val"], d["train_pool"])
    d["ood_sha256"] = ood_sha256(d["ood_test"])
    return d


def ood_sha256(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest()


def holdout_split_path(task, group, k):
    return pools.SPLIT_DIR / task / f"holdout_{group}" / f"split_{k}.json"


def validate_holdout_split(d):
    sizes = dict(d["sizes"])
    n_ood = sizes.pop("ood_test", None)
    splits.validate_split(dict(d, sizes=sizes))
    ood = d["ood_test"]
    if n_ood != len(ood) or len(set(ood)) != len(ood):
        raise ValueError("ood_test size / duplicates")
    if ood_sha256(ood) != d["ood_sha256"]:
        raise ValueError("ood_sha256 does not match ood_test (edited by hand?)")
    if set(ood) & (set(d["test"]) | set(d["val"]) | set(d["train_pool"])):
        raise ValueError("ood_test overlaps test / val / train_pool")
    return True


def load_holdout_split(task, group, k):
    if group not in GROUPS:
        raise KeyError(f"unknown hold-out group {group!r}")
    p = holdout_split_path(task, group, k)
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    validate_holdout_split(d)
    if d["task"] != task or d["split_index"] != k or d["holdout"]["group"] != group:
        raise ValueError(f"{p} holds task {d['task']} split {d['split_index']} group {d['holdout']['group']}")
    return d
