"""Downstream pools and frame ids.

A frame id is the OpenSees raw folder name `modelN`; it is unique inside one task pool.
Graph files live at <graph_root>/<subfolder>/<id>/<graph_file>; the layout is the same for the
original graphs (/path/to/graphs) and the corrected graphs
(/path/to/corrected_graphs), and for the HPC copies.

The natural-period pool is split over two subfolders (900 + 100 frames, the 100 former test
frames were moved out of the first folder); the pool manifest splits/<task>/pool.json records
the subfolder of every id.

P1b sidecars live at <rebar_root>/<sidecar_pool>/<id>/rebar.pt, where sidecar_pool is the raw
frame folder named in graph.path (full_modal_no_PH for all 1,000 period frames).
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SPLIT_DIR = REPO / "splits"


@dataclass(frozen=True)
class TaskPool:
    task: str
    subfolders: tuple
    graph_file: str
    sidecar_pool: str
    pool_size: int
    test_size: int
    val_size: int
    report_roots: tuple = ()  # (subfolder, root) pairs holding <id>/Results/ModalAnalysisReport.txt


TASKS = {
    "natural_period": TaskPool(
        task="natural_period",
        subfolders=("full_modal_no_PH", "full_natural_period_test_no_PH"),
        graph_file="structure_graph_NodeAsNode.pt",
        sidecar_pool="full_modal_no_PH",
        pool_size=1000,
        test_size=200,
        val_size=100,
        report_roots=(
            ("full_modal_no_PH", "/path/to/raw_frames/full_modal_no_PH"),
            ("full_natural_period_test_no_PH", "/path/to/graphs/full_natural_period_test_no_PH"),
        ),
    ),
    "static_linear": TaskPool(
        task="static_linear",
        subfolders=("full_1_static",),
        graph_file="structure_graph_NodeAsNode_static.pt",
        sidecar_pool="full_static_1",
        pool_size=1000,
        test_size=200,
        val_size=100,
    ),
    "static_nonlinear": TaskPool(
        task="static_nonlinear",
        subfolders=("full_ph_2_static",),
        graph_file="structure_graph_NodeAsNode_static.pt",
        sidecar_pool="full_ph_2_static",
        pool_size=500,
        test_size=100,
        val_size=50,
    ),
}

# ---------------------------------------------------------------- static label versions
# The static labels exist in two versions, chosen per run with run_d0.py --static_labels:
#   v1   the original static analyses (lateral load on the roof perimeter, no gravity); pools above.
#   tri  inverted-triangle lateral load (level force ~ w h at each diaphragm master node); linear:
#        no gravity, same total x_load / y_load; nonlinear: gravity (tributary 0.10) + beam-hinge fix +
#        displacement-controlled pushover to a roof drift U[0.5 %, 2 %], x_load / y_load = the actual
#        lateral forces at the target. Same frames as v1 (nonlinear: the 446 valid ones).
# A version maps a task to a pool key; every split / manifest / data lookup takes the pool key, so the
# v1 pools, their split files and the run records stay exactly as they were. TASKS (above) keeps only
# the v1 pools, so every tool default that iterates TASKS is unchanged.
# Data layout of the tri version (tools/d0_build_static_tri.py, packaged by d0_package_data.py
# --static_labels tri): <root>/{original,corrected}/<subfolder>/<id>/<graph file>,
# <root>/p1b_rebar/<sidecar pool>/<id>/rebar.pt. The v1 sidecars are reused (same frames, same Section).
STATIC_LABEL_VERSIONS = ("v1", "tri")
STATIC_TASKS = ("static_linear", "static_nonlinear")
OOD15F_NONLINEAR_SIZE = 150  # valid frames of the 15-story nonlinear set (ids modelN[_retryR])

TRI_TASKS = {
    "static_linear_tri": TaskPool(
        task="static_linear_tri",
        subfolders=("full_static_1_tri",),
        graph_file="structure_graph_NodeAsNode_static.pt",
        sidecar_pool="full_static_1",
        pool_size=1000,
        test_size=200,
        val_size=100,
    ),
    "static_nonlinear_tri": TaskPool(
        task="static_nonlinear_tri",
        subfolders=("full_ph_2_static_tri",),
        graph_file="structure_graph_NodeAsNode_static.pt",
        sidecar_pool="full_ph_2_static",
        pool_size=446,
        test_size=100,
        val_size=50,
    ),
}

# 15-story static OOD test sets of the tri version (evaluation only, d0/ood15f_static.py). They are
# never split (test / val sizes 0): every frame is an OOD test frame.
OOD15F_STATIC = {
    "static_linear_tri_ood15f": TaskPool(
        task="static_linear_tri_ood15f",
        subfolders=("ood15F_static_linear_tri",),
        graph_file="structure_graph_NodeAsNode_static.pt",
        sidecar_pool="ood15F_static_linear_tri",
        pool_size=200,
        test_size=0,
        val_size=0,
    ),
    "static_nonlinear_tri_ood15f": TaskPool(
        task="static_nonlinear_tri_ood15f",
        subfolders=("ood15F_static_nonlinear_tri",),
        graph_file="structure_graph_NodeAsNode_static.pt",
        sidecar_pool="ood15F_static_nonlinear_tri",
        pool_size=OOD15F_NONLINEAR_SIZE,
        test_size=0,
        val_size=0,
    ),
}
OOD15F_OF = {"static_linear_tri": "static_linear_tri_ood15f", "static_nonlinear_tri": "static_nonlinear_tri_ood15f"}

ALL_POOLS = {**TASKS, **TRI_TASKS, **OOD15F_STATIC}


def static_pool(task, static_labels="v1"):
    """Pool key of a task under a static label version (natural_period ignores the version)."""
    if static_labels not in STATIC_LABEL_VERSIONS:
        raise ValueError(f"static_labels must be one of {STATIC_LABEL_VERSIONS}, got {static_labels!r}")
    if task not in TASKS:
        raise KeyError(f"unknown task {task!r}; expected one of {sorted(TASKS)}")
    if task not in STATIC_TASKS or static_labels == "v1":
        return task
    return f"{task}_{static_labels}"


def base_task(pool):
    """The task a pool key belongs to (static_linear_tri -> static_linear)."""
    get_task(pool)
    for t in sorted(TASKS, key=len, reverse=True):
        if pool == t or pool.startswith(t + "_"):
            return t
    raise KeyError(f"no task for pool {pool!r}")


def ood15f_static_pool(pool):
    if pool not in OOD15F_OF:
        raise KeyError(f"no 15-story static OOD set for pool {pool!r} (only {sorted(OOD15F_OF)})")
    return OOD15F_OF[pool]


# raw-data folders that are copies or subsets of the pools above; D0 never reads them
UNUSED_COPIES = [
    "full_modal_no_PH_full (union of the two period subfolders, identical content)",
    "full_test_natural_period",
    "full_test_1_static",
    "full_test_ph_2_static",
    "full_test_ph_3_static",
    "full_ph_2_new_static",
]


def get_task(task):
    """TaskPool of a task (its v1 pool) or of any other pool key (tri pools, static OOD sets)."""
    if task not in ALL_POOLS:
        raise KeyError(f"unknown task {task!r}; expected one of {sorted(ALL_POOLS)}")
    return ALL_POOLS[task]


def id_number(frame_id):
    if not frame_id.startswith("model") or not frame_id[5:].isdigit():
        raise ValueError(f"frame id must look like modelN, got {frame_id!r}")
    return int(frame_id[5:])


def frame_key(frame_id):
    """(N, R) of 'modelN' (R = 0) or 'modelN_retryR'. The retry form names the new random frames that
    replaced a failed attempt in the generated 15-story static sets (a different frame, not a rerun);
    sorting plain ids by (N, 0) gives exactly the old order."""
    base, sep, r = frame_id.partition("_retry")
    if sep and not r.isdigit():
        raise ValueError(f"frame id must look like modelN or modelN_retryR, got {frame_id!r}")
    try:
        n = id_number(base)
    except ValueError:
        raise ValueError(f"frame id must look like modelN or modelN_retryR, got {frame_id!r}") from None
    return n, int(r) if sep else 0


def sort_ids(ids):
    return sorted(ids, key=frame_key)


def pool_manifest_path(task):
    return SPLIT_DIR / task / "pool.json"


def load_pool_manifest(task):
    with open(pool_manifest_path(task), encoding="utf-8") as f:
        man = json.load(f)
    if man["task"] != task:
        raise ValueError(f"pool manifest {pool_manifest_path(task)} belongs to {man['task']}")
    return man


def subfolder_map(task, manifest=None):
    man = manifest or load_pool_manifest(task)
    return {fid: rec["subfolder"] for fid, rec in man["frames"].items()}


def graph_path(task, frame_id, graph_root, subfolders=None):
    """Path of the graph file of `frame_id` under `graph_root` (original or corrected layout)."""
    tp = get_task(task)
    frame_key(frame_id)
    sub = (subfolders or subfolder_map(task))[frame_id]
    if sub not in tp.subfolders:
        raise ValueError(f"{frame_id}: subfolder {sub!r} is not part of the {task} pool")
    return os.path.join(str(graph_root), sub, frame_id, tp.graph_file)


def sidecar_path(task, frame_id, rebar_root):
    tp = get_task(task)
    frame_key(frame_id)
    return os.path.join(str(rebar_root), tp.sidecar_pool, frame_id, "rebar.pt")


def report_path(task, frame_id, subfolders=None):
    tp = get_task(task)
    roots = dict(tp.report_roots)
    if not roots:
        raise ValueError(f"{task} has no modal reports")
    sub = (subfolders or subfolder_map(task))[frame_id]
    return os.path.join(roots[sub], frame_id, "Results", "ModalAnalysisReport.txt")
