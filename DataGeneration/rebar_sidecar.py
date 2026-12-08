"""P1b: reinforcement-ratio sidecars for existing RCMAE graphs (the graphs are never modified).

For one frame, read the stored graph (structure_graph_NodeAsNode.pt) and the raw per-story
reinforcement ratios in <frame>/Section, and produce

    rebar_edge [E, 3]  float32, in the graph's own edge order:  rho_col, rho_top, rho_bot  (%)
    rebar_face [N, 18] float32, 6 faces (x_n, x_p, y_n, y_p, z_n, z_p) x (rho_col, rho_top, rho_bot)

rho_col is the column longitudinal reinforcement ratio (0 for beams); rho_top / rho_bot are the
beam top / bottom ratios (0 for columns). A face holds the values of the member attached on that
side (zeros if none), like the existing face blocks of graph.x.

Conventions (DataGeneration/generate_structure.py, generate_xlsx_e2k.py, structure2graph_pretrain.py):
- Column C_{s}_{i}_{j} joins node floor s to floor s+1 at grid (i, j); its section, fc and
  reinforcement are keyed by story "sF" (inner/outer_column_size[sF], {inn,out}_column_r_ratio[sF]).
  It is an OUTER column when (i, j) is on the plan perimeter (i in {0, nx} or j in {0, ny},
  generate_structure.generate_Structure_frame), otherwise INNER.
- Beam B_{f}_{i1}_{j1}_{i2}_{j2} lies on node floor f and is keyed by "fF"
  (x/y_beam_size[fF], x/y_beam_r_ratio[fF] = [top, bottom]). It is an X beam when the x grid index
  changes (i2 = i1 + 1), a Y beam when the y grid index changes.
- Faces: a column gives z_p to its lower node and z_n to its upper node; an x beam gives x_p to the
  node with the smaller x index and x_n to the other; likewise y beams (structure2graph_pretrain.py).

This module derives member type / story / direction from the graph itself (node grid indices in
x[:, 3:6], span counts in x[:, 0:2]).

CLI (writes only under --out_root; refuses this repository):
    python DataGeneration/rebar_sidecar.py --pools full full_2 --workers 5
    python DataGeneration/rebar_sidecar.py --pools full_modal_no_PH full_natural_period_test_no_PH \
        full_ph_2_static full_1_static --workers 4
"""
import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from os.path import join

import torch

SIDECAR_VERSION = 1
FACES = ["x_n", "x_p", "y_n", "y_p", "z_n", "z_p"]
REBAR_ATTRS = ["rho_col", "rho_top", "rho_bot"]
SECTION_FILES = [
    "out_column_r_ratio.txt",
    "inn_column_r_ratio.txt",
    "x_beam_r_ratio.txt",
    "y_beam_r_ratio.txt",
]
GRAPH_NAME = "structure_graph_NodeAsNode.pt"

DEFAULT_OUT_ROOT = "/path/to/rebar_sidecars"

# pool name -> (folder holding <modelN>/<graph file>, graph file name). Sidecars are always stored
# under <out_root>/<dataset>/<model>/rebar.pt with dataset/model taken from graph.path (the raw
# source frame), so a graph can be matched to its sidecar wherever the graph file was copied.
POOLS = {
    # pretraining (graph copies transferred to the HPC Data/ folder)
    "full": ("/path/to/graphs/full", "structure_graph_NodeAsNode.pt"),
    "full_2": ("/path/to/graphs/full_2", "structure_graph_NodeAsNode.pt"),
    # natural period: 900 train/valid (raw folders) + 100 test (graph folder, path -> full_modal_no_PH)
    "full_modal_no_PH": ("/path/to/raw_frames/full_modal_no_PH", "structure_graph_NodeAsNode.pt"),
    "full_natural_period_test_no_PH": ("/path/to/graphs/full_natural_period_test_no_PH",
                                       "structure_graph_NodeAsNode.pt"),
    # nonlinear static (path -> full_ph_2_static) and linear static (path -> full_static_1)
    "full_ph_2_static": ("/path/to/raw_frames/full_ph_2_static", "structure_graph_NodeAsNode_static.pt"),
    "full_1_static": ("/path/to/graphs/full_1_static", "structure_graph_NodeAsNode_static.pt"),
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def edge_index_sha256(edge_index):
    """Fingerprint of a graph's edge order; train.py recomputes it on the loaded graph."""
    return hashlib.sha256(edge_index.to(torch.int64).contiguous().numpy().tobytes()).hexdigest()


def raw_dir_from_path(graph_path_attr):
    """graph.path is the raw frame folder, e.g. '/path/to/raw_frames/full_2/model29097' (any separator)."""
    return graph_path_attr.replace("\\", "/")


def dataset_and_model(graph_path_attr):
    parts = raw_dir_from_path(graph_path_attr).rstrip("/").split("/")
    return parts[-2], parts[-1]


def load_section_ratios(frame_dir):
    """The four per-story reinforcement dictionaries and the sha256 of each source file."""
    ratios, hashes = {}, {}
    for name in SECTION_FILES:
        path = join(frame_dir, "Section", name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"missing {path}")
        with open(path, newline="") as f:
            ratios[name[: -len(".txt")]] = json.load(f)
        hashes[name] = sha256_file(path)
    return ratios, hashes


def _as_int(t, what):
    v = t.tolist()
    out = [int(round(a)) for a in v]
    if any(abs(a - b) > 0 for a, b in zip(v, out)):
        raise ValueError(f"non-integer {what}")
    return out


def classify_edges(x, edge_index):
    """Per edge: (kind, story_key, low_node, high_node) with kind in
    {'outer_column', 'inner_column', 'x_beam', 'y_beam'}; low/high = the node that receives the
    positive / negative face."""
    nx = _as_int(x[:, 0], "x span count")
    ny = _as_int(x[:, 1], "y span count")
    if len(set(nx)) != 1 or len(set(ny)) != 1:
        raise ValueError("span counts differ between nodes")
    nx, ny = nx[0], ny[0]
    gx = _as_int(x[:, 3], "x grid index")
    gy = _as_int(x[:, 4], "y grid index")
    gz = _as_int(x[:, 5], "floor index")
    out = []
    for i, j in edge_index.t().tolist():
        dx, dy, dz = gx[j] - gx[i], gy[j] - gy[i], gz[j] - gz[i]
        if sorted([abs(dx), abs(dy), abs(dz)]) != [0, 0, 1]:
            raise ValueError(f"edge {i}->{j} is not a unit grid step ({dx}, {dy}, {dz})")
        lo, hi = (i, j) if dx + dy + dz > 0 else (j, i)
        if dz != 0:
            story = gz[lo]
            on_perimeter = gx[lo] in (0, nx) or gy[lo] in (0, ny)
            kind = "outer_column" if on_perimeter else "inner_column"
            out.append((kind, f"{story}F", lo, hi))
        elif dx != 0:
            out.append(("x_beam", f"{gz[lo]}F", lo, hi))
        else:
            out.append(("y_beam", f"{gz[lo]}F", lo, hi))
    return out


_FACE_OF = {  # kind -> (face of low node, face of high node)
    "outer_column": ("z_p", "z_n"),
    "inner_column": ("z_p", "z_n"),
    "x_beam": ("x_p", "x_n"),
    "y_beam": ("y_p", "y_n"),
}


def member_rebar(kind, story_key, ratios):
    """(rho_col, rho_top, rho_bot) in percent for one member, from the Section dictionaries."""
    if kind == "outer_column":
        return (float(ratios["out_column_r_ratio"][story_key]), 0.0, 0.0)
    if kind == "inner_column":
        return (float(ratios["inn_column_r_ratio"][story_key]), 0.0, 0.0)
    pair = ratios["x_beam_r_ratio" if kind == "x_beam" else "y_beam_r_ratio"][story_key]
    if len(pair) != 2:
        raise ValueError(f"beam ratio for {story_key} is not [top, bottom]: {pair}")
    return (0.0, float(pair[0]), float(pair[1]))


def compute_rebar(graph, ratios):
    """rebar_edge [E, 3], rebar_face [N, 18] (float32) and per-edge member kinds."""
    x, edge_index = graph.x, graph.edge_index
    n = x.shape[0]
    kinds = classify_edges(x, edge_index)
    edge_rows = []
    face = [[None] * len(FACES) for _ in range(n)]
    face_hits = [[0] * len(FACES) for _ in range(n)]
    for kind, story_key, lo, hi in kinds:
        vals = member_rebar(kind, story_key, ratios)
        edge_rows.append(vals)
        for node, fname in zip((lo, hi), _FACE_OF[kind]):
            k = FACES.index(fname)
            if face[node][k] is not None and face[node][k] != vals:
                raise ValueError(f"node {node} face {fname} receives two different members")
            face[node][k] = vals
            face_hits[node][k] += 1
    for node in range(n):
        for k in range(len(FACES)):
            if face_hits[node][k] not in (0, 2):  # each member appears as two directed edges
                raise ValueError(f"node {node} face {FACES[k]} hit {face_hits[node][k]} times")
    rebar_edge = torch.tensor(edge_rows, dtype=torch.float32).reshape(-1, 3)
    rebar_face = torch.zeros((n, 3 * len(FACES)), dtype=torch.float32)
    for node in range(n):
        for k in range(len(FACES)):
            if face[node][k] is not None:
                rebar_face[node, 3 * k : 3 * k + 3] = torch.tensor(face[node][k], dtype=torch.float32)
    return rebar_edge, rebar_face, [k[0] for k in kinds]


def resolve_frame_dir(graph_file, graph):
    """The folder whose Section/ files belong to this graph: the raw frame named by graph.path;
    if that folder does not exist (the natural-period test frames were moved), the graph's own
    folder, provided it has Section/. When both exist, their etabs_model.e2k must be identical."""
    raw = raw_dir_from_path(graph.path).rstrip("/")
    own = os.path.dirname(os.path.abspath(graph_file)).replace(os.sep, "/")
    if os.path.isdir(join(raw, "Section")):
        same = os.path.normcase(os.path.abspath(raw)) == os.path.normcase(os.path.abspath(own))
        if not same and os.path.exists(join(own, "etabs_model.e2k")):
            if sha256_file(join(own, "etabs_model.e2k")) != sha256_file(join(raw, "etabs_model.e2k")):
                raise ValueError(f"etabs_model.e2k of {own} differs from its source {raw}")
        return raw
    if os.path.isdir(join(own, "Section")):
        return own
    raise FileNotFoundError(f"no Section/ folder for {graph_file} (graph.path {graph.path})")


def build_sidecar(graph_file, frame_dir=None):
    graph = torch.load(graph_file, weights_only=False)
    if frame_dir is None:
        frame_dir = resolve_frame_dir(graph_file, graph)
    ratios, hashes = load_section_ratios(frame_dir)
    rebar_edge, rebar_face, _ = compute_rebar(graph, ratios)
    dataset, model = dataset_and_model(graph.path)
    return {
        "rebar_edge": rebar_edge,
        "rebar_face": rebar_face,
        "edge_columns": list(REBAR_ATTRS),
        "face_columns": [f"{f}_{a}" for f in FACES for a in REBAR_ATTRS],
        "meta": {
            "version": SIDECAR_VERSION,
            "graph_path_attr": graph.path,
            "dataset": dataset,
            "model": model,
            "graph_file": str(graph_file).replace("\\", "/"),
            "graph_sha256": sha256_file(graph_file),
            "frame_dir": frame_dir,
            "section_sha256": hashes,
            "num_nodes": int(graph.x.shape[0]),
            "num_edges": int(graph.edge_index.shape[1]),
            "edge_attr_width": int(graph.edge_attr.shape[1]),
            "edge_index_sha256": edge_index_sha256(graph.edge_index),
        },
    }


def sidecar_path(out_root, dataset, model):
    return join(out_root, dataset, model, "rebar.pt")


def _check_out_root(out_root):
    p = os.path.abspath(out_root).replace("\\", "/").lower()
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/").lower()
    if p.startswith(repo):
        raise SystemExit(f"refusing to write sidecars under {out_root}")


def _work(job):
    graph_file, out_root, expect, overwrite = job
    try:
        if expect is not None and os.path.exists(sidecar_path(out_root, *expect)) and not overwrite:
            return ("skip", sidecar_path(out_root, *expect), "")
        side = build_sidecar(graph_file)
        m = side["meta"]
        if expect is not None and (m["dataset"], m["model"]) != tuple(expect):
            raise ValueError(f"graph.path {m['graph_path_attr']} does not match folder {expect[0]}/{expect[1]}")
        out_file = sidecar_path(out_root, m["dataset"], m["model"])
        if os.path.exists(out_file) and not overwrite:
            return ("skip", out_file, "")
        os.makedirs(os.path.dirname(out_file), exist_ok=True)
        tmp = out_file + ".tmp"
        torch.save(side, tmp)
        os.replace(tmp, out_file)
        return ("ok", out_file, "")
    except Exception as e:  # reported, never silently skipped
        return ("error", graph_file, f"{type(e).__name__}: {e}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pools", "--datasets", nargs="+", default=["full", "full_2"], choices=sorted(POOLS),
                    help="pools from POOLS (full / full_2: the folder name must equal graph.path)")
    ap.add_argument("--out_root", default=DEFAULT_OUT_ROOT)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="first N frames per dataset (0 = all)")
    args = ap.parse_args(argv)
    _check_out_root(args.out_root)

    jobs = []
    for pool in args.pools:
        root, fname = POOLS[pool]
        models = sorted(os.listdir(root), key=lambda s: int(s.replace("model", "")))
        if args.limit:
            models = models[: args.limit]
        for m in models:
            expect = (pool, m) if pool in ("full", "full_2") else None
            jobs.append((join(root, m, fname), args.out_root, expect, args.overwrite))
    print(f"{len(jobs)} frames, {args.workers} workers", flush=True)
    t0, counts, errors = time.time(), {"ok": 0, "skip": 0, "error": 0}, []
    with Pool(args.workers) as pool:
        for k, (status, path, msg) in enumerate(pool.imap_unordered(_work, jobs, chunksize=16), 1):
            counts[status] += 1
            if status == "error":
                errors.append((path, msg))
                print(f"ERROR {path}: {msg}", flush=True)
            if k % 1000 == 0:
                print(f"{k}/{len(jobs)} {counts} {time.time() - t0:.0f}s", flush=True)
    print(f"done {counts} in {time.time() - t0:.0f}s", flush=True)
    log = join(args.out_root, f"build_log_{time.strftime('%Y%m%d_%H%M%S')}.json")
    os.makedirs(args.out_root, exist_ok=True)
    with open(log, "w") as f:
        json.dump({"argv": sys.argv, "counts": counts, "errors": errors, "seconds": time.time() - t0}, f, indent=1)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
