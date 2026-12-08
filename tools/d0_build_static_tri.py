"""Build the three D0 input variants for the inverted-triangle static labels (--static_labels tri).

The frames and their designs are the same as the v1 static pools; only the labels y (and, for the
nonlinear pushover, the load features x_load / y_load) were recomputed. Sources (read-only):

  raw folder (/path/to/raw_frames/<set>/<modelN>/) holding the new graph
  structure_graph_NodeAsNode_static.pt, produced on the HPC by the corrected converter (exact e2k lookup), plus Section/ (reinforcement) and static/pushover.json (nonlinear).

  set                           kind  v1 graphs (original / corrected)       P1b sidecars
  full_static_1_tri             pool  graph/RC_fixed/full_1_static           P1b_rebar_data/full_static_1
  full_ph_2_static_tri          pool  graph/RC_fixed/full_ph_2_static        P1b_rebar_data/full_ph_2_static
  ood15F_static_linear_tri      ood   - (new 15-story frames)                built here
  ood15F_static_nonlinear_tri   ood   -                                      built here

Valid frames: linear = every frame with a graph (the HPC run kept all of them); nonlinear = the
frames tools/static_tri_check_push.py accepts (pushover.json ok AND lambda finite, 0 < lambda < 10,
V/W < 0.5, controlled roof displacement = target within 1e-6, other-direction drift < 5 %). The
graph set must equal that valid set exactly.

Per valid frame, written under --out (never over an existing different file):
  corrected/<set>/<id>/structure_graph_NodeAsNode_static.pt   byte copy of the produced graph G
  original/<set>/<id>/structure_graph_NodeAsNode_static.pt    G with x, edge_attr, edge_index of the
        ORIGINAL (transposed) lookup: pool sets take them from the v1 original graph of the same frame;
        every frame (pool and ood) is also regenerated with structure2graph_static at 621b6a0
        (tools/transposed_lookup/generators.py, 'old' = tools/transposed_lookup/old_621b6a0/)
        and the result must equal the composed graph in x / edge_attr / edge_index / y / loads.
  p1b_rebar/<sidecar pool>/<id>/rebar.pt
        pool sets: byte copy of the existing v1 sidecar after checking that it belongs to the frame
        (model, dataset, N / E, edge order), that its Section sha256 equal the files of the new frame
        folder, and that recomputing the ratios from the new frame folder gives the same tensors.
        ood sets: rebar_sidecar.build_sidecar on the original graph.
Checks per frame (any failure stops the frame and is logged):
  G vs regenerated old graph R: same y, x_load, y_load, edge_index, grid_num; x / edge_attr equal
    outside the capacity columns (the only place the two lookups differ);
  pool sets: G.x / edge_attr / edge_index == v1 corrected graph (same frame, same corrected inputs);
    R == v1 original graph in x / edge_attr / edge_index (the 621b6a0 converter reproduces it).
Progress: <out>/_build/<set>.jsonl (resumable; one frame in memory at a time).

usage:
  python tools/d0_build_static_tri.py --sets full_static_1_tri full_ph_2_static_tri ood15F_static_linear_tri
  python tools/d0_build_static_tri.py --sets ood15F_static_nonlinear_tri
"""
import argparse
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRAPH_FILE = "structure_graph_NodeAsNode_static.pt"
RAW = "/path/to/raw_frames"
V1_ORIGINAL = "/path/to/graphs"
V1_CORRECTED = "/path/to/corrected_graphs"
V1_REBAR = "/path/to/rebar_sidecars"
BUGFIX = ROOT  # graph generators (tools/transposed_lookup) of this repository
RCMAE_FIX = ROOT  # DataGeneration/rebar_sidecar.py of this repository
OUT = "/path/to/d0_data/static_tri"
CHECK_PUSH = os.path.join(ROOT, "tools", "static_tri_check_push.py")

SETS = {
    "full_static_1_tri": {"kind": "pool", "v1_sub": "full_1_static", "sidecar_pool": "full_static_1", "valid": "graph"},
    "full_ph_2_static_tri": {"kind": "pool", "v1_sub": "full_ph_2_static", "sidecar_pool": "full_ph_2_static",
                             "valid": "pushover"},
    "ood15F_static_linear_tri": {"kind": "ood", "valid": "graph"},
    "ood15F_static_nonlinear_tri": {"kind": "ood", "valid": "pushover"},
}
# capacity columns: static edge (13 cols) Mn .. rot_D = 6..12; node face blocks Mn .. rot_D
EDGE_CAP = list(range(6, 13))
NODE_CAP = [7 + 11 * k + j for k in range(6) for j in range(4, 11)]
GEN_ARGS = (None, 0.1, 0.1, 1 / 2)  # (new_target_dir, base_load, load, col_ph_per), as produce_tri.py


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    with open(p, "rb") as f:
        return sha_bytes(f.read())


def model_sort(names):
    """modelN, then its modelN_retryR folders (new random frames that replaced a failed attempt)."""
    def key(n):
        base, _, r = n.partition("_retry")
        return int(base[5:]), int(r or 0)
    return sorted(names, key=key)


def valid_ids(name, raw_root):
    folder = os.path.join(raw_root, name)
    dirs = [n for n in os.listdir(folder) if re.fullmatch(r"model\d+(_retry\d+)?", n)]
    with_graph = {n for n in dirs if os.path.exists(os.path.join(folder, n, GRAPH_FILE))}
    info = {"model_dirs": len(dirs), "with_graph": len(with_graph)}
    if SETS[name]["valid"] == "graph":
        ids = with_graph
        info["rule"] = "every frame with a graph"
    else:
        out = subprocess.run([sys.executable, CHECK_PUSH, folder], check=True, capture_output=True, text=True).stdout
        ok, bad = set(), set()
        for line in out.splitlines():
            if line.startswith("model"):
                (bad if line.rstrip().endswith("BAD") else ok).add(line.split()[0])
        ids = ok
        info.update(rule="tools/static_tri_check_push.py (ok and not BAD)", check_push_sha256=sha_file(CHECK_PUSH),
                    check_ok=len(ok) + len(bad), check_bad=len(bad), summary=out.strip().splitlines()[-1])
        if ids != with_graph:
            raise SystemExit(f"{name}: valid set ({len(ids)}) != graph set ({len(with_graph)}): "
                             f"valid-no-graph {sorted(ids - with_graph)[:5]}, graph-not-valid {sorted(with_graph - ids)[:5]}")
    return model_sort(ids), info


def load_rs():
    spec = importlib.util.spec_from_file_location("rebar_sidecar", os.path.join(RCMAE_FIX, "DataGeneration", "rebar_sidecar.py"))
    rs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rs)
    return rs


def load_generators():
    sys.path.insert(0, os.path.join(BUGFIX, "tools", "transposed_lookup"))
    import generators  # noqa: E402
    if generators.OLD_COMMIT != "621b6a0":
        raise SystemExit(f"generators.OLD_COMMIT is {generators.OLD_COMMIT}")
    return generators


def save_bytes(obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def write_new(path, blob):
    """Write unless the file exists; an existing file must hold the same bytes (never overwritten)."""
    if os.path.exists(path):
        if sha_file(path) != sha_bytes(blob):
            raise RuntimeError(f"{path} exists with different content; refusing to overwrite")
        return "kept"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(blob)
    os.replace(tmp, path)
    return "written"


def eq(a, b):
    return bool(a.shape == b.shape and torch.equal(a, b))


def outside(a, b, cols):
    keep = [c for c in range(a.shape[1]) if c not in set(cols)]
    return eq(a[:, keep], b[:, keep])


def build_frame(name, fid, a, G_mod, RS):
    cfg = SETS[name]
    frame = os.path.join(a.raw_root, name, fid)
    gp = os.path.join(frame, GRAPH_FILE)
    gbytes = open(gp, "rb").read()
    G = torch.load(io.BytesIO(gbytes), weights_only=False)
    rec = {"id": fid, "set": name, "status": "fail", "n_nodes": int(G.x.shape[0]), "n_edges": int(G.edge_index.shape[1]),
           "grid_num": [int(v) for v in G.grid_num.tolist()], "x_load": float(G.x_load), "y_load": float(G.y_load),
           "path_attr": str(G.path), "sha256_corrected": sha_bytes(gbytes)}
    fails = []
    if (G.x.shape[1], G.edge_attr.shape[1], G.y.shape[1]) != (73, 13, 26):
        fails.append(f"shapes {tuple(G.x.shape)} {tuple(G.edge_attr.shape)} {tuple(G.y.shape)}")
    parent = os.path.join(a.raw_root, name).replace("/", "\\")
    R = G_mod.run("static", "old", (parent, fid) + GEN_ARGS)
    chk = {
        "R_y": eq(R.y, G.y), "R_loads": float(R.x_load) == float(G.x_load) and float(R.y_load) == float(G.y_load),
        "R_edge_index": eq(R.edge_index, G.edge_index), "R_grid_num": eq(R.grid_num, G.grid_num),
        "R_x_noncap": outside(R.x, G.x, NODE_CAP), "R_edge_noncap": outside(R.edge_attr, G.edge_attr, EDGE_CAP),
    }
    rec["changed_x_entries"] = int((R.x != G.x).sum()) if R.x.shape == G.x.shape else -1
    rec["changed_edge_entries"] = int((R.edge_attr != G.edge_attr).sum()) if R.edge_attr.shape == G.edge_attr.shape else -1
    if cfg["kind"] == "pool":
        po = os.path.join(V1_ORIGINAL, cfg["v1_sub"], fid, GRAPH_FILE)
        pc = os.path.join(V1_CORRECTED, cfg["v1_sub"], fid, GRAPH_FILE)
        O = torch.load(po, weights_only=False)
        C = torch.load(pc, weights_only=False)
        chk.update({
            "G_eq_v1corr_x": eq(G.x, C.x), "G_eq_v1corr_edge_attr": eq(G.edge_attr, C.edge_attr),
            "G_eq_v1corr_edge_index": eq(G.edge_index, C.edge_index), "G_eq_v1corr_grid_num": eq(G.grid_num, C.grid_num),
            "R_eq_v1orig_x": eq(R.x, O.x), "R_eq_v1orig_edge_attr": eq(R.edge_attr, O.edge_attr),
            "R_eq_v1orig_edge_index": eq(R.edge_index, O.edge_index),
        })
        rec["v1_sha256_original"] = sha_file(po)
        rec["y_equal_v1"] = eq(G.y, O.y)
        rec["loads_equal_v1"] = float(G.x_load) == float(O.x_load) and float(G.y_load) == float(O.y_load)
        rec["v1_x_load"], rec["v1_y_load"] = float(O.x_load), float(O.y_load)
        src_x, src_e, src_ei = O.x, O.edge_attr, O.edge_index
        del C
    else:
        src_x, src_e, src_ei = R.x, R.edge_attr, R.edge_index
    fails += [k for k, v in chk.items() if not v]
    rec["checks"] = chk
    if fails:
        rec["reason"] = fails
        return rec
    N = G.clone()
    N.x, N.edge_attr, N.edge_index = src_x.clone(), src_e.clone(), src_ei.clone()
    proof = {"orig_x_eq_source": eq(N.x, src_x), "orig_edge_eq_source": eq(N.edge_attr, src_e),
             "orig_ei_eq_source": eq(N.edge_index, src_ei), "orig_x_eq_regen": eq(N.x, R.x),
             "orig_edge_eq_regen": eq(N.edge_attr, R.edge_attr), "orig_y_eq_new": eq(N.y, G.y),
             "orig_loads_eq_new": float(N.x_load) == float(G.x_load) and float(N.y_load) == float(G.y_load),
             "orig_grid_eq_new": eq(N.grid_num, G.grid_num), "orig_path_eq_new": N.path == G.path}
    rec["proof"] = proof
    if not all(proof.values()):
        rec["reason"] = [k for k, v in proof.items() if not v]
        return rec
    ob = save_bytes(N)
    rec["sha256_original"] = sha_bytes(ob)
    rec["write_original"] = write_new(os.path.join(a.out, "original", name, fid, GRAPH_FILE), ob)
    rec["write_corrected"] = write_new(os.path.join(a.out, "corrected", name, fid, GRAPH_FILE), gbytes)
    # P1b sidecar
    ratios, hashes = RS.load_section_ratios(frame)
    if cfg["kind"] == "pool":
        sp = os.path.join(V1_REBAR, cfg["sidecar_pool"], fid, "rebar.pt")
        sb = open(sp, "rb").read()
        side = torch.load(io.BytesIO(sb), weights_only=False)
        m = side["meta"]
        re_, rf, _ = RS.compute_rebar(N, ratios)
        sc = {"side_model": m["model"] == fid, "side_dataset": m["dataset"] == cfg["sidecar_pool"],
              "side_NE": (m["num_nodes"], m["num_edges"]) == (rec["n_nodes"], rec["n_edges"]),
              "side_edge_order": m["edge_index_sha256"] == RS.edge_index_sha256(N.edge_index),
              "side_section_sha": m["section_sha256"] == hashes,
              "side_recomputed_edge": eq(re_, side["rebar_edge"]), "side_recomputed_face": eq(rf, side["rebar_face"])}
        rec["sidecar_checks"] = sc
        if not all(sc.values()):
            rec["reason"] = [k for k, v in sc.items() if not v]
            return rec
        dest_pool = cfg["sidecar_pool"]
    else:
        side = RS.build_sidecar(os.path.join(a.out, "original", name, fid, GRAPH_FILE), frame_dir=frame)
        side["meta"]["note"] = "15F static OOD (tri); tools/d0_build_static_tri.py, rebar_sidecar.build_sidecar"
        if side["meta"]["dataset"] != name or side["meta"]["model"] != fid:
            rec["reason"] = [f"sidecar meta {side['meta']['dataset']}/{side['meta']['model']}"]
            return rec
        sb = save_bytes(side)
        dest_pool = name
    rec["sidecar_pool"] = dest_pool
    rec["sidecar_sha256"] = sha_bytes(sb)
    rec["edge_index_sha256"] = RS.edge_index_sha256(N.edge_index)
    rec["write_sidecar"] = write_new(os.path.join(a.out, "p1b_rebar", dest_pool, fid, "rebar.pt"), sb)
    rec["status"] = "ok"
    return rec


def git_head(repo):
    return subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True, choices=list(SETS))
    ap.add_argument("--raw_root", default=RAW)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--limit", type=int, default=0, help="first k valid frames only (smoke)")
    a = ap.parse_args()
    torch.set_num_threads(1)
    G_mod = load_generators()
    RS = load_rs()
    os.makedirs(os.path.join(a.out, "_build"), exist_ok=True)
    for name in a.sets:
        ids, vinfo = valid_ids(name, a.raw_root)
        if a.limit:
            ids = ids[: a.limit]
        jl = os.path.join(a.out, "_build", f"{name}.jsonl")
        done = {}
        if os.path.exists(jl):
            for line in open(jl, encoding="utf-8"):
                r = json.loads(line)
                if r["status"] == "ok":
                    done[r["id"]] = r
        prov = {"set": name, "valid": vinfo, "n_valid": len(ids), "ids": ids, "old_converter": "structure2graph_static@621b6a0",
                "d0_head": git_head(ROOT)}
        with open(os.path.join(a.out, "_build", f"{name}.valid.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(prov, f, indent=1)
        print(f"{name}: {len(ids)} valid ({vinfo}), {len(done)} already built", flush=True)
        t0 = time.time()
        n_fail = 0
        with open(jl, "a", encoding="utf-8", newline="\n") as fp:
            for k, fid in enumerate(ids):
                if fid in done:
                    continue
                try:
                    rec = build_frame(name, fid, a, G_mod, RS)
                except Exception as e:  # logged, never silently skipped
                    rec = {"id": fid, "set": name, "status": "fail", "reason": [repr(e)[-800:]]}
                n_fail += rec["status"] != "ok"
                fp.write(json.dumps(rec) + "\n")
                fp.flush()
                if rec["status"] != "ok":
                    print(f"  FAIL {fid}: {rec.get('reason')}", flush=True)
                if (k + 1) % 50 == 0:
                    print(f"  {name} {k + 1}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
        print(f"{name}: done, {n_fail} failures this run ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
