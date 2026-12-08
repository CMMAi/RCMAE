"""Corrected graphs for the transposed-lookup bug: re-run the FIXED generator per frame, check, write.

For every frame of a pool (see generators.POOLS):
  1. read the original graph (bytes -> sha256; the second copy, if any, must have the same sha256);
  2. run the fixed build_graph on the raw frame (read-only);
  3. checks (all must hold, otherwise the frame is recorded as failed and nothing is written):
     a. same attributes, dtypes and shapes; edge_index, y, grid_num, path (x_load, y_load) equal;
        edge_attr and x bitwise equal outside the capacity columns (edge 4-10 pretrain / 6-12
        static; node 7+11k+4..7+11k+10); both directed edges of a member carry the same row;
        edges whose capacity changed belong only to members whose own e2k point(s) differ from
        the old last-match point(s) (member_keys.py);
     b. every member: new capacity == hinges_properties[own key] (the generator's formulas, float32),
        old capacity == hinges_properties[old key]; every node face written by exactly one member and
        equal to that member's edge row reordered (FACE_FROM_EDGE), all other faces zero;
  4. write <OUT_ROOT>/<pool>/<modelN>/<original file name> (torch.save of the fixed graph) and
     fix_meta.json next to it (source sha256, fix commit, counts).
Progress: one JSON line per frame in <OUT_ROOT>/_progress/<pool>.jsonl (written by the parent,
flushed per frame); a rerun skips frames already recorded ok whose output exists.

usage: python regenerate.py <pool> [<pool> ...] [--workers N] [--limit N] [--models m1,m2]
"""
import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import traceback
from multiprocessing import Pool

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import generators as G  # noqa: E402
from member_keys import member_keys  # noqa: E402

FACE_OF = {  # member kind -> (face of edge_index[0, 2m], face of edge_index[1, 2m])
    "inner_column": ("z_p", "z_n"), "outer_column": ("z_p", "z_n"),
    "x_beam": ("x_p", "x_n"), "y_beam": ("y_p", "y_n"),
}


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def capacity(kind_member, h):
    """The seven capacity values the generator stores for hinge entry h (list from hinges_properties)."""
    if kind_member.endswith("column"):
        Mn, My = float(h[1]), float(h[2])
        vals = [Mn, Mn, My / Mn, 1, 0, float(h[3]), float(h[4])]
    else:
        vals = [float(h[1]), float(h[2]), 1, float(h[5]), float(h[5]), float(h[3]), float(h[3])]
    return torch.tensor(vals, dtype=torch.float)


def check_frame(pool, model, orig, new, frame_dir):
    kind = G.POOLS[pool][0]
    cap = G.EDGE_CAP[kind]
    E = orig.edge_attr.shape[0]
    n_edge_cols = orig.edge_attr.shape[1]
    noncap_e = [c for c in range(n_edge_cols) if c not in cap]
    noncap_x = [c for c in range(orig.x.shape[1]) if c not in G.NODE_CAP]
    fails = []

    if sorted(orig.keys()) != sorted(new.keys()):
        return [f"attribute sets differ {sorted(orig.keys())} vs {sorted(new.keys())}"], {}
    for k in orig.keys():
        a, b = orig[k], new[k]
        if torch.is_tensor(a):
            if not torch.is_tensor(b) or a.dtype != b.dtype or a.shape != b.shape:
                fails.append(f"{k}: dtype/shape differ")
            elif k not in ("x", "edge_attr") and not torch.equal(a, b):
                fails.append(f"{k}: differs")
        elif type(a) is not type(b) or a != b:
            fails.append(f"{k}: differs ({a!r} vs {b!r})")
    if fails:
        return fails, {}
    if not torch.equal(orig.edge_attr[:, noncap_e], new.edge_attr[:, noncap_e]):
        rows = (orig.edge_attr[:, noncap_e] != new.edge_attr[:, noncap_e]).any(1).nonzero().flatten()
        cols = (orig.edge_attr[:, noncap_e] != new.edge_attr[:, noncap_e]).any(0).nonzero().flatten()
        fails.append(f"edge_attr non-capacity columns differ: cols {[noncap_e[c] for c in cols.tolist()]} "
                     f"edges {rows.tolist()[:20]}")
    if not torch.equal(orig.x[:, noncap_x], new.x[:, noncap_x]):
        cols = (orig.x[:, noncap_x] != new.x[:, noncap_x]).any(0).nonzero().flatten()
        fails.append(f"x non-capacity columns differ: {[noncap_x[c] for c in cols.tolist()]}")

    members = member_keys(frame_dir)
    if 2 * len(members) != E:
        return fails + [f"{len(members)} members for {E} edges"], {}
    with open(os.path.join(frame_dir, "Structure", "hinges_properties.txt"), newline="") as f:
        hinges = json.load(f)

    ei = new.edge_index
    for g, nm in ((orig, "orig"), (new, "new")):
        if not torch.equal(g.edge_attr[0::2], g.edge_attr[1::2]):
            fails.append(f"{nm}: the two directed edges of a member differ")
        if not (torch.equal(ei[0, 0::2], ei[1, 1::2]) and torch.equal(ei[1, 0::2], ei[0, 1::2])):
            fails.append("edge pairs are not (i,j),(j,i)")

    changed_edge = (orig.edge_attr[:, cap] != new.edge_attr[:, cap]).any(1)
    changed_member = changed_edge[0::2] | changed_edge[1::2]
    cnt = dict(members=len(members), edges=E, changed_members=0, key_changed_members=0,
               point_changed_members=0, stale_old_beams=0, changed_by_kind={}, key_changed_by_kind={},
               changed_edges=int(changed_edge.sum()),
               changed_x_entries=int((orig.x != new.x).sum()),
               changed_edge_entries=int((orig.edge_attr != new.edge_attr).sum()))
    face_writer = {}
    reorder = G.FACE_FROM_EDGE[kind]
    for m, mem in enumerate(members):
        kc = mem["own_key"] != mem["old_key"]
        pc = mem["own_points"] != mem["old_points"]
        vc = bool(changed_member[m])
        cnt["key_changed_members"] += kc
        cnt["point_changed_members"] += pc
        cnt["changed_members"] += vc
        cnt["stale_old_beams"] += mem["stale"]
        if vc:
            cnt["changed_by_kind"][mem["kind"]] = cnt["changed_by_kind"].get(mem["kind"], 0) + 1
        if kc:
            cnt["key_changed_by_kind"][mem["kind"]] = cnt["key_changed_by_kind"].get(mem["kind"], 0) + 1
        if vc and not pc:
            fails.append(f"member {m} {mem['name']} changed but its own point equals the old point")
        if kc != pc:
            fails.append(f"member {m} {mem['name']}: key change {kc} but point change {pc}")
        for key, g, nm in ((mem["own_key"], new, "new"), (mem["old_key"], orig, "orig")):
            exp = capacity(mem["kind"], hinges[key])
            if not torch.equal(g.edge_attr[2 * m, cap], exp):
                fails.append(f"{nm} member {m} {mem['name']}: capacity != hinges_properties[{key}]")
        if mem["kind"].endswith("beam") and mem["own_length"] != mem["old_length"]:
            fails.append(f"member {m} {mem['name']}: old beam length {mem['old_length']} != own {mem['own_length']}")
        f1, f2 = FACE_OF[mem["kind"]]
        for node, face in ((int(ei[0, 2 * m]), f1), (int(ei[1, 2 * m]), f2)):
            face_writer.setdefault((node, face), []).append(m)

    for g, nm in ((new, "new"), (orig, "orig")):
        bad = 0
        for node in range(g.x.shape[0]):
            for k, face in enumerate(G.FACES):
                blk = g.x[node, 7 + 11 * k: 7 + 11 * (k + 1)]
                writers = face_writer.get((node, face), [])
                if len(writers) > 1:
                    fails.append(f"{nm}: face {face} of node {node} written by members {writers}")
                    continue
                exp = g.edge_attr[2 * writers[0], reorder] if writers else torch.zeros(11)
                if not torch.equal(blk, exp):
                    bad += 1
        if bad:
            fails.append(f"{nm}: {bad} node faces != attached member's edge row")
    return fails, cnt


def process(job):
    pool, model = job
    kind, gdir, cdir, fdir = G.POOLS[pool]
    fname = G.graph_file(kind)
    rec = dict(pool=pool, model=model, status="fail")
    try:
        src = os.path.join(gdir, model, fname)
        raw = open(src, "rb").read()
        rec["source"] = src
        rec["source_sha256"] = sha256_bytes(raw)
        if cdir is not None:
            cpy = os.path.join(cdir, model, fname)
            rec["copy"] = cpy
            rec["copy_sha256"] = sha256_bytes(open(cpy, "rb").read())
            if rec["copy_sha256"] != rec["source_sha256"]:
                rec["reason"] = ["second copy differs from the original graph"]
                return rec
        orig = torch.load(io.BytesIO(raw))
        frame_dir = os.path.join(fdir, model)
        moved = pool in G.PATH_MOVED
        args = G.gen_args(kind, frame_dir, orig.path, moved)
        new = G.run(kind, "fixed", args)
        if moved:
            new.path = orig.path
        fails, cnt = check_frame(pool, model, orig, new, frame_dir)
        rec.update(cnt)
        if fails:
            rec["reason"] = fails[:50]
            return rec
        out_dir = os.path.join(G.OUT_ROOT, pool, model)
        os.makedirs(out_dir, exist_ok=True)
        if cnt["changed_x_entries"] == 0 and cnt["changed_edge_entries"] == 0:
            out_bytes = raw  # nothing changed (all attributes checked equal): keep the original file
        else:
            buf = io.BytesIO()
            torch.save(new, buf)
            out_bytes = buf.getvalue()
        out = os.path.join(out_dir, fname)
        with open(out + ".tmp", "wb") as f:
            f.write(out_bytes)
        os.replace(out + ".tmp", out)
        rec["output"] = out
        rec["output_sha256"] = sha256_bytes(out_bytes)
        meta = dict(note="transposed-lookup fix: capacity columns re-generated with exact e2k lookup; "
                         "everything else bitwise identical to the source graph",
                    source_graph=src, source_sha256=rec["source_sha256"], frame_dir=frame_dir,
                    fix_commit=FIX_COMMIT, tools_commit=TOOLS_COMMIT, generator=f"structure2graph_{kind}.build_graph",
                    path_restored_from_source=moved, output_sha256=rec["output_sha256"],
                    changed_members=cnt["changed_members"], members=cnt["members"])
        with open(os.path.join(out_dir, "fix_meta.json.tmp"), "w") as f:
            json.dump(meta, f, indent=1)
        os.replace(os.path.join(out_dir, "fix_meta.json.tmp"), os.path.join(out_dir, "fix_meta.json"))
        rec["status"] = "ok"
    except Exception:
        rec["reason"] = [traceback.format_exc()[-2000:]]
    return rec


FIX_COMMIT = os.environ.get("TL_FIX_COMMIT", "")
TOOLS_COMMIT = os.environ.get("TL_TOOLS_COMMIT", "")


def _init(fix, tools):
    global FIX_COMMIT, TOOLS_COMMIT
    FIX_COMMIT, TOOLS_COMMIT = fix, tools
    torch.set_num_threads(1)


def git(*a):
    return subprocess.run(["git", "-C", G.REPO, *a], check=True, capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pools", nargs="+")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--models", default="")
    ap.add_argument("--allow-dirty", action="store_true", help="for tests only")
    a = ap.parse_args()

    dirty = git("status", "--porcelain", "--", "DataGeneration", "tools/transposed_lookup")
    if dirty and not a.allow_dirty:
        sys.exit(f"working tree not clean:\n{dirty}")
    fix = git("log", "-1", "--format=%H", "--", "DataGeneration/e2k_lookup.py")
    tools = git("rev-parse", "HEAD") + ("-dirty" if dirty else "")
    prog_dir = os.path.join(G.OUT_ROOT, "_progress")
    os.makedirs(prog_dir, exist_ok=True)
    for pool in a.pools:
        prog = os.path.join(prog_dir, f"{pool}.jsonl")
        done = set()
        if os.path.exists(prog):
            with open(prog) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # a line cut by an interruption
                    if r["status"] == "ok" and os.path.exists(r["output"]):
                        done.add(r["model"])
        models = a.models.split(",") if a.models else G.list_models(pool)
        todo = [m for m in models if m not in done]
        if a.limit:
            todo = todo[: a.limit]
        print(f"{pool}: {len(models)} frames, {len(done)} done, {len(todo)} to do; fix {fix} tools {tools}", flush=True)
        t0 = time.time()
        n_ok = n_fail = 0
        with open(prog, "a") as fp, Pool(a.workers, initializer=_init, initargs=(fix, tools),
                                          maxtasksperchild=200) as p:
            for i, rec in enumerate(p.imap_unordered(process, [(pool, m) for m in todo], chunksize=4)):
                fp.write(json.dumps(rec) + "\n")
                fp.flush()
                n_ok += rec["status"] == "ok"
                n_fail += rec["status"] != "ok"
                if rec["status"] != "ok":
                    print(f"FAIL {pool}/{rec['model']}: {rec.get('reason')}", flush=True)
                if (i + 1) % 200 == 0 or i + 1 == len(todo):
                    el = time.time() - t0
                    print(f"{pool}: {i + 1}/{len(todo)} ok {n_ok} fail {n_fail} "
                          f"{el / 60:.1f} min, eta {el / (i + 1) * (len(todo) - i - 1) / 60:.1f} min", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
