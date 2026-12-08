"""Aggregate corrected_graphs/_progress/<pool>.jsonl (check a/b results per frame) and write
<out_dir>/regenerate_summary.json; also the spot table (check d) for given frames.

usage: python summarize.py <out_dir> [pool/modelN ...]   (spot-table frames)
"""
import json
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import generators as G  # noqa: E402
from member_keys import member_keys  # noqa: E402


def summarize():
    res = {}
    for pool in G.POOLS:
        prog = os.path.join(G.OUT_ROOT, "_progress", f"{pool}.jsonl")
        if not os.path.exists(prog):
            continue
        last = {}
        for line in open(prog):
            r = json.loads(line)
            last[r["model"]] = r  # a later line (rerun) supersedes
        rows = list(last.values())
        ok = [r for r in rows if r["status"] == "ok"]
        s = dict(frames_expected=len(G.list_models(pool)), frames_recorded=len(rows), ok=len(ok),
                 failed=sorted(r["model"] for r in rows if r["status"] != "ok"))
        for k in ["members", "edges", "changed_members", "key_changed_members", "point_changed_members",
                  "stale_old_beams", "changed_edges", "changed_x_entries", "changed_edge_entries"]:
            s[k] = sum(r.get(k, 0) for r in ok)
        s["frames_changed"] = sum(r["changed_members"] > 0 for r in ok)
        s["frames_key_changed"] = sum(r["key_changed_members"] > 0 for r in ok)
        s["outputs_byte_identical_to_source"] = sum(r["output_sha256"] == r["source_sha256"] for r in ok)
        s["second_copy_checked"] = sum("copy_sha256" in r for r in ok)
        for k in ("changed_by_kind", "key_changed_by_kind"):
            agg = {}
            for r in ok:
                for kk, v in r[k].items():
                    agg[kk] = agg.get(kk, 0) + v
            s[k] = agg
        s["output_bytes"] = sum(os.path.getsize(r["output"]) for r in ok)
        s["changed_member_fraction"] = s["changed_members"] / max(s["members"], 1)
        res[pool] = s
    return res


def spot(pool_model, max_rows=8):
    pool, model = pool_model.split("/")
    kind, gdir, _, fdir = G.POOLS[pool]
    fname = G.graph_file(kind)
    old = torch.load(os.path.join(gdir, model, fname))
    new = torch.load(os.path.join(G.OUT_ROOT, pool, model, fname))
    frame = os.path.join(fdir, model)
    mn = G.EDGE_CAP[kind][0]
    rows = []
    for m, mem in enumerate(member_keys(frame)):
        if torch.equal(old.edge_attr[2 * m], new.edge_attr[2 * m]):
            continue
        rows.append(dict(frame=pool_model, edges=f"{2 * m},{2 * m + 1}", member=mem["name"], kind=mem["kind"],
                         position=mem["xy"], own_point=mem["own_points"], old_point=mem["old_points"],
                         own_key=mem["own_key"], old_key=mem["old_key"],
                         old_Mn=float(old.edge_attr[2 * m, mn]), corrected_Mn=float(new.edge_attr[2 * m, mn]),
                         old_Mn_neg=float(old.edge_attr[2 * m, mn + 1]),
                         corrected_Mn_neg=float(new.edge_attr[2 * m, mn + 1])))
    return rows[:max_rows], len(rows)


if __name__ == "__main__":
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    s = summarize()
    spots = {}
    for pm in sys.argv[2:]:
        rows, n = spot(pm)
        spots[pm] = dict(changed_members=n, rows=rows)
    with open(os.path.join(out_dir, "regenerate_summary.json"), "w") as f:
        json.dump(dict(pools=s, spot_table=spots), f, indent=1)
    print(json.dumps(s, indent=1))
