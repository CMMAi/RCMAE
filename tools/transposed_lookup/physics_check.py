"""Check c: recompute Mn / Mn_neg of every member from its OWN section, reinforcement and location.

Independent of hinges_properties.txt and of the graph generator's lookups:
  column: b, d = <inn|out>_column_size[story], fc = fc[story], rho = <inn|out>_column_r_ratio[story],
          Pn = accumulated tributary dead load at the member's own grid location, summed top-down
          over the floors above (as calculate_PH.PH_calculation does), Mn = calculate_PH.sq_col_Mn;
  beam  : b, d = <x|y>_beam_size[story], fc, (rho_top, rho_bot) = <x|y>_beam_r_ratio[story],
          (Mn_pos, Mn_neg) = calculate_PH.beam_Mn (+ flipped section).
The per-member arithmetic that turns the ratios into the e2k section and back (bar numbers and
radii, fy by fc) repeats generate_xlsx_e2k + calculate_PH; mn_beam / mn_column below
are that arithmetic.
Compares float32(recomputed) with the stored edge_attr Mn (and Mn_neg for beams) of the corrected
graph, and, for contrast, of the original graph.

usage: python physics_check.py <pool> <n_frames|all> <seed> <out_json> [--workers N]
"""
import argparse
import contextlib
import io
import json
import os
import random
import sys
from multiprocessing import Pool

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import generators as G  # noqa: E402
import calculate_PH  # noqa: E402
import generate_xlsx_e2k  # noqa: E402
from member_keys import member_keys, read_geometry  # noqa: E402

LOAD_PER_AREA = 0.10


def fy_of(fc):
    return 5000 if int(fc) >= 420 else 4200


def e2k_float(v):
    return float(str(v))


def mn_beam(b, d, fc, rho_top, rho_bot):
    b, d, fc = float(b), float(d), int(fc)
    fyl = fy_of(fc)
    area = b * d
    A_top = e2k_float(area * rho_top / 100)
    A_bot = e2k_float(area * rho_bot / 100)
    cover = 10.0
    bot_num = 5
    top_num = 2 * bot_num
    top_rebar_R = 2 * ((A_top / top_num) / np.pi) ** (1 / 2)
    bot_rebar_R = 2 * ((A_bot / bot_num) / np.pi) ** (1 / 2)
    d_top = cover + 1.27 + top_rebar_R / 2 + 5
    d_bot = d - cover - 1.27 - bot_rebar_R / 2
    top_r = ((top_rebar_R / 2) ** 2) * (np.pi) * (top_num) / (b * d_bot)
    bot_r = ((bot_rebar_R / 2) ** 2) * (np.pi) * (bot_num) / (b * d_bot)
    Mn_pos = calculate_PH.beam_Mn(b, d_top, d_bot, fc, fyl, top_r, bot_r)
    d_top_neg = d - d_bot
    d_bot_neg = d - d_top + 5 / 2
    bot_r_neg = ((top_rebar_R / 2) ** 2) * (np.pi) * (top_num) / (b * d_bot_neg)
    top_r_neg = ((bot_rebar_R / 2) ** 2) * (np.pi) * (bot_num) / (b * d_bot_neg)
    Mn_neg = calculate_PH.beam_Mn(b, d_top_neg, d_bot_neg, fc, fyl, top_r_neg, bot_r_neg)
    return Mn_pos, Mn_neg


def mn_column(b, d, fc, rho, Pn):
    fc = int(fc)
    fyl = fy_of(fc)
    num, single_area = generate_xlsx_e2k.decide_column_rebar_num_and_area(int(b), float(rho))
    single_area = e2k_float(single_area)
    R = 2 * (single_area / np.pi) ** (1 / 2)
    b, d = float(b), float(d)
    r_ratio = (((R / 2) ** 2) * (np.pi) * (2 * (num - 1) + 2 * (num - 1)) * 100) / (b * d)
    return calculate_PH.sq_col_Mn(b, fc, fyl, r_ratio, Pn)


def e2k_grids(frame_dir):
    """x_grid, y_grid, z_grid exactly as calculate_PH.PH_calculation builds them."""
    xg, yg, zg, acc = [], [], [], 0
    with open(os.path.join(frame_dir, "etabs_model.e2k"), encoding="utf-8", errors="ignore") as f:
        for line in f:
            c = line.split()
            if not c:
                continue
            if c[0] == "STORY":
                acc += float(c[3])
                zg.append(acc)
            elif c[0] == "GRID" and c[5] == '"X"':
                xg.append(float(c[7]))
            elif c[0] == "GRID" and c[5] == '"Y"':
                yg.append(float(c[7]))
    return xg, yg, zg


def check(job):
    pool, model = job
    kind, gdir, _, fdir = G.POOLS[pool]
    frame = os.path.join(fdir, model)
    fname = G.graph_file(kind)
    new = torch.load(os.path.join(G.OUT_ROOT, pool, model, fname))
    old = torch.load(os.path.join(gdir, model, fname))
    sec = os.path.join(frame, "Section")
    J = {n: json.load(open(os.path.join(sec, n + ".txt"))) for n in
         ["fc", "inn_column_size", "out_column_size", "x_beam_size", "y_beam_size",
          "inn_column_r_ratio", "out_column_r_ratio", "x_beam_r_ratio", "y_beam_r_ratio"]}
    xg, yg, zg = e2k_grids(frame)
    N = len(zg)
    trib = {}

    def Pn_at(x, y, story):
        gx = [i for i in range(len(xg)) if int(x) == int(xg[i])][-1]
        gy = [i for i in range(len(yg)) if int(y) == int(yg[i])][-1]
        acc = 0
        for f in range(N, story, -1):  # top floor down to story+1, same order as PH_calculation
            k = (gx, gy, f)
            if k not in trib:
                trib[k] = generate_xlsx_e2k.tributary_area_load(
                    gx, gy, xg, yg, zg, LOAD_PER_AREA, f"{f}F", J["x_beam_size"], J["y_beam_size"],
                    J["out_column_size"], J["inn_column_size"])
            acc += trib[k]
        return acc

    mn_col = 4 if kind == "pretrain" else 6
    res = dict(pool=pool, model=model, members=0, new_ok=0, old_ok=0, new_bad=[], changed=0, changed_new_ok=0)
    with contextlib.redirect_stdout(io.StringIO()):
        mems = member_keys(frame, read_geometry(frame))
    for m, mem in enumerate(mems):
        st = f"{mem['floor']}F"
        fc = J["fc"][st]
        if mem["kind"].endswith("column"):
            pre = "inn" if mem["kind"] == "inner_column" else "out"
            b, d = J[f"{pre}_column_size"][st]
            Mn = mn_column(b, d, fc, J[f"{pre}_column_r_ratio"][st], Pn_at(mem["xy"][0], mem["xy"][1], mem["floor"]))
            exp = torch.tensor([Mn, Mn], dtype=torch.float)
        else:
            pre = mem["kind"][0]
            b, d = J[f"{pre}_beam_size"][st]
            rt, rb = J[f"{pre}_beam_r_ratio"][st]
            exp = torch.tensor(mn_beam(b, d, fc, rt, rb), dtype=torch.float)
        cols = [mn_col, mn_col + 1]
        ok_new = torch.equal(new.edge_attr[2 * m, cols], exp)
        ok_old = torch.equal(old.edge_attr[2 * m, cols], exp)
        res["members"] += 1
        res["new_ok"] += ok_new
        res["old_ok"] += ok_old
        ch = not torch.equal(new.edge_attr[2 * m], old.edge_attr[2 * m])
        res["changed"] += ch
        res["changed_new_ok"] += ch and ok_new
        if not ok_new and len(res["new_bad"]) < 5:
            res["new_bad"].append([mem["name"], new.edge_attr[2 * m, cols].tolist(), exp.tolist()])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pool")
    ap.add_argument("n")
    ap.add_argument("seed", type=int)
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    models = G.list_models(a.pool)
    if a.n != "all":
        models = sorted(random.Random(a.seed).sample(models, int(a.n)), key=lambda s: int(s[5:]))
    with Pool(a.workers) as p:
        rows = list(p.imap_unordered(check, [(a.pool, m) for m in models], chunksize=4))
    rows.sort(key=lambda r: int(r["model"][5:]))
    tot = {k: sum(r[k] for r in rows) for k in ["members", "new_ok", "old_ok", "changed", "changed_new_ok"]}
    tot.update(pool=a.pool, frames=len(rows), seed=a.seed, frames_with_new_mismatch=sum(r["new_ok"] != r["members"] for r in rows))
    with open(a.out, "w") as f:
        json.dump(dict(summary=tot, models=models, rows=rows), f, indent=0)
    print(json.dumps(tot))


if __name__ == "__main__":
    main()
