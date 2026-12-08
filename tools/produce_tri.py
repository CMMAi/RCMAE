"""Production of the static labels with the INVERTED-TRIANGLE lateral load.
Local and HPC: paths come from the environment (defaults = local Windows paths):
  TRI_GEN  DataGeneration folder (default: DataGeneration/ of this repository)
  TRI_RAW  data root with full_static_1 / full_ph_2_static (outputs go next to them)
  TRI_GM   ground-motion folder for new 15F frames (copied into each frame as main_static does)

jobs (output folders are NEW, suffix _tri; nothing is ever deleted; sources are only read):
  lin-relabel : full_static_1/modelN    -> full_static_1_tri/modelN
                run(ph=False, lateral="triangle"), F_total = stored x_load / y_load (load control)
  lin-gen15   : 200 new 15F frames      -> ood15F_static_linear_tri
  nl-relabel  : full_ph_2_static/modelN -> full_ph_2_static_tri/modelN
                OpenSees_pushover.run(pattern="triangle"): gravity + beam-hinge fix + displacement
                control to theta * H, theta ~ U[0.5, 2.0] % seeded by 'full_ph_2_static/modelN'
                (the same theta as the roof-loaded version); load.txt = actual totals,
                load_reference.txt = original totals, pushover.json
  nl-gen15    : 150 new 15F frames      -> ood15F_static_nonlinear_tri (key '<out folder>/<frame folder>')
gen15: frame k = sampling 'uniform', count k, num N; a failed attempt keeps its folder and the next
attempt is a NEW random frame + load in modelK_retryR (as main_static), up to --max-retry.
Every frame runs in its own spawned process; nonlinear frames have a wall-clock limit inside the
analysis (--max-seconds, default 1800 s -> failed 'timeout') and a hard kill at max-seconds + 600 s.
A failed relabel frame is recorded and later dropped (policy a). Resumable: <out>/_progress.jsonl.

usage (from the repository root):
  python tools/produce_tri.py lin-relabel --workers 3
  python tools/produce_tri.py lin-gen15  --n 200 --workers 3
  python tools/produce_tri.py nl-relabel --workers 32
  python tools/produce_tri.py nl-gen15   --n 150 --workers 32
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import shutil
import sys
import time

sys.dont_write_bytecode = True
GEN = os.environ.get("TRI_GEN", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "DataGeneration"))
RAW = os.environ.get("TRI_RAW", "/path/to/raw_frames")
GM_DIR = os.environ.get("TRI_GM", "/path/to/ground_motion/scaled/"
                        "GroundMotions_World_non_pulse_processed_100DBE_scaled")
kN = 101.9716
LPA = BLPA = 0.10
THETA = (0.005, 0.020)
GRAPH = "structure_graph_NodeAsNode_static.pt"
JOBS = {
    "lin-relabel": dict(ph=False, src="full_static_1", out="full_static_1_tri"),
    "lin-gen15": dict(ph=False, out="ood15F_static_linear_tri", n=200, load=(50, 200)),
    "nl-relabel": dict(ph=True, src="full_ph_2_static", out="full_ph_2_static_tri"),
    "nl-gen15": dict(ph=True, out="ood15F_static_nonlinear_tri", n=150, load=(10000, 50000)),
}


def build_frame(tar, sampling, count, num):
    """structure + e2k + plastic hinges, the calls of main_static.generate_superstruc_and_files."""
    import design_space
    import calculate_PH
    import generate_structure as GS
    import generate_xlsx_e2k
    GS.assign_ground_motion(tar, GM_DIR)
    (x_g, y_g, z_g, fc, x_b_s, y_b_s, o_c_s, i_c_s, x_b_r_r, y_b_r_r, o_c_r_r, i_c_r_r) = GS.decide_Structure_frame(
        [15], [2, 3, 4, 5], [600, 800, 1000], design_space.fc, design_space.column_size,
        design_space.column_reinforcement_ratio, design_space.beam_size, design_space.beam_reinforcement_ratio,
        tar, "fixed", num, count, sampling)
    (_, _, _, x_b_d, y_b_d, i_c_d, o_c_d, *_rest) = GS.generate_Structure_frame(x_g, y_g, z_g, tar, end_2_ph_per=5,
                                                                              col_ph_per=1 / 2)
    generate_xlsx_e2k.generate_e2k_files(tar, x_g, y_g, z_g, fc, x_b_s, y_b_s, o_c_s, i_c_s, x_b_r_r, y_b_r_r,
                                         o_c_r_r, i_c_r_r, x_b_d, y_b_d, i_c_d, o_c_d, LPA, BLPA)
    calculate_PH.PH_calculation(tar, tar + "/etabs_model.e2k", tar + "/Section/out_column_size.txt",
                                tar + "/Section/inn_column_size.txt", tar + "/Section/x_beam_size.txt",
                                tar + "/Section/y_beam_size.txt", LPA)
    return [len(x_g) - 1, len(y_g) - 1, len(z_g) - 1]


def write_load(tar, lo, hi):
    import numpy as np
    x = random.choice(np.linspace(lo, hi, num=100))
    y = random.choice(np.linspace(lo, hi, num=100))
    os.makedirs(tar + "/static", exist_ok=True)
    with open(tar + "/static/load.txt", "w") as f:
        f.write(f"x_load: {x}(kN)\n")
        f.write(f"y_load: {y}(kN)\n")


def worker(task, result_file, max_seconds):
    """one frame in its own process; writes result_file (json)."""
    if GEN not in sys.path:
        sys.path.insert(0, GEN)
    rec = dict(task)
    t0 = time.perf_counter()
    try:
        job, out, name = task["job"], task["out"], task["name"]
        tar = f"{out}/{name}"
        if os.path.exists(tar):
            raise RuntimeError("target folder exists (earlier crashed run?) - inspect by hand")
        if "src" in task:
            shutil.copytree(task["src"], tar, ignore=shutil.ignore_patterns("Results", "*.pt"))
        else:
            import numpy as np
            random.seed(task["seed"])
            np.random.seed(task["seed"])
            rec["grid"] = build_frame(tar, task["sampling"], task["count"], task["num"])
            write_load(tar, *JOBS[job]["load"])
        if JOBS[job]["ph"]:
            import OpenSees_pushover as P
            info = P.run(tar, task["key"], theta=P.draw_theta(task["key"], THETA), load_per_area=LPA,
                         base_load_per_area=BLPA, pattern="triangle", max_seconds=max_seconds)
            rec.update(ok=info["ok"], theta=info["theta"], lam=info.get("lam"), controlled_dir=info["controlled_dir"],
                       fallbacks=info["fallbacks"], failed_at=info.get("failed_at"),
                       max_drift_storey_over_n=info.get("max_drift_storey_over_n"))
        else:
            import OpenSees_static_ana as OSA
            lines = open(tar + "/static/load.txt").readlines()
            xl, yl = (float(l.split(": ")[1].split("(")[0]) * kN for l in lines[:2])
            OSA.run(tar, xl, yl, BLPA, LPA, False, lateral="triangle")
            rec["ok"] = os.path.exists(tar + "/Results/finish_static.txt")
        if rec["ok"]:
            import structure2graph_static as S2G
            import torch
            data = S2G.build_graph((out, name, None, BLPA, LPA, 1 / 2))
            torch.save(data, os.path.join(data.path, GRAPH))
    except Exception as e:  # noqa: BLE001
        rec.update(ok=False, error=repr(e))
    rec["t"] = round(time.perf_counter() - t0, 2)
    with open(result_file, "w") as f:
        json.dump(rec, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=list(JOBS))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-retry", type=int, default=5)
    ap.add_argument("--max-seconds", type=float, default=1800.0)
    ap.add_argument("--seed", type=int, default=153000)
    a = ap.parse_args()
    J = JOBS[a.job]
    out = f"{RAW}/{J['out']}"
    os.makedirs(out + "/_results", exist_ok=True)
    prog = f"{out}/_progress.jsonl"
    recs = [json.loads(l) for l in open(prog)] if os.path.exists(prog) else []
    done = {r["model"] for r in recs}
    tried = {}
    for r in recs:
        tried.setdefault(r["model"], []).append(r)
    queue = []
    if "src" in J:
        names = sorted((x for x in os.listdir(f"{RAW}/{J['src']}") if x.startswith("model")), key=lambda x: int(x[5:]))
        for x in names:
            if x not in done:
                queue.append(dict(job=a.job, out=out, name=x, model=x, src=f"{RAW}/{J['src']}/{x}",
                                  key=f"{J['src']}/{x}", attempt=0))
    else:
        n = a.n or J["n"]
        for k in range(n):
            m = f"model{k + 1}"
            prev = tried.get(m, [])
            if any(r.get("ok") for r in prev) or len(prev) > a.max_retry:
                continue
            att = len(prev)  # resume after earlier failed attempts (their folders are kept)
            t = dict(job=a.job, out=out, name=m, model=m, k=k, attempt=att, key=f"{J['out']}/{m}",
                     sampling="uniform", count=k, num=n, seed=a.seed + 1000 * k)
            if att:
                t.update(name=f"{m}_retry{att}", key=f"{J['out']}/{m}_retry{att}", sampling="random", count=1, num=1,
                         seed=a.seed + 1000 * k + att)
            queue.append(t)
    if a.limit is not None:
        queue = queue[: a.limit]
    print(f"{a.job}: {len(done)} done, {len(queue)} queued -> {out}", flush=True)
    ctx = mp.get_context("spawn")
    hard = (a.max_seconds + 600) if J["ph"] else None
    running = []  # (process, task, result file, start)
    with open(prog, "a") as plog:
        while queue or running:
            while queue and len(running) < a.workers:
                task = queue.pop(0)
                rf = f"{out}/_results/{task['name']}.json"
                p = ctx.Process(target=worker, args=(task, rf, a.max_seconds if J["ph"] else None))
                p.start()
                running.append((p, task, rf, time.time()))
            time.sleep(1.0)
            still = []
            for p, task, rf, t0 in running:
                if p.is_alive():
                    if hard is not None and time.time() - t0 > hard:
                        p.kill()
                        p.join()
                        rec = dict(task, ok=False, failed_at="killed (hard timeout)", t=round(time.time() - t0, 1))
                    else:
                        still.append((p, task, rf, t0))
                        continue
                else:
                    p.join()
                    rec = json.load(open(rf)) if os.path.exists(rf) else dict(task, ok=False,
                                                                              error=f"no result (exit {p.exitcode})")
                if not rec.get("ok") and "src" not in task and task["attempt"] < a.max_retry:
                    nxt = dict(task, attempt=task["attempt"] + 1, sampling="random", count=1, num=1,
                               seed=a.seed + 1000 * task["k"] + task["attempt"] + 1)
                    nxt["name"] = f"model{task['k'] + 1}_retry{nxt['attempt']}"
                    nxt["key"] = f"{J['out']}/{nxt['name']}"
                    queue.insert(0, nxt)
                    rec["retry_scheduled"] = nxt["name"]
                plog.write(json.dumps(rec) + "\n")
                plog.flush()
                print(json.dumps({k: rec.get(k) for k in ("name", "ok", "t", "failed_at", "error", "theta", "lam")}),
                      flush=True)
            running = still


if __name__ == "__main__":
    main()
