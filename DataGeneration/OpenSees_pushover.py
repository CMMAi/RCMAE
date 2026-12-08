"""Displacement-controlled pushover for the nonlinear static labels (new module; the existing
OpenSees_static_ana is not changed).

Model : generate_OP(..., beam_hinge_fix=True) (beam hinges in strong-axis bending, x-beam sign fix),
        gravity stage OpenSees_static_ana.apply_gravity (tributary load = nodal mass * g, load
        control, loadConst -time 0).
Push  : reference pattern = the roof boundary loading of OpenSees_static_ana.run(roof_fix=True)
        (x_ref / len(y_grid) at the x = max boundary roof nodes, y_ref / len(x_grid) at the y = max
        boundary roof nodes, ratio x_ref : y_ref from static/load.txt held fixed).
        DisplacementControl on the roof master node, DOF of the direction with the larger
        reference force, to target = theta * roof height in `steps` equal increments. A failed step
        is retried with NewtonLineSearch, KrylovNewton, ModifiedNewton, then split in halves (up
        to MAX_HALVINGS levels, each sub-step with the same fallbacks). Every fallback is counted.
Label : the responses at the final step, written in the same CSV format as OpenSees_static_ana.
Files written by run() into the frame folder (a COPY, never a source pool):
        Results/static_ana/*.csv, Results/finish_static.txt (success only), static/pushover.json,
        static/load_reference.txt (original reference loads, written once) and static/load.txt
        rewritten with the ACTUAL lateral forces at the final step (lambda * reference, kN), which
        structure2graph_static reads as x_load / y_load.
"""
import hashlib
import json
import math
import os
import random
import shutil
import time

import openseespy.opensees as op
import pandas as pd

import generate_OpenSees
import OpenSees_static_ana as OSA

kN = 101.9716  # kgf per kN, as in main_static / structure2graph_static
THETA_RANGE = (0.005, 0.030)
DEFAULT_STEPS = 1000
FALLBACKS = (("NewtonLineSearch", 0.8), ("KrylovNewton",), ("ModifiedNewton",))
MAX_HALVINGS = 6
LATERAL_TAG = 2
K0 = 1e13  # elastic stiffness of the hinge materials (generate_OpenSees.OP_materials)
# sanity limits: a fallback algorithm can "converge" to a diverged state (seen: lambda ~ -1e17,
# roof displacement ~ 1e21 cm). Such a step, a final lambda <= 0 (strength completely lost) or a
# final base-reaction / applied-force mismatch makes the frame fail.
LAMBDA_MAX = 10.0
EQ_TOL = 1e-6


def draw_theta(key, theta_range=THETA_RANGE):
    """Deterministic target roof drift ratio for a frame key (e.g. 'full_ph_2_static/model12')."""
    seed = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16)
    return random.Random(seed).uniform(*theta_range)


def _grid(tar_dir, axis):
    return [float(v) for v in open(f"{tar_dir}/Structure/{axis}_grid.txt").read().split(" ") if v != ""]


def _json(tar_dir, name):
    with open(f"{tar_dir}/Structure/{name}.txt", newline="") as f:
        return json.load(f)


def read_load_file(path):
    """(x, y) in kgf from a load.txt ('x_load: v(kN)' lines; kgf if the unit is not kN)."""
    lines = open(path).readlines()
    out = []
    for line in lines[:2]:
        v = float(line.split(": ")[1].split("(")[0])
        out.append(v * kN if "kN" in line else v)
    return tuple(out)


def lateral_reference(tar_dir, x_ref, y_ref):
    """{node name: [Fx, Fy]} on the true roof, as OpenSees_static_ana.run(roof_fix=True)."""
    x_grid, y_grid, z_grid = (_grid(tar_dir, a) for a in "xyz")
    floor = len(z_grid)
    ref = {}
    for j in range(len(y_grid)):
        ref.setdefault(f"N_{floor}_{len(x_grid) - 1}_{j}_000", [0.0, 0.0])[0] = x_ref / len(y_grid)
    for i in range(len(x_grid)):
        ref.setdefault(f"N_{floor}_{i}_{len(y_grid) - 1}_000", [0.0, 0.0])[1] = y_ref / len(x_grid)
    return ref


def record_results(tar_dir):
    """Result tables from the live domain, built exactly like OpenSees_static_ana.run_static_analysis."""
    node_dict = _json(tar_dir, "ph_node")
    master = _json(tar_dir, "m_node")
    master_disp = {m: list(op.nodeDisp(v[3]))[:2] for m, v in master.items()}
    node_disp = {n: list(op.nodeDisp(int(v[0])))[:2] for n, v in node_dict.items() if n.split("_")[-1] == "000"}
    tables = {}
    for key, fname, unique in (("out_column_force", "outer_column", True), ("inn_column_force", "inner_column", True),
                               ("x_beam_force", "x_beam", False), ("y_beam_force", "y_beam", False)):
        tags = []
        for v in _json(tar_dir, fname).values():
            t = int(v[6])
            if not unique or t not in tags:
                tags.append(t)
        df = pd.DataFrame(columns=["dof"] + [str(t) for t in tags])
        df["dof"] = [1, 2, 3, 4, 5, 6]
        for t in tags:
            f = op.eleResponse(t, "force")
            df[str(t)] = [f[0], f[1], f[2], f[3], f[4], f[5]]
        tables[key] = df
    m = pd.DataFrame.from_dict(master_disp, orient="index", columns=["x_disp", "y_disp"])
    m.index.name = "master_node"
    tables["master_node_disp"] = m.reset_index()
    n = pd.DataFrame.from_dict(node_disp, orient="index", columns=["x_disp", "y_disp"])
    n.index.name = "node"
    tables["node_disp"] = n.reset_index()
    return tables


def write_results(tar_dir, tables):
    d = tar_dir + "/Results/static_ana"
    os.makedirs(d, exist_ok=True)
    for key, df in tables.items():
        df.to_csv(f"{d}/{key}.csv", index=False)


def hinge_elements(tar_dir):
    """[(tag, 'B'|'C', storey floor index)] of every zeroLength hinge (members' parts 1 and 3)."""
    out = []
    for fname, kind in (("x_beam_w_ph", "B"), ("y_beam_w_ph", "B"), ("outer_column_w_ph", "C"),
                        ("inner_column_w_ph", "C")):
        for name, v in _json(tar_dir, fname).items():
            p = name.split("_")
            if p[-1] in ("1", "3"):
                out.append((int(v[0]), kind, int(p[1])))
    return out


def yielded(hinges):
    """hinges whose ModIMK tangent (dir 5 or 6) dropped below K0 / 10."""
    return [h for h in hinges
            if any(op.eleResponse(h[0], "material", str(d), "tangent")[0] < K0 / 10 for d in (5, 6))]


def _set_solver():
    op.system("UmfPack")
    op.constraints("Transformation")
    op.numberer("RCM")
    op.test("EnergyIncr", 1e-8, 200)
    op.algorithm("Newton", 200)


class AnalysisTimeout(Exception):
    pass


def _check(deadline):
    if deadline is not None and time.perf_counter() > deadline:
        raise AnalysisTimeout()


def _step(node, dof, du, depth, used, deadline=None):
    _check(deadline)
    op.integrator("DisplacementControl", node, dof, du)
    if op.analyze(1) == 0:
        return True
    for alg in FALLBACKS:
        _check(deadline)
        op.algorithm(*alg)
        ok = op.analyze(1) == 0
        op.algorithm("Newton", 200)
        if ok:
            used[alg[0]] = used.get(alg[0], 0) + 1
            return True
    if depth >= MAX_HALVINGS:
        return False
    used[f"halving_{depth + 1}"] = used.get(f"halving_{depth + 1}", 0) + 1
    return (_step(node, dof, du / 2, depth + 1, used, deadline)
            and _step(node, dof, du / 2, depth + 1, used, deadline))


def run_pushover(tar_dir, x_ref, y_ref, theta, load_per_area=0.1, base_load_per_area=0.1,
                 steps=DEFAULT_STEPS, yield_every=10, pattern="roof", max_seconds=None):
    """Build, gravity, push. Returns an info dict.
    pattern "roof" (default): roof boundary reference loads (lateral_reference).
    pattern "triangle": inverted-triangle reference forces at the level master nodes
        (OpenSees_static_ana.triangle_level_forces with totals x_ref, y_ref).
    max_seconds: wall-clock limit of the lateral stage, checked before every analyze call; when
        exceeded the frame fails (failed_at 'timeout ...'). None = no limit."""
    if pattern not in ("roof", "triangle"):
        raise ValueError(f"pattern must be 'roof' or 'triangle', got {pattern!r}")
    t0 = time.perf_counter()
    z_grid = _grid(tar_dir, "z")
    H = z_grid[-1] - z_grid[0]
    ctrl = "X" if x_ref >= y_ref else "Y"
    dof = 1 if ctrl == "X" else 2
    target = theta * H
    info = dict(theta=theta, roof_height=H, target_disp=target, controlled_dir=ctrl, x_ref_kgf=x_ref, y_ref_kgf=y_ref,
                steps=steps, fallbacks={}, ok=False, pattern=pattern, max_seconds=max_seconds)
    op.wipe()
    generate_OpenSees.generate_OP(tar_dir, load_per_area, base_load_per_area, "no", "no", "no", beam_hinge_fix=True)
    node_dict = _json(tar_dir, "ph_node")
    grav = OSA.gravity_nodal_loads(tar_dir, load_per_area, base_load_per_area)
    info["gravity_total_kgf"] = sum(grav.values())
    if OSA.apply_gravity(node_dict, grav) != 0:
        info["failed_at"] = "gravity"
        info["time"] = time.perf_counter() - t0
        return info
    roof = int(_json(tar_dir, "m_node")[f"M_{len(z_grid)}"][3])
    op.timeSeries("Linear", LATERAL_TAG)
    op.pattern("Plain", LATERAL_TAG, LATERAL_TAG)
    if pattern == "roof":
        ref = lateral_reference(tar_dir, x_ref, y_ref)
        for name in node_dict:  # node order as in OpenSees_static_ana
            if name in ref:
                op.load(int(node_dict[name][0]), ref[name][0], ref[name][1], 0.0, 0.0, 0.0, 0.0)
    else:
        levels = OSA.triangle_level_forces(tar_dir, x_ref, y_ref, load_per_area, base_load_per_area)
        for name, (tag, fx, fy, wj, hj) in levels.items():
            op.load(tag, fx, fy, 0.0, 0.0, 0.0, 0.0)
        info["level_forces_ref"] = {name: [fx, fy, wj, hj] for name, (tag, fx, fy, wj, hj) in levels.items()}
    masters = [(int(v[3]), int(k.split("_")[1])) for k, v in _json(tar_dir, "m_node").items()]
    masters.sort(key=lambda t: t[1])
    _set_solver()
    du = target / steps
    op.integrator("DisplacementControl", roof, dof, du)
    op.analysis("Static")
    hinges = hinge_elements(tar_dir)
    first = {"B": None, "C": None}
    curve = []
    y = []
    level_disp = [[0.0, 0.0] for _ in masters]
    deadline = None if max_seconds is None else time.perf_counter() + max_seconds
    for k in range(1, steps + 1):
        try:
            ok = _step(roof, dof, du, 0, info["fallbacks"], deadline)
        except AnalysisTimeout:
            info["failed_at"] = f"timeout at step {k}"
            info["timeout"] = True
            break
        if not ok:
            info["failed_at"] = f"step {k}"
            break
        level_disp = [op.nodeDisp(t)[:2] for t, _ in masters]
        u = op.nodeDisp(roof)
        lam_k = op.getLoadFactor(LATERAL_TAG)
        if not (math.isfinite(lam_k) and abs(lam_k) <= LAMBDA_MAX and all(math.isfinite(v) for v in u[:2])
                and max(abs(u[0]), abs(u[1])) <= 10 * target):
            info["failed_at"] = f"diverged at step {k}"
            break
        curve.append([u[0], u[1], op.getLoadFactor(LATERAL_TAG)])
        if k % yield_every == 0 or k == steps:
            y = yielded(hinges)
            for kind in ("B", "C"):
                if first[kind] is None and any(h[1] == kind for h in y):
                    first[kind] = u[dof - 1] / H
    else:
        info["ok"] = True
    if info["ok"]:
        lam_end = op.getLoadFactor(LATERAL_TAG)
        op.reactions()
        R = [0.0, 0.0]
        for name, v in node_dict.items():
            if name.split("_")[1] == "1":
                r = op.nodeReaction(int(v[0]))
                R[0] += r[0]
                R[1] += r[1]
        eq = max(abs(R[0] + lam_end * x_ref) / abs(lam_end * x_ref) if x_ref else 0.0,
                 abs(R[1] + lam_end * y_ref) / abs(lam_end * y_ref) if y_ref else 0.0) if lam_end else float("inf")
        info["final_eq_rel"] = eq
        if lam_end <= 0:
            info.update(ok=False, failed_at="lambda <= 0 at the target")
        elif not eq <= EQ_TOL:
            info.update(ok=False, failed_at=f"equilibrium check {eq:.1e}")
    # values of the last converged step (after a failed step the domain holds the diverged trial)
    if curve:
        lam, u = curve[-1][2], curve[-1][:2]
    else:
        lam, u = 0.0, [0.0, 0.0]
    info.update(
        lam=lam, x_applied_kgf=lam * x_ref, y_applied_kgf=lam * y_ref, roof_disp=[u[0], u[1]],
        final_drift=u[dof - 1] / H, first_beam_yield_drift=first["B"], first_col_yield_drift=first["C"],
        n_hinges_beam=sum(h[1] == "B" for h in hinges), n_hinges_col=sum(h[1] == "C" for h in hinges),
        yielded_beam=sum(h[1] == "B" for h in y), yielded_col=sum(h[1] == "C" for h in y),
        yielded_col_storeys=sorted({h[2] for h in y if h[1] == "C"}),
        yield_counts_at_step=len(curve) - len(curve) % yield_every if not info["ok"] else len(curve),
        curve=curve, time=time.perf_counter() - t0,
    )
    # interstorey drift ratios in the controlled direction at the last converged step
    prev_u, prev_z, drifts = 0.0, z_grid[0], []
    for (t, f), d in zip(masters, level_disp):
        z = z_grid[f - 1]
        drifts.append((d[dof - 1] - prev_u) / (z - prev_z))
        prev_u, prev_z = d[dof - 1], z
    info["storey_drifts"] = drifts
    imax = max(range(len(drifts)), key=lambda i: abs(drifts[i]))
    info["max_drift_storey"] = imax + 1
    info["max_drift_storey_over_n"] = (imax + 1) / len(drifts)
    return info


def run(tar_dir, key, theta=None, load_per_area=0.1, base_load_per_area=0.1, steps=DEFAULT_STEPS,
        pattern="roof", max_seconds=None):
    """Pushover of one frame folder (a copy). key seeds theta when theta is None.
    pattern / max_seconds: see run_pushover (defaults = previous behaviour)."""
    ref_file = tar_dir + "/static/load_reference.txt"
    if not os.path.exists(ref_file):
        shutil.copyfile(tar_dir + "/static/load.txt", ref_file)
    x_ref, y_ref = read_load_file(ref_file)
    theta = draw_theta(key) if theta is None else theta
    info = run_pushover(tar_dir, x_ref, y_ref, theta, load_per_area, base_load_per_area, steps,
                        pattern=pattern, max_seconds=max_seconds)
    info["key"] = key
    if info["ok"]:
        write_results(tar_dir, record_results(tar_dir))
        with open(tar_dir + "/static/load.txt", "w") as f:
            f.write(f"x_load: {info['x_applied_kgf'] / kN}(kN)\n")
            f.write(f"y_load: {info['y_applied_kgf'] / kN}(kN)\n")
        with open(tar_dir + "/Results/finish_static.txt", "w") as f:
            f.write("finish static analysis (pushover)\n")
            f.write(f"x_load: {info['x_applied_kgf']}(kgf)\n")
            f.write(f"y_load: {info['y_applied_kgf']}(kgf)\n")
            f.write(f"theta: {theta}, controlled: {info['controlled_dir']}, lambda: {info['lam']}\n")
    with open(tar_dir + "/static/pushover.json", "w") as f:
        json.dump(info, f)
    return info
