"""Opt-in roof_fix (lateral loads at the true roof) and beam_hinge_fix (beam ModIMK hinges on the
strong-axis bending DOF). Defaults must leave the static, modal and NRHA model bit-identical to the
code before these flags (BASELINE). Uses copies of stored frames; skipped when the pools are absent.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import types

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "DataGeneration"))
op = pytest.importorskip("openseespy.opensees")
import generate_OpenSees  # noqa: E402
import OpenSees_static_ana as OSA  # noqa: E402

BASELINE = "bbc7c56"  # gravity option, before roof_fix / beam_hinge_fix
LIN = "/path/to/raw_frames/full_static_1/model500"  # 2x2 bays, 11 stories
NL = "/path/to/raw_frames/full_ph_2_static/model174"  # 2x2 bays, 14 stories
KN = 101.9716
K0 = 1e13
CSVS = ["node_disp", "master_node_disp", "out_column_force", "inn_column_force", "x_beam_force", "y_beam_force"]

pytestmark = pytest.mark.skipif(not (os.path.isdir(LIN) and os.path.isdir(NL)), reason="raw pools not available")


def copy(src, tmp_path, name):
    dst = tmp_path / name
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("Results", "*.pt"))
    return str(dst).replace("\\", "/")


def loads(tar):
    lines = open(tar + "/static/load.txt").readlines()
    return [float(l.split(": ")[1].split("(")[0]) * KN for l in lines[:2]]


def J(tar, f):
    return json.load(open(f"{tar}/Structure/{f}.txt"))


def old_module(name, deps=None):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{BASELINE}:DataGeneration/{name}.py"], check=True,
                             capture_output=True).stdout.decode("utf-8")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git / baseline commit not available")
    m = types.ModuleType(f"baseline_{name}")
    m.__dict__.update(deps or {})
    exec(compile(src, f"<{BASELINE}:{name}.py>", "exec"), m.__dict__)
    for k, v in (deps or {}).items():
        setattr(m, k, v)
    return m


class Recorder:
    """forwards to openseespy and records every call (name, args)"""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        f = getattr(op, name)

        def g(*a, **k):
            self.calls.append((name, a, tuple(sorted(k.items()))))
            return f(*a, **k)

        return g


def record_build(mod, tar, **kw):
    rec = Recorder()
    mod.op = rec
    try:
        mod.generate_OP(tar, 0.1, 0.1, "no", "no", "no", **kw)
    finally:
        mod.op = op
    return rec.calls


def test_default_model_build_identical_op_calls(tmp_path):
    """The NRHA / modal / static nonlinear model = generate_OP: same openseespy calls as BASELINE."""
    tar = copy(NL, tmp_path, "nl")
    old = old_module("generate_OpenSees")
    a = record_build(generate_OpenSees, tar)
    b = record_build(old, tar)
    assert a == b and len(a) > 1000
    c = record_build(generate_OpenSees, tar, beam_hinge_fix=True)
    diff = [(x, y) for x, y in zip(a, c) if x != y]
    assert len(a) == len(c) and diff
    assert all(x[0] == "element" and x[1][0] == "zeroLength" and str(x[1][1]).startswith("8") for x, y in diff)


@pytest.mark.parametrize("ph", [True, False])
def test_default_modal_report_identical(tmp_path, ph):
    src = NL if ph else LIN
    old = old_module("generate_OpenSees")
    out = []
    for mod, name in ((generate_OpenSees, "new"), (old, "old")):
        tar = copy(src, tmp_path, name)
        op.wipe()
        if ph:
            mod.generate_OP(tar, 0.1, 0.1, "no", "yes", "no")
        else:
            mod.generate_OP_no_PH(tar, 0.1, 0.1, "yes", "no")
        out.append(open(tar + "/Results/ModalAnalysisReport.txt").read())
    # The report is not byte-reproducible even for the same code (checked, new vs new): ARPACK
    # flips eigenvector signs (sign of the participation factors) and entries that are ~1e-9 of the
    # largest one in their table (numerical zeros) drift in the 5th digit. Compare token by token,
    # sign removed, numbers within rel 1e-4 or abs 1e-3; the openseespy call test above proves the
    # model itself is identical.
    ta, tb = [[re.sub(r"^-(?=\d)", "", w) for w in t.split()] for t in out]
    assert len(ta) == len(tb) and len(ta) > 100
    for x, y in zip(ta, tb):
        try:
            fx, fy = float(x), float(y)
        except ValueError:
            assert x == y
            continue
        assert fx == pytest.approx(fy, rel=1e-4, abs=1e-3)
    assert "PERIOD" in out[0].upper()


@pytest.mark.parametrize("ph", [False, True])
def test_default_static_csv_identical(tmp_path, ph):
    src = NL if ph else LIN
    old_go = old_module("generate_OpenSees")
    old_osa = old_module("OpenSees_static_ana", {"generate_OpenSees": old_go})
    a, b = copy(src, tmp_path, "new"), copy(src, tmp_path, "old")
    xl, yl = loads(src)
    OSA.run(a, xl, yl, 0.1, 0.1, ph)
    old_osa.run(b, xl, yl, 0.1, 0.1, ph)
    for f in CSVS + ["../finish_static"]:
        ext = ".txt" if f.startswith("..") else ".csv"
        pa, pb = f"{a}/Results/static_ana/{f}{ext}", f"{b}/Results/static_ana/{f}{ext}"
        assert open(pa, "rb").read() == open(pb, "rb").read(), f


def test_roof_fix_loads_top_z_and_story_shear(tmp_path):
    tar = copy(LIN, tmp_path, "lin")
    xl, yl = loads(tar)
    OSA.run(tar, xl, yl, 0.1, 0.1, False, roof_fix=True)
    assert "roof_fix: lateral loads at node floor 12" in open(tar + "/Results/finish_static.txt").read()
    nodes = J(tar, "ph_node")
    ztop = max(float(v[3]) for v in nodes.values())
    # top story (floor 11 -> 12) columns carry the whole lateral load (zero in the original setting)
    top = [int(v[6]) for f in ("outer_column", "inner_column") for k, v in J(tar, f).items() if k.split("_")[1] == "11"]
    V = np.sum([op.eleResponse(t, "force")[:2] for t in top], axis=0)
    assert abs(V[0]) == pytest.approx(xl, rel=1e-9) and abs(V[1]) == pytest.approx(yl, rel=1e-9)
    nz = len(open(tar + "/Structure/z_grid.txt").read().split())
    assert all(float(nodes[k][3]) == ztop for k in nodes if k.startswith(f"N_{nz}_") and k.endswith("_000"))


def test_beam_hinge_fix_needs_nonlinear(tmp_path):
    tar = copy(LIN, tmp_path, "lin")
    with pytest.raises(ValueError):
        OSA.run(tar, 1.0, 1.0, 0.1, 0.1, False, beam_hinge_fix=True)


def beam_hinges(tar):
    out = []
    for f in ("x_beam_w_ph", "y_beam_w_ph"):
        d = J(tar, f)
        for k, v in d.items():
            num = k.split("_")[-1]
            if num in ("1", "3"):
                out.append((int(v[0]), int(d[k[:-1] + "2"][0]), num))
    return out


def hinge_vs_elastic(tar):
    """hinge dir-5 moment vs the adjacent elastic beam end moment (local My, sagging positive:
    +My at end i, -My at end j). Returns (n, sign agree, magnitude agree, max |M dir 6|)."""
    n = agree = mag = 0
    m6 = 0.0
    for tag, mid, num in beam_hinges(tar):
        lf = op.eleResponse(mid, "localForce")
        sag = lf[4] if num == "1" else -lf[10]
        bf = op.eleResponse(tag, "basicForce")
        m6 = max(m6, abs(bf[5]))
        if abs(sag) < 1.0:
            continue
        n += 1
        agree += np.sign(bf[4]) == np.sign(sag)
        mag += abs(abs(bf[4]) - abs(sag)) <= 1e-6 * abs(sag)
    return n, agree, mag, m6


def yielded(tar, tags, dirs=(5, 6)):
    return sum(any(op.eleResponse(t, "material", str(d), "tangent")[0] < K0 / 10 for d in dirs) for t in tags)


def lateral(tar, nodes, factor_steps):
    xl, yl = loads(tar)
    nz = len(open(tar + "/Structure/z_grid.txt").read().split())
    nx = len(open(tar + "/Structure/x_grid.txt").read().split())
    ny = len(open(tar + "/Structure/y_grid.txt").read().split())
    op.timeSeries("Linear", 5)
    op.pattern("Plain", 5, 5)
    lat = {}
    for j in range(ny):
        lat.setdefault(f"N_{nz}_{nx - 1}_{j}_000", [0.0, 0.0])[0] = xl / ny
    for i in range(nx):
        lat.setdefault(f"N_{nz}_{i}_{ny - 1}_000", [0.0, 0.0])[1] = yl / nx
    for k, (a, b) in lat.items():
        op.load(int(nodes[k][0]), a, b, 0, 0, 0, 0)
    op.system("UmfPack")
    op.constraints("Transformation")
    op.numberer("RCM")
    op.test("EnergyIncr", 1e-8, 200)
    op.algorithm("Newton", 200)
    op.integrator("LoadControl", 0.001)
    op.analysis("Static")
    return op.analyze(factor_steps)


@pytest.mark.parametrize("fix", [True, False])
def test_beam_hinge_dof_gravity_and_lateral(tmp_path, fix):
    """Bending of both beam directions goes through zeroLength dir 5 (rotation about local y), never
    dir 6. With the fix the ModIMK material sits there with sagging -> + (Mn_pos) for x and y beams,
    and beam hinges yield under the lateral load; without it none of them can."""
    tar = copy(NL, tmp_path, "nl")
    op.wipe()
    generate_OpenSees.generate_OP(tar, 0.1, 0.1, "no", "no", "no", beam_hinge_fix=fix)
    nodes = J(tar, "ph_node")
    assert OSA.apply_gravity(nodes, OSA.gravity_nodal_loads(tar, 0.1, 0.1)) == 0
    tags = [t for t, _, _ in beam_hinges(tar)]
    n, agree, mag, m6 = hinge_vs_elastic(tar)
    assert n == len(tags) and mag == n and m6 < 1e-6
    if fix:
        assert agree == n  # sagging positive for every hinge
    else:
        assert 0 < agree < n  # original x-beam orientation: sign reversed on x beams
    assert yielded(tar, tags) == 0
    assert lateral(tar, nodes, 300) == 0  # 30 % of the stored load
    n, agree, mag, m6 = hinge_vs_elastic(tar)
    assert mag == n and m6 < 1e-6
    rot5 = max(abs(op.eleResponse(t, "deformation")[4]) for t in tags)
    if fix:
        assert agree == n
        assert yielded(tar, tags, dirs=(5,)) > 0 and yielded(tar, tags, dirs=(6,)) == 0
        assert rot5 > 1e-4  # plastic rotation on dir 5
    else:
        assert yielded(tar, tags) == 0 and rot5 < 1e-5
