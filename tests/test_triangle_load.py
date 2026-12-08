"""Opt-in inverted-triangle lateral load: OpenSees_static_ana.run(lateral="triangle") (linear) and
OpenSees_pushover.run(pattern="triangle") (nonlinear), plus the pushover wall-clock limit.
Copies of stored frames; skipped when the raw pools are absent."""
import json
import os
import shutil
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "DataGeneration"))
op = pytest.importorskip("openseespy.opensees")
import generate_OpenSees  # noqa: E402
import OpenSees_pushover as P  # noqa: E402
import OpenSees_static_ana as OSA  # noqa: E402

LIN = "/path/to/raw_frames/full_static_1/model500"  # 2x2 bays, 11 stories
NL = "/path/to/raw_frames/full_ph_2_static/model174"  # 2x2 bays, 14 stories
G = 980.665
pytestmark = pytest.mark.skipif(not (os.path.isdir(LIN) and os.path.isdir(NL)), reason="raw pools not available")


def copy(src, tmp_path, name):
    dst = tmp_path / name
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("Results", "*.pt"))
    return str(dst).replace("\\", "/")


def J(tar, f):
    return json.load(open(f"{tar}/Structure/{f}.txt"))


def own_level_forces(tar, xt, yt):
    """independent: w_j from the model's nodal mass * g, h_j from the node coordinates."""
    op.wipe()
    generate_OpenSees.generate_OP_no_PH(tar, 0.1, 0.1, "no", "no")
    nodes = J(tar, "ph_node")
    w, z = {}, {}
    for k, v in nodes.items():
        if k.endswith("_000"):
            f = int(k.split("_")[1])
            w[f] = w.get(f, 0.0) + op.nodeMass(int(v[0]), 1) * G
            z[f] = float(v[3])
    wh = {f: w[f] * (z[f] - z[1]) for f in w if f > 1}
    s = sum(wh.values())
    return {f: (xt * v / s, yt * v / s) for f, v in wh.items()}


def base_reactions(tar):
    op.reactions()
    nodes = J(tar, "ph_node")
    return np.sum([op.nodeReaction(int(v[0]))[:3] for k, v in nodes.items() if k.split("_")[1] == "1"], axis=0)


def storey_shear(tar, storey):
    tags = [int(v[6]) for f in ("outer_column", "inner_column") for k, v in J(tar, f).items()
            if int(k.split("_")[1]) == storey]
    return np.abs(np.sum([op.eleResponse(t, "force")[:2] for t in tags], axis=0))


def test_level_forces_match_own_computation(tmp_path):
    tar = copy(LIN, tmp_path, "lin")
    lv = OSA.triangle_level_forces(tar, 1000.0, 2000.0, 0.1, 0.1)
    own = own_level_forces(tar, 1000.0, 2000.0)
    assert sorted(int(k.split("_")[1]) for k in lv) == sorted(own)
    for name, (tag, fx, fy, wj, hj) in lv.items():
        f = int(name.split("_")[1])
        assert fx == pytest.approx(own[f][0], rel=1e-12) and fy == pytest.approx(own[f][1], rel=1e-12)
        assert op.nodeCoord(tag)[2] == pytest.approx(hj + float(open(tar + "/Structure/z_grid.txt").read().split()[0]))
    assert sum(v[1] for v in lv.values()) == pytest.approx(1000.0, rel=1e-12)
    assert sum(v[2] for v in lv.values()) == pytest.approx(2000.0, rel=1e-12)


def test_linear_triangle_storey_shears_and_scaling(tmp_path):
    tar = copy(LIN, tmp_path, "lin")
    xt, yt = 12000.0, 17000.0
    OSA.run(tar, xt, yt, 0.1, 0.1, False, lateral="triangle")
    assert "inverted triangle" in open(tar + "/Results/finish_static.txt").read()
    R = base_reactions(tar)
    assert R[0] == pytest.approx(-xt, rel=1e-9) and R[1] == pytest.approx(-yt, rel=1e-9)
    own = own_level_forces(copy(LIN, tmp_path, "own"), xt, yt)
    OSA.run(tar, xt, yt, 0.1, 0.1, False, lateral="triangle")  # rebuild the domain of tar
    for s in range(1, max(own)):
        V = storey_shear(tar, s)
        above = np.sum([own[f] for f in own if f > s], axis=0)
        assert V == pytest.approx(above, rel=1e-6)
    a = np.loadtxt(tar + "/Results/static_ana/master_node_disp.csv", delimiter=",", skiprows=1, usecols=(1, 2))
    other = copy(LIN, tmp_path, "double")
    OSA.run(other, 2 * xt, 2 * yt, 0.1, 0.1, False, lateral="triangle")
    b = np.loadtxt(other + "/Results/static_ana/master_node_disp.csv", delimiter=",", skiprows=1, usecols=(1, 2))
    assert np.abs(b - 2 * a).max() <= 1e-4 * np.abs(b).max()  # linear up to the column P-Delta transformation


def test_triangle_option_errors(tmp_path):
    tar = copy(LIN, tmp_path, "lin")
    with pytest.raises(ValueError):
        OSA.run(tar, 1.0, 1.0, 0.1, 0.1, False, roof_fix=True, lateral="triangle")
    with pytest.raises(ValueError):
        OSA.run(tar, 1.0, 1.0, 0.1, 0.1, False, lateral="tri")
    with pytest.raises(ValueError):
        P.run_pushover(tar, 1.0, 1.0, 0.01, pattern="tri")


def test_pushover_triangle(tmp_path):
    tar = copy(NL, tmp_path, "nl")
    info = P.run(tar, "test/model174", theta=0.004, steps=80, pattern="triangle")
    assert info["ok"] and info["pattern"] == "triangle" and info["controlled_dir"] == "X"
    R = base_reactions(tar)
    assert R[0] == pytest.approx(-info["x_applied_kgf"], rel=1e-9)
    assert R[1] == pytest.approx(-info["y_applied_kgf"], rel=1e-9)
    assert R[2] == pytest.approx(info["gravity_total_kgf"], rel=1e-9)
    lam = info["lam"]
    own = own_level_forces(copy(NL, tmp_path, "own"), info["x_ref_kgf"], info["y_ref_kgf"])
    P.run(tar, "test/model174", theta=0.004, steps=80, pattern="triangle")  # rebuild the domain of tar
    for s in (1, 7, 13):
        V = storey_shear(tar, s)
        above = lam * np.sum([own[f] for f in own if f > s], axis=0)
        assert V == pytest.approx(above, rel=1e-6)
    roof = J(tar, "m_node")["M_15"][3]
    assert op.nodeDisp(int(roof))[0] == pytest.approx(0.004 * 4870.0, rel=1e-9)
    assert len(info["storey_drifts"]) == 14 and 1 <= info["max_drift_storey"] <= 14


def test_pushover_timeout(tmp_path):
    tar = copy(NL, tmp_path, "nl")
    info = P.run(tar, "test/model174", theta=0.01, steps=50, pattern="triangle", max_seconds=0.0)
    assert not info["ok"] and info["timeout"] and info["failed_at"] == "timeout at step 1"
    assert not os.path.exists(tar + "/Results/finish_static.txt")


def test_pushover_divergence_guard(tmp_path, monkeypatch):
    """a step that 'converges' to a diverged state (huge load factor) makes the frame fail"""
    tar = copy(NL, tmp_path, "nl")
    monkeypatch.setattr(P.op, "getLoadFactor", lambda tag: 1e17)
    info = P.run(tar, "test/model174", theta=0.004, steps=20, pattern="triangle")
    assert not info["ok"] and info["failed_at"] == "diverged at step 1"
    assert not os.path.exists(tar + "/Results/finish_static.txt")
