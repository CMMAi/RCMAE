"""Opt-in gravity stage of the static analyses (DataGeneration/OpenSees_static_ana.py).

Runs OpenSees on a copy of a small stored frame (2 x 2 bays, 11 stories, linear model); skipped
when the raw pool is not available.
"""
import os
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

FRAME = "/path/to/raw_frames/full_static_1/model500"
G = 980.665
KN = 101.9716
CSVS = ["node_disp", "master_node_disp", "out_column_force", "inn_column_force", "x_beam_force", "y_beam_force"]

pytestmark = pytest.mark.skipif(not os.path.isdir(FRAME), reason="raw static pool not available")


@pytest.fixture
def frame(tmp_path):
    dst = tmp_path / "model500"
    shutil.copytree(FRAME, dst, ignore=shutil.ignore_patterns("Results", "*.pt"))
    return str(dst).replace("\\", "/")


def loads(tar):
    lines = open(tar + "/static/load.txt").readlines()
    return [float(l.split(": ")[1].split("(")[0]) * KN for l in lines[:2]]


def base_reactions(tar):
    import json

    op.reactions()
    nodes = json.load(open(tar + "/Structure/ph_node.txt"))
    return np.sum([op.nodeReaction(int(v[0]))[:3] for k, v in nodes.items() if k.split("_")[1] == "1"], axis=0)


def test_gravity_loads_are_the_nodal_mass_times_g(frame):
    P = OSA.gravity_nodal_loads(frame, 0.1, 0.1)
    generate_OpenSees.generate_OP_no_PH(frame, 0.1, 0.1, "no", "no")
    import json

    nodes = json.load(open(frame + "/Structure/ph_node.txt"))
    keys = [k for k in nodes if k.endswith("_000")]
    assert sorted(P) == sorted(keys)
    for k in keys:
        assert P[k] / G == op.nodeMass(int(nodes[k][0]), 1)  # same expression as OP_nodes


def test_gravity_stage_equilibrium(frame):
    import json

    P = OSA.gravity_nodal_loads(frame, 0.1, 0.1)
    generate_OpenSees.generate_OP_no_PH(frame, 0.1, 0.1, "no", "no")
    total_mass = sum(op.nodeMass(t, 1) for t in op.getNodeTags())
    nodes = json.load(open(frame + "/Structure/ph_node.txt"))
    assert OSA.apply_gravity(nodes, P) == 0
    R = base_reactions(frame)
    assert R[2] == pytest.approx(sum(P.values()), rel=1e-9)
    assert R[2] == pytest.approx(total_mass * G, rel=1e-9)
    assert abs(R[0]) < 1e-6 and abs(R[1]) < 1e-6


def test_run_with_gravity_lateral_and_vertical_equilibrium(frame):
    xl, yl = loads(frame)
    OSA.run(frame, xl, yl, 0.1, 0.1, False, gravity=True)
    assert os.path.exists(frame + "/Results/finish_static.txt")
    assert "gravity: load_per_area 0.1" in open(frame + "/Results/finish_static.txt").read()
    R = base_reactions(frame)  # the domain of the run is still alive
    assert R[0] == pytest.approx(-xl, rel=1e-9)
    assert R[1] == pytest.approx(-yl, rel=1e-9)
    assert R[2] == pytest.approx(sum(OSA.gravity_nodal_loads(frame, 0.1, 0.1).values()), rel=1e-9)


def test_default_does_not_touch_gravity(frame, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("gravity used in the default run")

    monkeypatch.setattr(OSA, "gravity_nodal_loads", boom)
    monkeypatch.setattr(OSA, "apply_gravity", boom)
    xl, yl = loads(frame)
    OSA.run(frame, xl, yl, 0.1, 0.1, False)
    assert "gravity" not in open(frame + "/Results/finish_static.txt").read()


def test_gravity_failure_writes_no_results(frame, monkeypatch):
    monkeypatch.setattr(OSA, "apply_gravity", lambda *a, **k: -3)
    xl, yl = loads(frame)
    OSA.run(frame, xl, yl, 0.1, 0.1, False, gravity=True)
    assert not os.path.exists(frame + "/Results/finish_static.txt")
    assert not os.path.exists(frame + "/Results/static_ana")


def test_default_bit_identical_to_head(frame, tmp_path):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", "HEAD~0:DataGeneration/OpenSees_static_ana.py"],
                             check=True, capture_output=True).stdout.decode()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git not available")
    if "def apply_gravity" in src:
        # HEAD already contains this change: compare with the last commit before it
        log = subprocess.run(["git", "-C", ROOT, "log", "--format=%H", "-S", "def apply_gravity", "--",
                              "DataGeneration/OpenSees_static_ana.py"], check=True, capture_output=True)
        first = log.stdout.decode().split()[-1]
        try:
            src = subprocess.run(["git", "-C", ROOT, "show", f"{first}~1:DataGeneration/OpenSees_static_ana.py"],
                                 check=True, capture_output=True).stdout.decode()
        except subprocess.CalledProcessError:
            pytest.skip("the commit before the gravity change is not in this repository's history")
    old = types.ModuleType("OSA_before_gravity")
    exec(compile(src, "<OpenSees_static_ana before gravity>", "exec"), old.__dict__)
    other = str(tmp_path / "old").replace("\\", "/")
    shutil.copytree(frame, other)
    xl, yl = loads(frame)
    OSA.run(frame, xl, yl, 0.1, 0.1, False)
    old.run(other, xl, yl, 0.1, 0.1, False)
    for f in CSVS:
        a = open(f"{frame}/Results/static_ana/{f}.csv", "rb").read()
        b = open(f"{other}/Results/static_ana/{f}.csv", "rb").read()
        assert a == b, f
    assert open(frame + "/Results/finish_static.txt").read() == open(other + "/Results/finish_static.txt").read()
