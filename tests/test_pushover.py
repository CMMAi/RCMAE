"""Displacement-controlled pushover (DataGeneration/OpenSees_pushover.py) on copies of stored
frames; skipped when the raw pools are absent."""
import json
import os
import shutil
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "DataGeneration"))
op = pytest.importorskip("openseespy.opensees")
import OpenSees_pushover as P  # noqa: E402
import OpenSees_static_ana as OSA  # noqa: E402

LIN = "/path/to/raw_frames/full_static_1/model500"
NL = "/path/to/raw_frames/full_ph_2_static/model174"  # x_ref > y_ref
pytestmark = pytest.mark.skipif(not (os.path.isdir(LIN) and os.path.isdir(NL)), reason="raw pools not available")


def copy(src, tmp_path, name):
    dst = tmp_path / name
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("Results", "*.pt"))
    return str(dst).replace("\\", "/")


def base_reactions(tar):
    op.reactions()
    nodes = json.load(open(tar + "/Structure/ph_node.txt"))
    return np.sum([op.nodeReaction(int(v[0]))[:3] for k, v in nodes.items() if k.split("_")[1] == "1"], axis=0)


def test_theta_deterministic():
    a = P.draw_theta("full_ph_2_static/model12")
    assert a == P.draw_theta("full_ph_2_static/model12")
    assert a != P.draw_theta("full_ph_2_static/model13")
    th = [P.draw_theta(f"pool/model{i}") for i in range(2000)]
    assert 0.005 <= min(th) and max(th) <= 0.03 and np.mean(th) == pytest.approx(0.0175, abs=0.001)


def test_result_tables_identical_to_static_module(tmp_path):
    tar = copy(LIN, tmp_path, "a")
    other = copy(LIN, tmp_path, "b")
    lines = open(tar + "/static/load.txt").readlines()
    xl, yl = (float(l.split(": ")[1].split("(")[0]) * P.kN for l in lines[:2])
    OSA.run(tar, xl, yl, 0.1, 0.1, False)
    P.write_results(other, P.record_results(tar))  # same live domain, our writer
    for f in os.listdir(tar + "/Results/static_ana"):
        assert open(f"{tar}/Results/static_ana/{f}", "rb").read() == open(f"{other}/Results/static_ana/{f}", "rb").read()


def test_pushover_run(tmp_path):
    tar = copy(NL, tmp_path, "nl")
    src_load = open(NL + "/static/load.txt").read()
    info = P.run(tar, "test/model174", theta=0.005, steps=100)
    assert info["ok"] and info["controlled_dir"] == "X" and info["lam"] > 0
    R = base_reactions(tar)  # live domain = final step
    assert R[0] == pytest.approx(-info["x_applied_kgf"], rel=1e-9)
    assert R[1] == pytest.approx(-info["y_applied_kgf"], rel=1e-9)
    assert R[2] == pytest.approx(info["gravity_total_kgf"], rel=1e-9)
    roof = json.load(open(tar + "/Structure/m_node.txt"))["M_15"][3]
    assert op.nodeDisp(int(roof))[0] == pytest.approx(0.005 * 4870.0, rel=1e-9)
    assert info["x_applied_kgf"] / info["y_applied_kgf"] == pytest.approx(info["x_ref_kgf"] / info["y_ref_kgf"], rel=1e-12)
    assert open(tar + "/static/load_reference.txt").read() == src_load
    xl, yl = P.read_load_file(tar + "/static/load.txt")
    assert xl == pytest.approx(info["x_applied_kgf"], rel=1e-12) and yl == pytest.approx(info["y_applied_kgf"], rel=1e-12)
    assert os.path.exists(tar + "/Results/finish_static.txt")
    assert json.load(open(tar + "/static/pushover.json"))["theta"] == 0.005
    assert len(info["curve"]) == 100


def test_larger_y_reference_controls_y(tmp_path):
    tar = copy(NL, tmp_path, "nl")
    info = P.run_pushover(tar, 1.0e5, 3.0e5, 0.002, steps=20)
    assert info["ok"] and info["controlled_dir"] == "Y"
    assert info["roof_disp"][1] == pytest.approx(0.002 * 4870.0, rel=1e-9)


def test_failure_writes_no_label(tmp_path, monkeypatch):
    tar = copy(NL, tmp_path, "nl")
    before = open(tar + "/static/load.txt").read()
    monkeypatch.setattr(P, "_step", lambda *a, **k: False)
    info = P.run(tar, "test/model174", theta=0.01, steps=10)
    assert not info["ok"] and info["failed_at"] == "step 1"
    assert not os.path.exists(tar + "/Results/finish_static.txt")
    assert not os.path.exists(tar + "/Results/static_ana")
    assert open(tar + "/static/load.txt").read() == before
    assert json.load(open(tar + "/static/pushover.json"))["ok"] is False
