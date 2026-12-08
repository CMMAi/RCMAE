"""Tx, Ty, Ttheta from ModalAnalysisReport.txt."""
import csv
import json
import os
import re

import pytest

from d0 import period_labels as PL
from d0 import pools

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "modal_reports")


def read(name):
    with open(os.path.join(FIX, name), encoding="utf-8") as f:
        return f.read()


def set_section7(text, mode, values):
    """Replace the six participation-mass values of `mode` in section 7."""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("* 7."))
    for i in range(start + 1, len(lines)):
        if lines[i].startswith("* "):
            break
        parts = lines[i].split()
        if parts and not lines[i].lstrip().startswith("#") and int(parts[0]) == mode:
            lines[i] = f"{mode:15d}" + "".join(f"{v:14g}" for v in values)
            return "\n".join(lines)
    raise AssertionError("mode not found")


def test_model1_worked_example():
    lab = PL.label_from_text(read("model1.txt"))
    assert (lab["m_x"], lab["m_y"], lab["m_theta"]) == (1, 2, 3)
    assert lab["Tx"] == pytest.approx(1.64925)
    assert lab["Ty"] == pytest.approx(1.44904)
    assert lab["Ttheta"] == pytest.approx(1.3612)
    # effective mass ratio = section 7 / section 4, equals section 9 / 100
    assert lab["r_x"] == pytest.approx(14671.9 / 19220.6)
    assert lab["r_x"] == pytest.approx(0.763342, abs=1e-6)
    assert lab["r_theta"] == pytest.approx(2.00163e10 / 2.59478e10)
    assert lab["conf_x"] == lab["conf_y"] == lab["conf_theta"] == 1.0
    assert not lab["mixed"] and not lab["degenerate"] and not lab["torsion_not_third"]
    assert lab["x_fundamental"] and not lab["uses_mode_beyond_3"]
    assert lab["n_modes_in_report"] == 13
    assert lab["ratio_check_max_abs_dev_pct"] < 1e-3


def test_parse_sections():
    p = PL.parse_report(read("model1.txt"))
    assert len(p["periods"]) == 13
    assert p["free_mass"] == {"MX": 19220.6, "MY": 19220.6, "RMZ": 2.59478e10}
    assert p["part_mass"][2]["RMZ"] == 2.00163e10
    assert p["ratio_pct_report"][0]["MX"] == 76.3342


def test_torsion_second_mode_model142():
    lab = PL.label_from_text(read("model142.txt"))
    assert (lab["m_x"], lab["m_y"], lab["m_theta"]) == (3, 1, 2)
    assert lab["Tx"] == pytest.approx(1.19957) and lab["Ty"] == pytest.approx(1.47794)
    assert lab["Ttheta"] == pytest.approx(1.21463)
    assert lab["torsion_not_third"] and not lab["x_fundamental"]


def test_exactly_equal_periods_model230():
    lab = PL.label_from_text(read("model230.txt"))
    assert (lab["m_x"], lab["m_y"], lab["m_theta"]) == (2, 1, 3)
    assert lab["Tx"] == lab["Ty"] == pytest.approx(1.75626)
    assert lab["degenerate"] and not lab["mixed"]


def test_mixed_mode_is_flagged():
    t = read("model1.txt")
    # mode 1 split 60/40 between X and Y (a "diagonal" mode of a near-degenerate system)
    t = set_section7(t, 1, [0.6 * 14671.9, 0.4 * 14671.9, 0, 0, 5.95655e09, 0])
    lab = PL.label_from_text(t)
    assert lab["m_x"] == 1
    assert lab["conf_x"] == pytest.approx(0.6)
    assert lab["mixed"]


def test_distinct_assignment_even_when_one_mode_dominates_two_directions():
    t = read("model1.txt")
    # mode 1 has the largest MX and the largest MY: argmax per direction would pick it twice
    t = set_section7(t, 1, [14671.9, 15000.0, 0, 0, 0, 0])
    lab = PL.label_from_text(t)
    assert len({lab["m_x"], lab["m_y"], lab["m_theta"]}) == 3
    # best: X -> 1 (0.763) and Y -> 2 (0.756) beats Y -> 1 (0.780) with X -> 4 (0.105)
    assert (lab["m_x"], lab["m_y"]) == (1, 2)


def test_mode_beyond_three_is_reported():
    t = read("model1.txt")
    t = set_section7(t, 3, [0, 0, 0, 0, 0, 1.0e8])
    t = set_section7(t, 6, [0, 0, 0, 0, 0, 2.0e10])
    lab = PL.label_from_text(t)
    assert lab["m_theta"] == 6 and lab["uses_mode_beyond_3"]
    assert PL.label_from_text(t, n_modes=3)["m_theta"] == 3


def test_missing_section_raises():
    t = re.sub(r"\* 7\..*?\* 8\.", "* 8.", read("model1.txt"), flags=re.S)
    with pytest.raises(ValueError):
        PL.parse_report(t)


def test_summary_counts():
    labs = [PL.label_from_text(read(n)) for n in ("model1.txt", "model142.txt", "model230.txt")]
    s = PL.summary_stats(labs)
    assert (s["degenerate"], s["torsion_not_third"], s["x_fundamental"], s["Tx_equals_Ty"]) == (1, 1, 1, 1)


# ---------------------------------------------------------------- committed label files
CSV = pools.REPO / "labels" / "natural_period_TxTyTtheta.csv"


@pytest.mark.skipif(not CSV.exists(), reason="labels not generated")
def test_committed_csv_matches_spec_statistics():
    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    assert len(rows) == 1000 and len({r["id"] for r in rows}) == 1000
    assert sum(r["degenerate"] == "True" for r in rows) == 276
    assert sum(r["torsion_not_third"] == "True" for r in rows) == 32
    assert sum(r["x_fundamental"] == "True" for r in rows) == 493
    assert sum(r["mixed"] == "True" for r in rows) == 0
    for r in rows:
        a = sorted(float(r[k]) for k in ("Tx", "Ty", "Ttheta"))
        b = sorted(float(r[k]) for k in ("T1", "T2", "T3"))
        assert all(abs(x - y) <= 1e-4 * y for x, y in zip(a, b)), r["id"]
    m1 = next(r for r in rows if r["id"] == "model1")
    assert (float(m1["Tx"]), float(m1["Ty"]), float(m1["Ttheta"])) == (1.64925, 1.44904, 1.3612)


SIDE = "/path/to/d0_data/period_labels"


@pytest.mark.skipif(not (CSV.exists() and os.path.isdir(SIDE)), reason="label sidecars not available")
def test_sidecars_agree_with_csv():
    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    for r in rows[::37]:
        s = json.load(open(os.path.join(SIDE, r["subfolder"], r["id"], "period_labels.json"), encoding="utf-8"))
        assert s["id"] == r["id"]
        for k in ("Tx", "Ty", "Ttheta", "r_x", "conf_theta"):
            assert s[k] == float(r[k])
        for k in ("m_x", "m_y", "m_theta"):
            assert s[k] == int(r[k])
