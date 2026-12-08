"""Direction-wise periods Tx, Ty, Ttheta from an OpenSees ModalAnalysisReport.txt.

Rule:
1. For every mode read the period (section 2), the modal participation masses MX, MY, RMZ
   (section 7) and the total free mass (section 4). Effective modal mass ratio
   r_d(m) = participation mass of mode m in direction d / total free mass in direction d.
2. Assign X, Y and torsion (rotation about the vertical axis Z) to three DISTINCT modes among the
   first `n_modes` modes (default 6) by maximising r_MX(m_x) + r_MY(m_y) + r_RMZ(m_theta), exhaustive
   over all ordered triples. Ties (not seen in the data) go to the lexicographically smallest
   (m_x, m_y, m_theta).
3. Confidence of an assignment = r_d(m) / (r_MX(m) + r_MY(m) + r_RMZ(m)); the mode is "mixed" when
   the confidence is below 0.8.
4. Flags: degenerate (|Tx - Ty| / max(Tx, Ty) < 5%), torsion not the 3rd mode, X fundamental
   (m_x == 1), best assignment uses a mode beyond 3.
"""
import itertools
import re

DIRS = ("MX", "MY", "RMZ")
COLS = ("MX", "MY", "MZ", "RMX", "RMY", "RMZ")
MIXED_THRESHOLD = 0.8
DEGENERATE_THRESHOLD = 0.05

_SECTION = re.compile(r"^\*\s*(\d+)\.\s*(.*?):?\s*$")


def _sections(text):
    """{section number: list of numeric rows (lists of floats)}; comment lines are skipped."""
    out, cur = {}, None
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        m = _SECTION.match(s)
        if m:
            cur = int(m.group(1))
            out[cur] = []
            continue
        if s.startswith("#") or cur is None:
            continue
        out[cur].append([float(v) for v in s.split()])
    return out


def parse_report(text):
    """Parse the sections used by the rule. Returns
    periods [n], free_mass {MX, MY, RMZ}, part_mass [{MX, MY, RMZ} per mode],
    ratio_pct_report [{MX, MY, RMZ} per mode] (section 9, used only as a cross-check)."""
    sec = _sections(text)
    for k in (2, 4, 7):
        if k not in sec or not sec[k]:
            raise ValueError(f"ModalAnalysisReport: section {k} missing or empty")
    eig = sec[2]
    modes = [int(r[0]) for r in eig]
    if modes != list(range(1, len(modes) + 1)):
        raise ValueError(f"unexpected mode numbering in section 2: {modes}")
    periods = [r[4] for r in eig]
    if len(sec[4]) != 1 or len(sec[4][0]) != 6:
        raise ValueError("section 4 (total free mass) must have one row of 6 values")
    fm = dict(zip(COLS, sec[4][0]))
    pm_rows = sec[7]
    if [int(r[0]) for r in pm_rows] != modes:
        raise ValueError("section 7 mode numbering differs from section 2")
    part = [dict(zip(COLS, r[1:7])) for r in pm_rows]
    ratio = None
    if 9 in sec and sec[9]:
        ratio = [dict(zip(COLS, r[1:7])) for r in sec[9]]
    return {
        "periods": periods,
        "free_mass": {d: fm[d] for d in DIRS},
        "part_mass": [{d: p[d] for d in DIRS} for p in part],
        "ratio_pct_report": None if ratio is None else [{d: r[d] for d in DIRS} for r in ratio],
    }


def effective_ratios(parsed):
    """r[m][d] = participation mass / total free mass (fraction, not percent)."""
    fm = parsed["free_mass"]
    for d in DIRS:
        if fm[d] <= 0:
            raise ValueError(f"total free mass in {d} is {fm[d]}")
    return [{d: pm[d] / fm[d] for d in DIRS} for pm in parsed["part_mass"]]


def assign_modes(ratios, n_modes=6):
    """Best (m_x, m_y, m_theta), 1-based, distinct, among the first n_modes modes."""
    n = min(n_modes, len(ratios))
    if n < 3:
        raise ValueError(f"need at least 3 modes, got {len(ratios)}")
    best, best_score = None, -1.0
    for mx, my, mt in itertools.permutations(range(n), 3):
        score = ratios[mx]["MX"] + ratios[my]["MY"] + ratios[mt]["RMZ"]
        if score > best_score + 1e-12:  # strict: ties keep the earlier (lexicographically smaller) triple
            best, best_score = (mx + 1, my + 1, mt + 1), score
    return best, best_score


def confidence(ratios, mode, direction):
    r = ratios[mode - 1]
    tot = sum(r[d] for d in DIRS)
    return r[direction] / tot if tot > 0 else 0.0


def label_from_text(text, n_modes=6):
    """Everything stored in the per-frame label sidecar (except provenance fields)."""
    p = parse_report(text)
    r = effective_ratios(p)
    (mx, my, mt), score = assign_modes(r, n_modes)
    T = p["periods"]
    Tx, Ty, Tt = T[mx - 1], T[my - 1], T[mt - 1]
    conf = {"x": confidence(r, mx, "MX"), "y": confidence(r, my, "MY"), "theta": confidence(r, mt, "RMZ")}
    # section-9 cross-check (report ratios are rounded to 6 significant digits)
    max_dev = None
    if p["ratio_pct_report"] is not None:
        max_dev = max(abs(100 * r[m][d] - p["ratio_pct_report"][m][d]) for m in range(len(r)) for d in DIRS)
    return {
        "n_modes_in_report": len(T),
        "T_report_first3": T[:3],
        "Tx": Tx, "Ty": Ty, "Ttheta": Tt,
        "m_x": mx, "m_y": my, "m_theta": mt,
        "r_x": r[mx - 1]["MX"], "r_y": r[my - 1]["MY"], "r_theta": r[mt - 1]["RMZ"],
        "assignment_score": score,
        "conf_x": conf["x"], "conf_y": conf["y"], "conf_theta": conf["theta"],
        "mixed": any(c < MIXED_THRESHOLD for c in conf.values()),
        "degenerate": abs(Tx - Ty) / max(Tx, Ty) < DEGENERATE_THRESHOLD,
        "torsion_not_third": mt != 3,
        "x_fundamental": mx == 1,
        "uses_mode_beyond_3": max(mx, my, mt) > 3,
        "Ttheta_over_maxTxTy": Tt / max(Tx, Ty),
        "ratio_check_max_abs_dev_pct": max_dev,
    }


def summary_stats(labels):
    """labels: list of label dicts."""
    n = len(labels)
    if n == 0:
        raise ValueError("no labels")
    ratio = sorted(l["Ttheta_over_maxTxTy"] for l in labels)

    def q(p):
        k = (n - 1) * p
        lo, hi = int(k), min(int(k) + 1, n - 1)
        return ratio[lo] + (ratio[hi] - ratio[lo]) * (k - lo)

    cnt = lambda key: sum(1 for l in labels if l[key])  # noqa: E731
    return {
        "n": n,
        "degenerate": cnt("degenerate"),
        "torsion_not_third": cnt("torsion_not_third"),
        "x_fundamental": cnt("x_fundamental"),
        "mixed": cnt("mixed"),
        "uses_mode_beyond_3": cnt("uses_mode_beyond_3"),
        "Tx_equals_Ty": sum(1 for l in labels if l["Tx"] == l["Ty"]),
        "min_conf": min(min(l["conf_x"], l["conf_y"], l["conf_theta"]) for l in labels),
        "min_r": min(min(l["r_x"], l["r_y"], l["r_theta"]) for l in labels),
        "Ttheta_over_maxTxTy": {"min": ratio[0], "p05": q(0.05), "median": q(0.5), "p95": q(0.95), "max": ratio[-1]},
    }
