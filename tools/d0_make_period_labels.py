"""Tx / Ty / Ttheta labels for the 1,000 natural-period frames (raw frames read-only).

Outputs
  <label_root>/<subfolder>/<id>/period_labels.json   per-frame sidecar (graphs are not modified)
  labels/natural_period_TxTyTtheta.csv               one row per frame (in the repo)
  labels/natural_period_TxTyTtheta_summary.json      statistics (all, per subfolder, per split test set)

Checks (the tool stops with an error when one fails)
  * the report's first three periods equal the graph's stored T1, T2, T3 (pool manifest), rel. 1e-4
  * {Tx, Ty, Ttheta} equals {T1, T2, T3} as a set, rel. 1e-4
  * the effective mass ratios recomputed from sections 7 / 4 match the report's section 9
    within 1e-3 percentage points

usage: python tools/d0_make_period_labels.py [--label_root /path/to/d0_data/period_labels]
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from d0 import period_labels as PL  # noqa: E402
from d0 import pools  # noqa: E402

REPO = pools.REPO
LABEL_DIR = REPO / "labels"
CSV_PATH = LABEL_DIR / "natural_period_TxTyTtheta.csv"
SUMMARY_PATH = LABEL_DIR / "natural_period_TxTyTtheta_summary.json"
CSV_COLS = [
    "id", "subfolder", "T1", "T2", "T3", "Tx", "Ty", "Ttheta", "m_x", "m_y", "m_theta",
    "r_x", "r_y", "r_theta", "conf_x", "conf_y", "conf_theta", "mixed", "degenerate",
    "torsion_not_third", "x_fundamental", "uses_mode_beyond_3", "Ttheta_over_maxTxTy", "n_modes_in_report",
]
REL_TOL = 1e-4
RULE_VERSION = "d0-period-labels-v1 (distinct assignment over first 6 modes, max sum of effective mass ratios)"


def git_hash():
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def close(a, b):
    return abs(a - b) <= REL_TOL * max(abs(a), abs(b))


def set_equal(a, b):
    return all(close(x, y) for x, y in zip(sorted(a), sorted(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label_root", default="/path/to/d0_data/period_labels")
    ap.add_argument("--n_modes", type=int, default=6)
    a = ap.parse_args()
    man = pools.load_pool_manifest("natural_period")
    subs = pools.subfolder_map("natural_period", man)
    gh = git_hash()
    rows, labels, problems = [], {}, []
    for fid in pools.sort_ids(man["frames"]):
        rec = man["frames"][fid]
        rp = pools.report_path("natural_period", fid, subs)
        with open(rp, "rb") as f:
            raw = f.read()
        lab = PL.label_from_text(raw.decode("utf-8", errors="strict"), n_modes=a.n_modes)
        T123 = rec["T123"]
        if not all(close(x, y) for x, y in zip(lab["T_report_first3"], T123)):
            problems.append(f"{fid}: report T1-3 {lab['T_report_first3']} != graph {T123}")
        if not set_equal([lab["Tx"], lab["Ty"], lab["Ttheta"]], T123):
            problems.append(f"{fid}: {{Tx,Ty,Tt}} != {{T1,T2,T3}}")
        if lab["ratio_check_max_abs_dev_pct"] is None or lab["ratio_check_max_abs_dev_pct"] > 1e-3:
            problems.append(f"{fid}: section-9 ratio check deviation {lab['ratio_check_max_abs_dev_pct']}")
        side = dict(lab, id=fid, subfolder=rec["subfolder"], T1=T123[0], T2=T123[1], T3=T123[2],
                    report_path=rp.replace("\\", "/"), report_sha256=hashlib.sha256(raw).hexdigest(),
                    rule=RULE_VERSION, n_modes_searched=a.n_modes, generator=f"tools/d0_make_period_labels.py@{gh}")
        out = os.path.join(a.label_root, rec["subfolder"], fid)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "period_labels.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(side, f, indent=1)
        labels[fid] = side
        rows.append({k: side[k] for k in CSV_COLS})
    if problems:
        print("\n".join(problems[:50]))
        raise SystemExit(f"{len(problems)} problems; nothing written to the repo")

    LABEL_DIR.mkdir(exist_ok=True)
    with open(CSV_PATH, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})

    summary = {"rule": RULE_VERSION, "generator": f"tools/d0_make_period_labels.py@{gh}",
               "all": PL.summary_stats(list(labels.values()))}
    for sub in pools.get_task("natural_period").subfolders:
        summary[f"subfolder:{sub}"] = PL.summary_stats([l for l in labels.values() if l["subfolder"] == sub])
    split_dir = pools.SPLIT_DIR / "natural_period"
    for k in range(3):
        sp = split_dir / f"split_{k}.json"
        if sp.exists():
            with open(sp, encoding="utf-8") as f:
                s = json.load(f)
            summary[f"split_{k}:test"] = PL.summary_stats([labels[i] for i in s["test"]])
    summary["mixed_frames"] = [fid for fid, l in labels.items() if l["mixed"]]
    summary["frames_using_mode_beyond_3"] = [fid for fid, l in labels.items() if l["uses_mode_beyond_3"]]
    summary["torsion_not_third_frames"] = [fid for fid, l in labels.items() if l["torsion_not_third"]]
    with open(SUMMARY_PATH, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary["all"], indent=1))
    print("mixed:", summary["mixed_frames"], "beyond 3:", summary["frames_using_mode_beyond_3"])


if __name__ == "__main__":
    main()
