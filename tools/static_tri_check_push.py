import glob
import json
import math
import os
import sys

R = sys.argv[1]
rows = []
for f in glob.glob(os.path.join(R, "model*", "static", "pushover.json")):
    m = os.path.basename(os.path.dirname(os.path.dirname(f)))
    d = json.load(open(f))
    if not d.get("ok"):
        continue
    rd = d["roof_disp"]
    c = 0 if d["controlled_dir"] == "X" else 1
    fin = all(map(math.isfinite, rd)) and math.isfinite(d["lam"])
    ratio = rd[c] / d["target_disp"] if fin else float("nan")
    other = abs(rd[1 - c]) / d["roof_height"] if fin else float("inf")
    vw = max(abs(d["x_applied_kgf"]), abs(d["y_applied_kgf"])) / d["gravity_total_kgf"] if fin else float("inf")
    bad = (not fin) or not (0 < d["lam"] < 10) or not (0 < vw < 0.5) or abs(ratio - 1) > 1e-6 or other > 0.05
    num = int("".join(ch for ch in m[5:] if ch.isdigit()) or 0)
    rows.append((num, m, d["lam"], ratio, other, d["final_drift"], d["theta"], bad))
for r in sorted(rows):
    print("%-14s lam %-10.3g ctrl/target %-10.6f other %-8.4f final %.4f theta %.4f %s"
          % (r[1], r[2], r[3], r[4], r[5], r[6], "BAD" if r[7] else ""))
print("ok frames", len(rows), "bad", sum(r[7] for r in rows))
