"""Summary table and figure of tools/d0_ridge_probe.py (probe.csv -> summary.md, probe_<task>.png).

Deliberately free of torch: matplotlib calls numpy.linalg, and numpy linear algebra plus torch in one
process abort on the development machine (duplicate OpenMP runtime). d0_ridge_probe.py runs this
file in a subprocess after each invocation; it can also be run by hand:
  python tools/d0_ridge_probe_summary.py --task natural_period --out_root results_d0_probe
"""
import argparse
import csv
import os
import time

import numpy as np


def log(msg):
    print(f"{time.strftime('%m/%d %H:%M:%S')} {msg}", flush=True)


# ------------------------------------------------------------------------------------ summary

def _read_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def aggregate(rows):
    """{(variant, config, feature_set, n): (mean, sd, count)} of test macro R2. Random encoders:
    mean over splits per seed first, then mean / sd over seeds; others: mean / sd over splits."""
    acc = {}
    for r in rows:
        acc.setdefault((r["variant"], r["config"], r["feature_set"], int(r["n_train"])), {}).setdefault(
            r["seed"], []).append(_f(r["test_macro_R2"]))
    out = {}
    for key, by_seed in acc.items():
        if len(by_seed) > 1 or key[1] == "random":
            vals = np.array([np.mean(v) for v in by_seed.values()])
        else:
            vals = np.array(next(iter(by_seed.values())))
        out[key] = (float(vals.mean()), float(vals.std(ddof=1)) if vals.size > 1 else float("nan"), int(vals.size))
    return out


def summarize(out_root, task):
    out = os.path.join(out_root, task)
    path = os.path.join(out, "probe.csv")
    if not os.path.exists(path):
        log(f"no {path} yet")
        return
    rows = _read_rows(path)
    agg = aggregate(rows)
    ns = sorted({k[3] for k in agg})
    combos = sorted({k[:3] for k in agg}, key=lambda c: (c[0], c[1] != "topology", c[1] != "random", c[1], c[2]))
    lines = [f"# Ridge probe, {task}", "",
             "Test macro R2, mean (sd). Pretrained / topology: over splits. Random encoder: mean over splits per "
             "seed, then mean (sd) over seeds. Closed-form ridge on train-standardised features, alpha chosen on "
             "validation macro R2. Source: probe.csv.", "",
             "| variant | config | features | " + " | ".join(f"n={n}" for n in ns) + " |",
             "|---|---|---|" + "---|" * len(ns)]
    for c in combos:
        cells = []
        for n in ns:
            v = agg.get(c + (n,))
            cells.append("" if v is None else (f"{v[0]:.3f}" + ("" if np.isnan(v[1]) else f" ({v[1]:.3f})")))
        lines.append(f"| {c[0]} | {c[1]} | {c[2]} | " + " | ".join(cells) + " |")
    edge = [r for r in rows if r.get("alpha_at_edge") == "True"]
    lines += ["", f"Rows whose chosen alpha lies on the grid edge: {len(edge)} of {len(rows)}."]
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log(f"wrote {os.path.join(out, 'summary.md')}")
    try:
        figure(out_root, task, agg, ns)
    except Exception as err:  # the figure is a convenience; never lose the table over it
        log(f"figure failed: {err}")


FIG_LINES = {  # (variant, config, feature set, label)
    "natural_period": [("original", "topology", "topo", "topology only (3)"),
                       ("original", "random", "latent_topo", "random encoder + topology"),
                       ("original", "fix_M70", "latent_topo", "fixed code M70 + topology"),
                       ("original", "paper_M70", "latent_topo", "paper M70 + topology"),
                       ("p1b", "leg_P1b", "latent_topo", "P1b + topology")],
    "static": [("original", "topology", "pos_load", "position + load only"),
               ("original", "random", "latent_pos_load", "random encoder + position + load"),
               ("original", "fix_M70", "latent_pos_load", "fixed code M70 + position + load"),
               ("original", "paper_M70", "latent_pos_load", "paper M70 + position + load"),
               ("p1b", "leg_P1b", "latent_pos_load", "P1b + position + load")],
}
FIG_COLORS = ["#6b6b6b", "#c2410c", "#1d4ed8", "#15803d", "#7e22ce"]


def figure(out_root, task, agg, ns):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401

    spec = FIG_LINES["natural_period" if task == "natural_period" else "static"]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    for (variant, config, fset, label), col in zip(spec, FIG_COLORS):
        pts = [(n, agg[(variant, config, fset, n)]) for n in ns if (variant, config, fset, n) in agg]
        if not pts:
            continue
        x = [p[0] for p in pts]
        m = np.array([p[1][0] for p in pts])
        ax.plot(x, m, marker="o", ms=3.5, lw=1.6, color=col, label=label,
                ls="--" if config == "topology" else "-")
        if config == "random":
            sd = np.array([p[1][1] for p in pts])
            ax.fill_between(x, m - sd, m + sd, color=col, alpha=0.18, lw=0)
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("training frames")
    ax.set_ylabel("test macro R$^2$")
    ax.set_title(f"Ridge probe, {task} (mean over splits)", fontsize=10)
    ax.grid(True, alpha=0.3, lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="best")
    fig.tight_layout()
    p = os.path.join(out_root, task, f"probe_{task}.png")
    fig.savefig(p)
    plt.close(fig)
    log(f"wrote {p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--out_root", default="results_d0_probe")
    a = ap.parse_args()
    summarize(a.out_root, a.task)
