"""Job lists: complete the four-lr scan (3e-4, 1e-3, 3e-3,
1e-2) of scratch and DGI on split 0 at every n (10, 15, 20, 25, 30, 40, 50, 70, 100, all), 5 seeds, so that every
encoder can pick one lr per task on validation. Only (encoder, task, n, lr) combinations without existing runs are
listed; one line per (encoder, task, n, lr); every other column is copied from the line that produced the existing
runs (D3 / E7c for the base n, E7n for the extra n), so the recipe is unchanged.
usage: python tools/make_lrscan_lists.py   ->  jobs/d0_lists/lrscan_{period,static_tri}.txt (results_d0_lrscan)"""
import os

L = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "jobs", "d0_lists")
HDR = "# task  variant  config  encoder  labels  split  n_train  lrs  seeds  extra\n"
LRS = ["0.0003", "0.001", "0.003", "0.01"]
# lrs that already exist at every n on split 0 (D3 / E7c / E7n / fixlr)
HAVE = {("scratch", "natural_period"): {"0.001", "0.003"}, ("scratch", "static_linear"): {"0.003", "0.01"},
        ("scratch", "static_nonlinear"): {"0.001", "0.003"}, ("fixC_DGI", "natural_period"): {"0.003"},
        ("fixC_DGI", "static_linear"): {"0.003", "0.01"}, ("fixC_DGI", "static_nonlinear"): {"0.003"}}


def rows(name, cfg):
    out = []
    for l in open(os.path.join(L, name), encoding="utf-8").read().splitlines():
        if l and not l.startswith("#"):
            c = l.split("  ")
            if c[2] == cfg and c[1] == "corrected" and "--freeze_encoder" not in l and "--holdout" not in l:
                out.append(c)
    return out


SRC = {"scratch": ["d3_period.txt", "d3_static_linear_tri.txt", "d3_static_nonlinear_tri.txt", "e7n_scratch_period.txt",
                   "e7n_scratch_static_tri.txt"],
       "fixC_DGI": ["e7c_dgi_period.txt", "e7c_dgi_static_tri.txt", "e7n_dgi_period.txt", "e7n_dgi_static_tri.txt"]}
out = {"period": [], "static_tri": []}
for cfg, files in SRC.items():
    seen = set()
    for f in files:
        for c in rows(f, cfg):
            key = (c[0], c[6])
            if key in seen:
                continue
            seen.add(key)
            for lr in LRS:
                if lr in HAVE[(cfg, c[0])]:
                    continue
                d = list(c)
                d[7] = lr
                out["period" if c[0] == "natural_period" else "static_tri"].append("  ".join(d))
for kind, body in out.items():
    name = f"lrscan_{kind}.txt"
    data = ",D0_DATA=<d0_downstream_static_tri>" if kind == "static_tri" else ""
    with open(os.path.join(L, name), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"# {name[:-4]}: see tools/make_lrscan_lists.py.\n"
                 f"# submit: sbatch --array=<idx>%3 --export=ALL,D0_LIST=jobs/d0_lists/{name},"
                 f"D0_OUT=results_d0_lrscan{data} jobs/d0_downstream.sh\n" + HDR + "\n".join(body) + "\n")
    print(name, len(body))
