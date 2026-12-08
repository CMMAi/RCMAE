"""Probe 3n: frozen encoder + MLP16 head on the static tasks for fixC_M99 and fixC_DGI,
same recipe as the probe3x lines of fixC_M30 (n = 10, 25, 50, 100, max; 5 seeds; epochs scaled at large n), one lr
per line over the probe3x MLP16 grid 3e-4 ... 0.1 (6 values: probe3 used 0.003-0.1, probe3x added 0.001, 0.0003
because MLP16 picked the bottom of the grid), so the table compares directly with the 10/09 fixC_M30 / random rows.
usage: python tools/make_probe3n_lists.py"""
import os

L = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "jobs", "d0_lists")
ENC = {"M99": "$R/RCMAE_bugfix_struct/results/pretrain_fix_corr/M99/full/*",
       "DGI": "$R/RCMAE_bugfix_dgi/results/pretrain_fix_corr/DGI/full/*"}
src = [l for name in ("probe3x_static_linear_tri.txt", "probe3x_static_nonlinear_tri.txt")
       for l in open(os.path.join(L, name), encoding="utf-8").read().splitlines()
       if l.startswith("static") and "  probe3_mlp16_fixC_M30  " in l]
assert len(src) == 10, len(src)
body = []
for tag, enc in ENC.items():
    for l in src:
        c = l.split("  ")
        for lr in c[7].split(","):
            d = list(c)
            d[2], d[3], d[7] = f"probe3_mlp16_fixC_{tag}", enc, lr
            body.append("  ".join(d))
p = os.path.join(L, "probe3n_static_tri.txt")
with open(p, "w", encoding="utf-8", newline="\n") as f:
    f.write("# probe3n: see tools/make_probe3n_lists.py.\n"
            f"# submit: sbatch --array=0-{len(body) - 1}%2 --export=ALL,D0_LIST=jobs/d0_lists/probe3n_static_tri.txt,"
            "D0_OUT=results_d0_probe3n,D0_DATA=<d0_downstream_static_tri> jobs/d0_downstream.sh\n"
            "# task  variant  config  encoder  labels  split  n_train  lrs  seeds  extra\n" + "\n".join(body) + "\n")
print(p, len(body))
