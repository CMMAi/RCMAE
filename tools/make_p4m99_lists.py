"""P4M99: OOD hold-out downstream for the hold-out encoders pretrained at mask rate 0.99
(P4a/b/c_M0.99) and for the main encoder fixC_M99 pretrained on all frames, with exactly the recipes of the earlier
fixC_M30 / P4 lines (period and linear static from long_*.txt, nonlinear static from p4_static_nonlinear_tri.txt),
so the existing scratch hold-out runs are the shared reference.
usage: python tools/make_p4m99_lists.py"""
import os

L = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "jobs", "d0_lists")
SRC = {"period": ["long_period.txt"], "static_tri": ["long_static_linear_tri.txt", "p4_static_nonlinear_tri.txt"]}
M99 = "$R/RCMAE_bugfix_struct/results/pretrain_fix_corr/M99/full/*"
for kind, names in SRC.items():
    body = []
    for name in names:
        for l in open(os.path.join(L, name), encoding="utf-8").read().splitlines():
            if l.startswith("#") or "--holdout" not in l:
                continue
            c = l.split("  ")
            if c[2] in ("fixC_P4a", "fixC_P4b", "fixC_P4c"):
                c[2] = c[2] + "_M99"
                c[3] = c[3].replace(f"/{c[2][5:8]}/full/*", f"/{c[2][5:8]}_M0.99/full/*")
            elif c[2] == "fixC_M30":
                c[2], c[3] = "fixC_M99", M99
            else:
                continue
            body.append("  ".join(c))
    p = os.path.join(L, f"p4m99_{kind}.txt")
    data = ",D0_DATA=<d0_downstream_static_tri>" if kind == "static_tri" else ""
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write("# p4m99: see tools/make_p4m99_lists.py.\n"
                f"# submit: sbatch --array=0-{len(body) - 1}%2 --export=ALL,D0_LIST=jobs/d0_lists/p4m99_{kind}.txt,"
                f"D0_OUT=results_d0_p4m99{data} jobs/d0_downstream.sh\n"
                "# task  variant  config  encoder  labels  split  n_train  lrs  seeds  extra\n" + "\n".join(body) + "\n")
    print(p, len(body))
