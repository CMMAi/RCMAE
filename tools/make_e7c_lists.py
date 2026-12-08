"""E7c job lists: one encoder through the D3 data-efficiency protocol (one lr, every n, 5 seeds) plus the frozen
linear probe for the period task. Lines are taken from the fixC_M30 lines of d3_period / d3_static_*_tri and
probe3x_period (lr 0.1 only), with the encoder and config name replaced.
usage: python tools/make_e7c_lists.py [tags ...]   (default: every tag in ENC)"""
import os
import sys

L = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "jobs", "d0_lists")
M30 = "$R/RCMAE_bugfix_corr/results/pretrain_fix_corr/M30/full/*"
ENC = {
    "P3": "$R/RCMAE_bugfix_v2/results/pretrain_fix_corr/P3/full/*",
    "M90": "$R/RCMAE_bugfix_corr/results/pretrain_fix_corr/M90/full/*",
    "M30d": "$R/RCMAE_bugfix_struct/results/pretrain_fix_corr/M30d/full/*",
    "F30d": "$R/RCMAE_bugfix_struct/results/pretrain_fix_corr/F30d/full/*",
    "M70d": "$R/RCMAE_bugfix_struct/results/pretrain_fix_corr/M70d/full/*",
    "M95": "$R/RCMAE_bugfix_struct/results/pretrain_fix_corr/M95/full/*",
    "M99": "$R/RCMAE_bugfix_struct/results/pretrain_fix_corr/M99/full/*",
    "M30c1000": "$R/RCMAE_bugfix_v3/results/pretrain_fix_corr/M30_cont1000/full/*",
    "M30dc1000": "$R/RCMAE_bugfix_struct/results/pretrain_fix_corr/M30d_cont1000/full/*",
    "DGI": "$R/RCMAE_bugfix_dgi/results/pretrain_fix_corr/DGI/full/*",
    "M50": "$R/RCMAE_bugfix_corr/results/pretrain_fix_corr/M50/full/*",
    "M70": "$R/RCMAE_bugfix_corr/results/pretrain_fix_corr/M70/full/*",
    "M10": "$R/RCMAE_bugfix_corr/results/pretrain_fix_corr/M10/full/*",
}
HDR = "# task  variant  config  encoder  labels  split  n_train  lrs  seeds  extra\n"


def rows(name, keep):
    return [l for l in open(os.path.join(L, name), encoding="utf-8").read().splitlines()
            if l and not l.startswith("#") and keep(l)]


def lr_only(line, lr):
    c = line.split("  ")
    c[7] = lr
    return "  ".join(c)


ft_p = rows("d3_period.txt", lambda l: "  fixC_M30  " in l)
probe_p = [lr_only(l, "0.1") for l in rows("probe3x_period.txt", lambda l: "probe3_lin_fixC_M30  " in l)]
ft_s = rows("d3_static_linear_tri.txt", lambda l: "  fixC_M30  " in l) + \
    rows("d3_static_nonlinear_tri.txt", lambda l: "  fixC_M30  " in l)
assert len(ft_p) == 5 and len(probe_p) == 5 and len(ft_s) == 10, (len(ft_p), len(probe_p), len(ft_s))
for tag, enc in ENC.items():
    if sys.argv[1:] and tag not in sys.argv[1:]:
        continue
    sub = lambda l: l.replace(M30, enc).replace("fixC_M30", f"fixC_{tag}")  # noqa: E731
    per, sta = [sub(l) for l in ft_p + probe_p], [sub(l) for l in ft_s]
    low = tag.lower()
    for kind, body, data in (("period", per, ""), ("static_tri", sta, ",D0_DATA=<d0_downstream_static_tri>")):
        p = os.path.join(L, f"e7c_{low}_{kind}.txt")
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(f"# E7c (pretraining-method comparison): fixC_{tag} through the D3 protocol (one lr as fixC_M30, "
                    f"n = 10 to full, 5 seeds){'; period also frozen linear probe lr 0.1' if kind == 'period' else ''}.\n"
                    f"# submit: sbatch --array=0-{len(body) - 1}%1 --export=ALL,D0_LIST=jobs/d0_lists/"
                    f"e7c_{low}_{kind}.txt,D0_OUT=results_d0_e7c{data} jobs/d0_downstream.sh\n" + HDR + "\n".join(body) + "\n")
        print(p, len(body))
