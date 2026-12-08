"""E7lr job lists: learning-rate search for the full fine-tuning lines of the E7c protocol. E7c fine-tuned every encoder
at the one lr chosen for fixC_M30 (3e-3); here an encoder's E7c fine-tuning lines (period, static linear, static
nonlinear; every n; 5 seeds) are repeated at the other lrs of the grid, one lr per line. The lr is then picked per
(encoder, task, n) on the validation macro R2, with the lr-3e-3 runs taken from results_d0_e7c (fixC_M30: results_d0_d3). The frozen probe is
not repeated.
usage: python tools/make_e7lr_lists.py M95 M99 P3 M30 M90"""
import os
import sys

L = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "jobs", "d0_lists")
LRS = ("0.0003", "0.001", "0.01")
HDR = "# task  variant  config  encoder  labels  split  n_train  lrs  seeds  extra\n"


def ft_rows(name, keep=lambda l: True):
    return [l for l in open(os.path.join(L, name), encoding="utf-8").read().splitlines()
            if l and not l.startswith("#") and "--freeze_encoder" not in l and keep(l)]


def source_rows(tag, kind):
    """fixC_M30 has no e7c list: its lr-3e-3 lines are the D3 lines that make_e7c_lists.py copies for the others."""
    if tag != "M30":
        return ft_rows(f"e7c_{tag.lower()}_{kind}.txt")
    m30 = lambda l: "  fixC_M30  " in l  # noqa: E731
    if kind == "period":
        return ft_rows("d3_period.txt", m30)
    return ft_rows("d3_static_linear_tri.txt", m30) + ft_rows("d3_static_nonlinear_tri.txt", m30)


for tag in sys.argv[1:]:
    low = tag.lower()
    for kind, n_lines, data in (("period", 5, ""), ("static_tri", 10, ",D0_DATA=<d0_downstream_static_tri>")):
        src = source_rows(tag, kind)
        assert len(src) == n_lines and all(l.split("  ")[7] == "0.003" for l in src), (tag, kind, len(src))
        body = []
        for l in src:
            for lr in LRS:
                c = l.split("  ")
                c[7] = lr
                body.append("  ".join(c))
        p = os.path.join(L, f"e7lr_{low}_{kind}.txt")
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(f"# E7lr: fixC_{tag} full fine-tuning lines of e7c_{low}_{kind}.txt at lr {', '.join(LRS)} "
                    f"(lr 3e-3 is in results_d0_e7c; for M30 in results_d0_d3); pick the lr per task and n on validation macro R2.\n"
                    f"# submit: sbatch --array=0-{len(body) - 1}%1 --export=ALL,D0_LIST=jobs/d0_lists/"
                    f"e7lr_{low}_{kind}.txt,D0_OUT=results_d0_e7lr{data} jobs/d0_downstream.sh\n" + HDR + "\n".join(body) + "\n")
        print(p, len(body))
