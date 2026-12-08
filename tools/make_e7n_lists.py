"""Job lists E7n and P2M99.

E7n  extra data-efficiency points n = 15, 20, 30, 40, 70 (split 0, 5 seeds) for scratch (the D3 lr of each task),
     DGI (lr 3e-3, as E7c) and the main encoder fixC_M99 (lr 3e-4, 1e-3, 3e-3, 1e-2, one lr per line; picked later on
     validation). Every other column is copied from the n=10 line of the same configuration (d3_* for scratch,
     e7c_* for DGI and M99), so the recipe (epochs, early stop, labels) is unchanged.
P2M99  latent 16 / 32 / 64 encoders pretrained at mask rate 0.99 (P2_L*_M0.99) through the same protocol as the main
     encoder at the selection points (period n=100, static n=50; lr 3e-4, 1e-3, 3e-3, 1e-2 one per line); latent 128
     is fixC_M99 itself (E7c + E7lr).
usage: python tools/make_e7n_lists.py"""
import os

L = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "jobs", "d0_lists")
HDR = "# task  variant  config  encoder  labels  split  n_train  lrs  seeds  extra\n"
NEW_N = (15, 20, 30, 40, 70)
LRS = ("0.0003", "0.001", "0.003", "0.01")
STATIC_DATA = ",D0_DATA=<d0_downstream_static_tri>"


def rows(name, keep=lambda l: True):
    return [l for l in open(os.path.join(L, name), encoding="utf-8").read().splitlines()
            if l and not l.startswith("#") and "--freeze_encoder" not in l and keep(l)]


def n10(lines):
    """the n=10 line of each task, in order period / linear / nonlinear"""
    out = {}
    for l in lines:
        c = l.split("  ")
        if c[6] == "10":
            out[c[0]] = c
    return out


def write(name, body, out, data):
    p = os.path.join(L, name)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# {name[:-4]}: see tools/make_e7n_lists.py.\n"
                f"# submit: sbatch --array=0-{len(body) - 1}%2 --export=ALL,D0_LIST=jobs/d0_lists/{name},"
                f"D0_OUT={out}{data} jobs/d0_downstream.sh\n" + HDR + "\n".join(body) + "\n")
    print(p, len(body))


sc = lambda l: "  scratch  " in l  # noqa: E731
src = {
    "scratch": {"period": n10(rows("d3_period.txt", sc)),
                "static_tri": n10(rows("d3_static_linear_tri.txt", sc) + rows("d3_static_nonlinear_tri.txt", sc))},
    "dgi": {"period": n10(rows("e7c_dgi_period.txt")), "static_tri": n10(rows("e7c_dgi_static_tri.txt"))},
    "m99": {"period": n10(rows("e7c_m99_period.txt")), "static_tri": n10(rows("e7c_m99_static_tri.txt"))},
}
for cfg, kinds in src.items():
    for kind, by_task in kinds.items():
        body = []
        for task in sorted(by_task, key=["natural_period", "static_linear", "static_nonlinear"].index):
            for n in NEW_N:
                for lr in (LRS if cfg == "m99" else (by_task[task][7],)):
                    c = list(by_task[task])
                    c[6], c[7] = str(n), lr
                    body.append("  ".join(c))
        write(f"e7n_{cfg}_{kind}.txt", body, "results_d0_e7n", STATIC_DATA if kind == "static_tri" else "")

base = {**n10(rows("e7c_m99_period.txt")), **n10(rows("e7c_m99_static_tri.txt"))}
POINT = {"natural_period": "100", "static_linear": "50", "static_nonlinear": "50"}
for latent in (16, 32, 64):
    for kind, tasks in (("period", ["natural_period"]), ("static_tri", ["static_linear", "static_nonlinear"])):
        body = []
        for task in tasks:
            for lr in LRS:
                c = list(base[task])
                c[2] = f"fixC_P2_L{latent}_M99"
                c[3] = f"$R/RCMAE_bugfix_v3/results/pretrain_fix_corr/P2_L{latent}_M0.99/full/*"
                c[6], c[7] = POINT[task], lr
                body.append("  ".join(c))
        write(f"p2m99_L{latent}_{kind}.txt", body, "results_d0_p2m99", STATIC_DATA if kind == "static_tri" else "")
