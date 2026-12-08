"""Job lists: one fixed downstream lr per task for every
encoder -- period 3e-3, linear static 1e-2, nonlinear static 3e-3 (the lr with the best mean validation macro R2 over
the eight masking encoders and all n). Only the runs that do not exist yet at these lrs are listed; every other column
is copied from the line that produced the existing run, so the recipe is unchanged.

fixlr_scratch_*     scratch, split 0, all n (D3 base n + E7n extra n)              -> results_d0_fixlr
fixlr_dgi_static    DGI linear static, split 0, all n (E7c + E7n)                  -> results_d0_fixlr
e9fix_*             splits 1, 2: M99 cells whose E9split lr differs, scratch all,
                    DGI linear (E9split lines)                                     -> results_d0_e9fix
p4fix_static        OOD hold-out: M99 / P4x_M99 linear (P4M99 lines), scratch
                    linear (long) and nonlinear (P4)                               -> results_d0_p4fix
usage: python tools/make_fixlr_lists.py"""
import os

L = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "jobs", "d0_lists")
HDR = "# task  variant  config  encoder  labels  split  n_train  lrs  seeds  extra\n"
FIX = {"natural_period": "0.003", "static_linear": "0.01", "static_nonlinear": "0.003"}
STATIC_DATA = ",D0_DATA=<d0_downstream_static_tri>"


def rows(name, keep):
    out = []
    for l in open(os.path.join(L, name), encoding="utf-8").read().splitlines():
        if l and not l.startswith("#"):
            c = l.split("  ")
            if keep(c):
                out.append(c)
    return out


def fixed(cs):
    out = []
    for c in cs:
        c = list(c)
        c[7] = FIX[c[0]]
        out.append("  ".join(c))
    return out


def write(name, body, out, data):
    p = os.path.join(L, name)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# {name[:-4]}: see tools/make_fixlr_lists.py.\n"
                f"# submit: sbatch --array=0-{len(body) - 1}%3 --export=ALL,D0_LIST=jobs/d0_lists/{name},"
                f"D0_OUT={out}{data} jobs/d0_downstream.sh\n" + HDR + "\n".join(body) + "\n")
    print(p, len(body))


sc = lambda c: c[2] == "scratch" and c[1] == "corrected"  # noqa: E731
lin = lambda c: c[0] == "static_linear"  # noqa: E731

# 1. scratch split 0, all n
write("fixlr_scratch_period.txt", fixed(rows("d3_period.txt", sc) + rows("e7n_scratch_period.txt", sc)),
      "results_d0_fixlr", "")
write("fixlr_scratch_static_tri.txt",
      fixed(rows("d3_static_linear_tri.txt", sc) + rows("d3_static_nonlinear_tri.txt", sc)
            + rows("e7n_scratch_static_tri.txt", sc)), "results_d0_fixlr", STATIC_DATA)
# 2. DGI linear split 0, all n
write("fixlr_dgi_static_tri.txt",
      fixed(rows("e7c_dgi_static_tri.txt", lin) + rows("e7n_dgi_static_tri.txt", lin)), "results_d0_fixlr", STATIC_DATA)
# 3. splits 1, 2
m99_diff = lambda c: c[7] != FIX[c[0]]  # noqa: E731
write("e9fix_period.txt", fixed(rows("e9split_m99_period.txt", m99_diff) + rows("e9split_scratch_period.txt", sc)),
      "results_d0_e9fix", "")
write("e9fix_static_tri.txt",
      fixed(rows("e9split_m99_static_tri.txt", m99_diff) + rows("e9split_scratch_static_tri.txt", sc)
            + rows("e9split_dgi_static_tri.txt", lin)), "results_d0_e9fix", STATIC_DATA)
# 4. OOD hold-out
hold = lambda c: "--holdout" in c[9]  # noqa: E731
write("p4fix_static_tri.txt",
      fixed(rows("p4m99_static_tri.txt", lambda c: lin(c) and c[7] != FIX[c[0]])
            + rows("long_static_linear_tri.txt", lambda c: sc(c) and hold(c))
            + rows("p4_static_nonlinear_tri.txt", lambda c: sc(c) and hold(c))), "results_d0_p4fix", STATIC_DATA)
