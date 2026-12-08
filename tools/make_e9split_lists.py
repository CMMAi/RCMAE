"""E9split job lists: the main comparison (main encoder fixC_M99, scratch, Deep Graph Infomax) repeated on the
downstream splits 1 and 2 (split 0 is in results_d0_e7c / results_d0_e7lr / results_d0_d3), every
task, every n, 5 seeds, one lr per (configuration, task, n) fixed from split 0:
  fixC_M99  the lr with the best mean validation macro R2 over the 5 split-0 seeds among 3e-4, 1e-3, 3e-3, 1e-2
            (E7c + E7lr; table LR_M99 below)
  scratch   the D3 lr (d3_period / d3_static_*_tri lines), as on split 0
  fixC_DGI  the E7c lr 3e-3, as on split 0
Only the split column changes; every other column is copied from the split-0 lines.
usage: python tools/make_e9split_lists.py"""
import os

L = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "jobs", "d0_lists")
HDR = "# task  variant  config  encoder  labels  split  n_train  lrs  seeds  extra\n"
SPLITS = ("1", "2")
LR_M99 = {("natural_period", 10): "0.01", ("natural_period", 25): "0.01", ("natural_period", 50): "0.001",
          ("natural_period", 100): "0.003", ("natural_period", 700): "0.003",
          ("static_linear", 10): "0.01", ("static_linear", 25): "0.003", ("static_linear", 50): "0.003",
          ("static_linear", 100): "0.01", ("static_linear", 700): "0.0003",
          ("static_nonlinear", 10): "0.003", ("static_nonlinear", 25): "0.01", ("static_nonlinear", 50): "0.003",
          ("static_nonlinear", 100): "0.003", ("static_nonlinear", 296): "0.001"}


def rows(name, keep):
    return [l for l in open(os.path.join(L, name), encoding="utf-8").read().splitlines()
            if l and not l.startswith("#") and "--freeze_encoder" not in l and keep(l)]


def source(cfg, kind):
    if cfg == "scratch":
        sc = lambda l: "  scratch  " in l  # noqa: E731
        return rows("d3_period.txt", sc) if kind == "period" else \
            rows("d3_static_linear_tri.txt", sc) + rows("d3_static_nonlinear_tri.txt", sc)
    return rows(f"e7c_{cfg.lower()}_{kind}.txt", lambda l: True)


for cfg in ("M99", "scratch", "DGI"):
    for kind, n_lines, data in (("period", 5, ""), ("static_tri", 10, ",D0_DATA=<d0_downstream_static_tri>")):
        src = source(cfg, kind)
        assert len(src) == n_lines and all(l.split("  ")[5] == "0" for l in src), (cfg, kind, len(src))
        body = []
        for sp in SPLITS:
            for l in src:
                c = l.split("  ")
                c[5] = sp
                if cfg == "M99":
                    c[7] = LR_M99[(c[0], int(c[6]))]
                body.append("  ".join(c))
        p = os.path.join(L, f"e9split_{cfg.lower()}_{kind}.txt")
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(f"# E9split: {cfg} on splits {', '.join(SPLITS)}, lr fixed from split 0 (see tools/make_e9split_lists.py).\n"
                    f"# submit: sbatch --array=0-{len(body) - 1}%1 --export=ALL,D0_LIST=jobs/d0_lists/"
                    f"e9split_{cfg.lower()}_{kind}.txt,D0_OUT=results_d0_e9split{data} jobs/d0_downstream.sh\n" + HDR + "\n".join(body) + "\n")
        print(p, len(body))
