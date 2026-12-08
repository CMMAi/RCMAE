"""Tables from the run records of results_d0/ (never reads anything but the records).

Writes into --out:
  results.csv        one row per run (every validation and test metric, flattened)
  selection.json     selected lr per configuration and selected configuration per task / variant /
                     n_train (validation only; commit this file BEFORE looking at test tables)
  summary.csv / .md  mean +- sd over seeds at the selected lr, per split
  paired.csv         pretrained - scratch, paired by split and seed, wins / pairs

usage: python tools/d0_summarize.py --root results_d0 --out results_d0/summary
P4 hold-out runs are left out unless --holdout <group> is given; then only that group's runs are read
(results.csv gains the test_ood.* columns, the OOD test metrics).

15-story OOD test set (d0/ood15f.py): listed only with --ood15f; the files above are unchanged and
three more are written: ood15f_results.csv (one row per run with OOD-15F metrics), ood15f_summary.csv
and ood15f_summary.md (mean +- sd at the lr selected on validation). Metrics come from the records
(run_d0 --ood15f true) or from tools/d0_eval_ood15f.py outputs given by --ood15f_eval_root.
  python tools/d0_summarize.py --root results_d0 --ood15f --ood15f_eval_root results_d0_ood15f
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from d0 import summary as SM  # noqa: E402


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})


def fmt(mu, sd):
    if mu is None:
        return "-"
    return f"{mu:.4f} ± {sd:.4f}" if sd is not None else f"{mu:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results_d0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--holdout", default=None, help="P4: summarise only the runs of this hold-out group")
    ap.add_argument("--ood15f", action="store_true", help="also list the 15-story OOD test results (extra files)")
    ap.add_argument("--ood15f_eval_root", default=None, help="outputs of tools/d0_eval_ood15f.py (optional)")
    a = ap.parse_args()
    out = a.out or os.path.join(a.root, "summary")
    os.makedirs(out, exist_ok=True)
    recs = SM.load_records(a.root, holdout=a.holdout)
    if not recs:
        raise SystemExit(f"no D0 run records under {a.root}")
    write_csv(os.path.join(out, "results.csv"), [SM.flat_row(r) for r in recs])
    lr_sel = SM.select_lrs(recs)
    cfg_sel = SM.select_configs(recs, lr_sel)
    sel = {
        "rule": "validation macro R2, mean over seeds, split 0 (d0.metrics.select_config reads only record['val'])",
        "lr": [{"task": k[0], "labels": k[1], "variant": k[2], "config": k[3], "n_train": k[4], "lr": v[0],
                "table": {str(lr): t for lr, t in v[1].items()}} for k, v in sorted(lr_sel.items(), key=str)],
        "config": [{"task": k[0], "labels": k[1], "variant": k[2], "n_train": k[3], "config": v[0], "table": v[1]}
                   for k, v in sorted(cfg_sel.items(), key=str)],
    }
    with open(os.path.join(out, "selection.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(sel, f, indent=1)
    table = SM.summary_table(recs, lr_sel)
    write_csv(os.path.join(out, "summary.csv"), table)
    paired = SM.paired_differences(recs, lr_sel)
    write_csv(os.path.join(out, "paired.csv"), paired)
    lines = ["# D0 summary", "", f"{len(recs)} runs from `{a.root}`; lr selected on validation (selection.json).", "",
             "| task | labels | variant | config | split | n | lr | seeds | val macro R2 | test macro R2 | test overall R2 | test NRMSE |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        lines.append(f"| {r['task']} | {r['labels']} | {r['variant']} | {r['config']} | {r['split']} | {r['n_train']} | "
                     f"{r['lr']:g} | {r['n_seeds']} | {fmt(r['val.macro_R2.mean'], r['val.macro_R2.sd'])} | "
                     f"{fmt(r['test.macro_R2.mean'], r['test.macro_R2.sd'])} | "
                     f"{fmt(r['test.overall_R2.mean'], r['test.overall_R2.sd'])} | {fmt(r['test.NRMSE.mean'], r['test.NRMSE.sd'])} |")
    if paired:
        lines += ["", "Paired differences (pretrained - scratch, same split and seed, each at its selected lr):", "",
                  "| task | labels | variant | config | n | Δ test macro R2 | wins |", "|---|---|---|---|---|---|---|"]
        for p in paired:
            lines.append(f"| {p['task']} | {p['labels']} | {p['variant']} | {p['config']} | {p['n_train']} | "
                         f"{fmt(p['delta_mean'], p['delta_sd'])} | {p['wins']}/{p['pairs']} |")
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if a.ood15f:
        write_ood15f(out, recs, lr_sel, a.ood15f_eval_root)


def write_ood15f(out, recs, lr_sel, eval_root):
    ood = SM.load_ood15f(recs, eval_root)
    write_csv(os.path.join(out, "ood15f_results.csv"), SM.ood15f_rows(recs, ood))
    table = SM.ood15f_table(recs, lr_sel, ood)
    write_csv(os.path.join(out, "ood15f_summary.csv"), table)
    lines = ["# D0 natural period: 15-story OOD test (evaluation only)", "",
             f"{len(ood)} of {len(recs)} runs have OOD-15F metrics; lr selected on validation (selection.json), "
             "OOD-15F never used for any selection. Targets: no-PH label table (d0/ood15f.py).", "",
             "| task | labels | variant | config | split | n | lr | seeds | ID test macro R2 | OOD macro R2 | "
             "OOD R2 Tx | OOD R2 Ty | OOD R2 Ttheta | OOD NRMSE |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        f = lambda m: fmt(r[f"test_ood15f.{m}.mean"], r[f"test_ood15f.{m}.sd"])  # noqa: E731
        lines.append(f"| {r['task']} | {r['labels']} | {r['variant']} | {r['config']} | {r['split']} | {r['n_train']} | "
                     f"{r['lr']:g} | {r['n_seeds']} | {fmt(r['test.macro_R2.mean'], r['test.macro_R2.sd'])} | "
                     f"{f('macro_R2')} | {f('R2_Tx')} | {f('R2_Ty')} | {f('R2_Ttheta')} | {f('NRMSE')} |")
    with open(os.path.join(out, "ood15f_summary.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
