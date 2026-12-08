"""Linear-probe alignment: SGD probe vs closed-form ridge on IDENTICAL features (natural period).

Why: the SGD linear probe (run_d0.py --freeze_encoder true --hidden_dims 0) and the ridge probe
(tools/d0_ridge_probe.py) disagree on the same frozen encoders (paper encoders: SGD ~0.35, ridge
~0.91). This tool extracts the exact vector the SGD head receives and fits every linear solver on
that one matrix, so input differences, feature scaling and optimisation can be told apart.

Head input (d0/models.PeriodModel, run_d0.prepare_period): captured with a forward pre-hook on
model.downstream_head of the model run_d0.run_one builds (T.set_seed(seed), build_autoencoder with
the encoder state or random init, build_period_model with hidden_dims [] and the encoder frozen),
model in eval mode, the run_d0 datasets (inputs normalised with the encoder norm_dict, or for the
random encoder with constants fitted on the n training frames; targets y / max|y_train|).
    H = [first node's normalised input columns 0-5 | global_mean_pool(node latents)]   (6 + 128)

Solvers on H (alpha always chosen on validation macro R2 only; the test set is predicted once)
  ridge_raw       closed-form ridge on raw H (centred, unpenalised intercept, no scaling)
  ridge_std       the same after train-row standardisation (d0/ridge.Standardiser)
  minnorm_raw/std minimum-norm least squares (pseudo-inverse) on raw / standardised H
  adam_replay     the SGD probe recipe re-run on H on the CPU (Adam, batch 16, ReduceLROnPlateau
                  factor 0.5 patience 10 min_lr 1e-4, best validation epoch), head initialised
                  exactly as the SGD run (same seed), for several lr / epoch budgets
  sgd_ckpt        if --sgd_ckpt_dir holds the run_d0 checkpoint of a round-1 run, its head applied
                  to H (checks that H is what the SGD head saw; must reproduce the record)
  ridge_latent_topo  reference: d0_ridge_probe's latent_topo set (float64 encoder forward, mean
                  pooled latent + raw topology columns 0-2, standardised)

Example
  python tools/d0_probe_align.py --encoder fix_M70=original=<run_dir> --encoder random=original=none \
      --random_seeds 0 1 2 3 4 --out <dir>
"""
import argparse
import csv
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("OMP_NUM_THREADS", "4")

import run_d0  # noqa: E402
from d0 import metrics as M  # noqa: E402
from d0 import ridge as RG  # noqa: E402
from d0 import trainer as T  # noqa: E402

WIDE_ALPHAS = [10.0 ** (k / 2) for k in range(-20, 9)]  # 1e-10 ... 1e4
POS_DIM = 6
TOPO_COLS = [0, 1, 2]


def log(msg):
    print(f"{time.strftime('%m/%d %H:%M:%S')} {msg}", flush=True)


# ----------------------------------------------------------------------------------- extraction

@torch.no_grad()
def head_inputs(model, data, batch_size=64, device="cpu"):
    """(H [F, D], yg [F, C], out [F, C]): the downstream head's input, the normalised targets and
    the model output, model in eval mode, dataset order."""
    from torch_geometric.loader import DataLoader
    got = []
    h = model.downstream_head.register_forward_pre_hook(lambda m, inp: got.append(inp[0].detach().cpu()))
    model.eval()
    Y, O = [], []
    try:
        for b in DataLoader(data, batch_size=batch_size, shuffle=False):
            b = b.to(device)
            O.append(run_d0.period_step(model, b)[0].detach().cpu())
            Y.append(b.yg.detach().cpu())
    finally:
        h.remove()
    return torch.cat(got), torch.cat(Y), torch.cat(O)


def build_probe_model(P, seed, device, dtype=torch.float32):
    """The model run_d0.run_one trains for this seed (encoder frozen, linear head)."""
    from d0 import models as MD
    T.set_seed(seed)
    gae = MD.build_autoencoder(P["node_dim"], P["edge_dim"], P["arch"], device, P["state"])
    model = P["build_model"](gae)
    return model.to(dtype)


def as_dtype(ds, dtype):
    out = []
    for g in ds:
        g = g.clone()
        g.x, g.edge_attr, g.yg = g.x.to(dtype), g.edge_attr.to(dtype), g.yg.to(dtype)
        out.append(g)
    return out


# --------------------------------------------------------------------------------------- solvers

def macro_r2(Y, P, C):
    return M.evaluate(np.asarray(Y, np.float64), np.asarray(P, np.float64), {c: [c] for c in range(C)},
                      np.ones(C))["macro_R2"]


def ridge_select(Htr, Ytr, Hva, Yva, alphas, standardise):
    """Closed-form ridge path, alpha by validation macro R2. Returns a predictor and info."""
    Htr, Hva = Htr.double(), Hva.double()
    fs = RG.Standardiser(Htr) if standardise else None
    tf = (lambda X: fs.transform(X)) if standardise else (lambda X: X.double())
    W, b = RG.ridge_path(tf(Htr), Ytr.double(), alphas)
    Pva = RG.predict(tf(Hva), W, b)
    C = Ytr.shape[1]
    vals = [macro_r2(Yva, Pva[i], C) for i in range(len(alphas))]
    i = RG.select_alpha(alphas, vals)
    Wi, bi = W[i], b[i]
    info = {"alpha": float(alphas[i]), "alpha_at_edge": i in (0, len(alphas) - 1), "val_macro_R2": vals[i],
            "w_norm": float(Wi.norm()), "w_norm_latent": float(Wi[POS_DIM:].norm()) if not standardise else float("nan"),
            "b_absmax": float(bi.abs().max())}
    return (lambda X: RG.predict(tf(X), Wi, bi)), info


def min_norm(Htr, Ytr, standardise, rtol=1e-12):
    Htr = Htr.double()
    fs = RG.Standardiser(Htr) if standardise else None
    tf = (lambda X: fs.transform(X)) if standardise else (lambda X: X.double())
    X = tf(Htr)
    xm, ym = X.mean(0), Ytr.double().mean(0)
    W = torch.linalg.pinv(X - xm, rtol=rtol) @ (Ytr.double() - ym)
    b = ym - xm @ W
    return (lambda Z: tf(Z) @ W + b), {"alpha": 0.0, "w_norm": float(W.norm())}


def adam_replay(head0, Htr, Ytr, Hva, Yva, *, lr, epochs, seed, batch_size=16, factor=0.5, patience=10,
                min_lr=1e-4, dtype=torch.float32):
    """The run_d0 linear-probe training loop on precomputed head inputs (frozen encoder => the head
    input does not change during training). Returns (predictor, info)."""
    import copy
    head = copy.deepcopy(head0).to(dtype)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", factor=factor, patience=patience, min_lr=min_lr)
    gen = torch.Generator()
    gen.manual_seed(seed)
    Htr, Ytr, Hva, Yva = Htr.to(dtype), Ytr.to(dtype), Hva.to(dtype), Yva.to(dtype)
    n = Htr.shape[0]
    best, best_ep, best_state = float("inf"), -1, None
    for ep in range(epochs):
        head.train()
        # same generator draws as torch DataLoader(shuffle=True, generator=gen) per epoch: the iterator's
        # base seed, then RandomSampler's permutation and its (empty) remainder permutation
        torch.empty((), dtype=torch.int64).random_(generator=gen)
        perm = torch.randperm(n, generator=gen)
        torch.randperm(n, generator=gen)
        for idx in perm.split(batch_size):
            loss = ((head(Htr[idx]) - Ytr[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            lval = float(((head(Hva).double() - Yva.double()) ** 2).mean())
        sch.step(lval)
        if lval < best:
            best, best_ep, best_state = lval, ep, copy.deepcopy(head.state_dict())
    head.load_state_dict(best_state)
    head.eval()
    C = Ytr.shape[1]
    with torch.no_grad():
        val = macro_r2(Yva, head(Hva), C)
    w = head[-1].weight.detach().double()
    info = {"alpha": float("nan"), "lr": lr, "epochs": epochs, "best_epoch": best_ep, "val_macro_R2": val,
            "w_norm": float(w.norm()), "w_norm_latent": float(w[:, POS_DIM:].norm()), "final_lr": opt.param_groups[0]["lr"]}
    return (lambda X: head(X.to(dtype)).detach().double()), info


# ------------------------------------------------------------------------------------- per run

def features_for(a, P, seed, device):
    """float32 head inputs (= SGD) and float64 latents (= d0_ridge_probe) for train / val / test."""
    out = {}
    model = build_probe_model(P, seed, device)
    for k in ("train", "val", "test"):
        H, Y, O = head_inputs(model, P["ds"][k], device=device)
        out[k] = {"H": H, "Y": Y, "O": O}
    out["head0"] = model.downstream_head
    out["state"] = model.state_dict()
    m64 = build_probe_model(P, seed, device, torch.float64)
    for k in ("train", "val", "test"):
        H64, _, _ = head_inputs(m64, as_dtype(P["ds"][k], torch.float64), device=device)
        out[k]["H64"] = H64
    del m64
    return out


def block_diag(H):
    s = H.double().std(0, unbiased=False)
    return {"pos_std": [round(float(v), 6) for v in s[:POS_DIM]], "latent_std_mean": float(s[POS_DIM:].mean()),
            "latent_abs_mean": float(H[:, POS_DIM:].double().abs().mean())}


def evaluate_all(a, P, F, seed, sgd_ckpt=None):
    tr, va, te = F["train"], F["val"], F["test"]
    names, groups, scales = P["names"], P["groups"], P["scales"]
    C = len(names)

    def test_of(pred_fn, H):
        p = pred_fn(H).float()
        t = run_d0.physical_metrics(p, te["Y"].float(), scales, groups, names)
        return t["macro_R2"], [t[f"R2_{n}"] for n in names]

    rows = []

    def add(method, pred_fn, info, H_te):
        m, per = test_of(pred_fn, H_te)
        r = {"method": method, "test_macro_R2": m, **{f"test_R2_{n}": v for n, v in zip(names, per)}}
        r.update(info)
        rows.append(r)
        log(f"  {method:22s} test {m:.4f} " + " ".join(f"{k}={v:.3g}" for k, v in info.items()
                                                       if isinstance(v, float) and k != "val_macro_R2")
            + (f" val {info['val_macro_R2']:.4f}" if "val_macro_R2" in info else ""))

    # sanity: the hook captured exactly what the head maps to the model output
    with torch.no_grad():
        err = float((F["head0"](te["H"]) - te["O"]).abs().max())
    assert err < 1e-5, f"head input capture mismatch {err}"

    for std in (False, True):
        tag = "std" if std else "raw"
        f, info = ridge_select(tr["H"], tr["Y"], va["H"], va["Y"], a.alphas, std)
        add(f"ridge_{tag}", f, info, te["H"])
        f, info = min_norm(tr["H"], tr["Y"], std)
        info["val_macro_R2"] = macro_r2(va["Y"], f(va["H"]), C)
        add(f"minnorm_{tag}", f, info, te["H"])
    # float64 forward (as d0_ridge_probe), same head-input layout
    f, info = ridge_select(tr["H64"], tr["Y"], va["H64"], va["Y"], a.alphas, True)
    add("ridge_std_f64", f, info, te["H64"])
    # d0_ridge_probe latent_topo: float64 latent + topology columns 0-2 (standardised => scale free)
    sel = TOPO_COLS + list(range(POS_DIM, tr["H64"].shape[1]))
    f, info = ridge_select(tr["H64"][:, sel], tr["Y"], va["H64"][:, sel], va["Y"], RG.DEFAULT_ALPHAS, True)
    add("ridge_latent_topo", f, info, te["H64"][:, sel])
    for lr, ep in a.replay:
        f, info = adam_replay(F["head0"], tr["H"], tr["Y"], va["H"], va["Y"], lr=lr, epochs=ep, seed=seed)
        add(f"adam_lr{lr:g}_ep{ep}", f, info, te["H"])
    if sgd_ckpt and os.path.exists(sgd_ckpt):
        st = torch.load(sgd_ckpt, map_location="cpu", weights_only=False)
        st = st["model"] if "model" in st else st
        import copy
        head = copy.deepcopy(F["head0"])
        head.load_state_dict({k.split("downstream_head.", 1)[1]: v for k, v in st.items()
                              if k.startswith("downstream_head.")})
        enc_diff = max(float((st[k].cpu().float() - v.cpu().float()).abs().max()) for k, v in F["state"].items()
                       if k.startswith("encoder."))  # ~1e-8 for random inits drawn on another platform
        rec = json.load(open(sgd_ckpt[:-3] + ".json", encoding="utf-8"))
        with torch.no_grad():
            f = (lambda X: head(X.float()).double())
            add("sgd_ckpt", f, {"val_macro_R2": macro_r2(va["Y"], f(va["H"]), C),
                                "record_test_macro_R2": float(rec["test"]["macro_R2"]),
                                "best_epoch": rec["best_epoch"], "encoder_max_abs_diff": enc_diff,
                                "w_norm": float(head[-1].weight.double().norm()),
                                "w_norm_latent": float(head[-1].weight.double()[:, POS_DIM:].norm())}, te["H"])
    return rows


# ------------------------------------------------------------------------------------------ main

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", action="append", required=True,
                    help="NAME=VARIANT=PATH; PATH 'none' = random encoder (one run per --random_seeds)")
    ap.add_argument("--random_seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--pretrained_seed", type=int, default=0, help="seed of the head init for pretrained encoders")
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--n_train", type=int, default=100)
    ap.add_argument("--alphas", type=float, nargs="+", default=WIDE_ALPHAS)
    ap.add_argument("--replay", default="0.01:200,0.1:200,0.01:3000,0.1:3000",
                    help="Adam replays as lr:epochs pairs ('' = none)")
    ap.add_argument("--sgd_ckpt_dir", default=None,
                    help="folder with round-1 records <dir>/probe_lin_<NAME>/split<k>_seed<s>_n<n>_lr0.01.pt "
                         "(random encoder, original variant only: probe_lin_scratch)")
    ap.add_argument("--graph_root", default=os.environ.get("D0_GRAPH_ROOT", "/path/to/graphs"))
    ap.add_argument("--corrected_root", default=os.environ.get("D0_CORRECTED_ROOT",
                    "/path/to/corrected_graphs"))
    ap.add_argument("--rebar_root", default=os.environ.get("D0_REBAR_ROOT",
                    "/path/to/rebar_sidecars"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    a.replay = [(float(p.split(":")[0]), int(p.split(":")[1])) for p in a.replay.split(",") if p]
    a.encoders = []
    for s in a.encoder:
        name, variant, path = s.split("=", 2)
        a.encoders.append((name, variant, path))
    return a


def run_args(a, variant, encoder, name):
    ns = run_d0.parse_args(["--task", "natural_period", "--variant", variant, "--encoder", encoder,
                            "--config", name, "--split", str(a.split), "--n_train", str(a.n_train),
                            "--hidden_dims", "0", "--freeze_encoder", "true", "--graph_root", a.graph_root,
                            "--corrected_root", a.corrected_root, "--rebar_root", a.rebar_root,
                            "--device", a.device, "--data_on_gpu", "false"])
    return ns


def main(argv=None):
    a = parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    csv_path = os.path.join(a.out, "align.csv")
    all_rows = []
    for name, variant, path in a.encoders:
        ra = run_args(a, variant, path, name)
        split = run_d0.load_run_split(ra)
        P = run_d0.prepare_period(ra, split, a.device)
        seeds = a.random_seeds if path.lower() == "none" else [a.pretrained_seed]
        for seed in seeds:
            log(f"{name} ({variant}) seed {seed}")
            F = features_for(a, P, seed, a.device)
            diag = block_diag(F["train"]["H"])
            log(f"  H {tuple(F['train']['H'].shape)} pos std {diag['pos_std']} latent std {diag['latent_std_mean']:.3g} "
                f"|latent| {diag['latent_abs_mean']:.3g}")
            ck = None
            if a.sgd_ckpt_dir and (path.lower() != "none" or variant == "original"):
                cfg = "probe_lin_scratch" if path.lower() == "none" else f"probe_lin_{name}"
                ck = os.path.join(a.sgd_ckpt_dir, cfg, f"split{a.split}_seed{seed}_n{a.n_train}_lr0.01.pt")
            for r in evaluate_all(a, P, F, seed, ck):
                r.update(encoder=name, variant=variant, seed=seed, split=a.split, n_train=a.n_train,
                         latent_std_mean=diag["latent_std_mean"], pos_std=json.dumps(diag["pos_std"]),
                         input_source=P["enc"].get("layout"))
                all_rows.append(r)
            del F
        del P
        write_csv(csv_path, all_rows)
    write_csv(csv_path, all_rows)
    log(f"wrote {csv_path}")


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
