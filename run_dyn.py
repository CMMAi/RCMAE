"""Dynamic (NRHA) downstream runs: story displacement time histories (d0/dynamic.py).

One run per (seed, lr); the selected epoch is the one with the lowest whole-validation-set loss; test metrics are
computed once with that model. Records: <out>/dynamic/<config>/split<k>_seed<s>_n<n>_lr<lr>.json (+ .pt).

usage:
  python run_dyn.py --data_root <D0_data/dynamic> --split splits/dynamic/split0.json --encoder none --config scratch \
      --n_train 100 --lrs 0.001 --seeds 0,1,2 --out results_dyn
  python run_dyn.py ... --encoder <pretraining run dir> --config fixC_M30 [--freeze_encoder true]
  python run_dyn.py ... --encoder none --freeze_encoder true --config frozen_random   (frozen random encoder)
"""
import argparse
import json
import os
import time

import torch

from d0 import dynamic as DY
from d0 import models as MD
from d0 import normalization as N
from d0 import record as R
from d0 import trainer as T
from Utils.training import str2bool


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=os.environ.get("D0_DYN_ROOT", "/path/to/d0_data/dynamic"))
    ap.add_argument("--split", required=True)
    ap.add_argument("--encoder", required=True, help="pretraining run folder, or none (scratch)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--n_train", type=int, required=True)
    ap.add_argument("--lrs", default="0.001")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--early_stop", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--freeze_encoder", type=str2bool, default=False)
    ap.add_argument("--encoder_lr_mult", type=float, default=1.0,
                    help="fine-tuning: encoder lr = lr x this (GRU and head keep lr)")
    ap.add_argument("--limit_eval", type=int, default=0, help="smoke tests: first k val / test frames")
    ap.add_argument("--out", default="results_dyn")
    ap.add_argument("--save_model", type=str2bool, default=True)
    a = ap.parse_args(argv)
    if a.encoder_lr_mult != 1.0 and a.freeze_encoder:
        ap.error("--encoder_lr_mult with --freeze_encoder true: the encoder has no trainable parameter")
    return a


def make_optimizer(model, lr, encoder_lr_mult=1.0):
    """Adam over the trainable parameters; the encoder group gets lr x encoder_lr_mult."""
    enc = [p for p in model.encoder.parameters() if p.requires_grad]
    ids = {id(p) for p in enc}
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in ids]
    groups = [{"params": rest, "lr": lr}]
    if enc:
        groups.append({"params": enc, "lr": lr * encoder_lr_mult})
    return torch.optim.Adam(groups)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def encoder_of(a, device):
    if a.encoder.lower() == "none":
        # --freeze_encoder true with encoder none = frozen random encoder (initialised by the run seed)
        layout = "random_frozen" if a.freeze_encoder else "scratch"
        return dict(MD.DEFAULT_ARCH), None, None, {"encoder": None, "layout": layout}
    arch, ta, nd = MD.read_encoder_dir(a.encoder)
    if MD.encoder_layout(ta) != "full":
        raise SystemExit("the dynamic task uses the full (corrected) input layout")
    consts = N.read_norm_dict({k: v for k, v in nd.items() if k in N.INPUT_KEYS})
    state = MD.load_state_dict(a.encoder, device)
    info = {"encoder": os.path.abspath(a.encoder), "encoder_md5": R.md5_file(os.path.join(a.encoder, "model.pt")),
            "pretrain_mask_rate": ta.get("mask_rate"), "pretrain_mask_unit": ta.get("mask_unit", "node"),
            "pretrain_mask_dedup": ta.get("mask_dedup", False)}
    return arch, consts, state, info


def fit_one(a, P, seed, lr, device):
    T.set_seed(seed)
    gae = MD.build_autoencoder(73, 11, P["arch"], device, P["state"])
    model = DY.DynModel(gae.graphLatentEncoder, P["arch"]["latent_dim"], a.freeze_encoder, hidden=a.hidden).to(device)
    opt = make_optimizer(model, lr, a.encoder_lr_mult)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10, min_lr=1e-5)
    enc_ref = [p.detach().clone() for p in model.encoder.parameters()]
    tr = P["train"]
    g = torch.Generator().manual_seed(seed)
    best, best_ep, best_state, hist = float("inf"), -1, None, []
    for ep in range(a.epochs):
        model.train()
        if a.freeze_encoder:
            model.encoder.eval()
        order = torch.randperm(len(tr), generator=g).tolist()
        tot = 0.0
        for i in range(0, len(order), a.batch_size):
            b = DY.to_device(DY.collate([tr[j] for j in order[i:i + a.batch_size]]), device)
            loss = DY.masked_mse(model(b), b["y"], b["mask"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(order[i:i + a.batch_size])
        vp = DY.predict(model, P["val"], 16, device)
        vl = float(sum(((p - it["y"]) ** 2).sum() for p, it in zip(vp, P["val"]))
                   / sum(it["y"].numel() for it in P["val"]))
        sch.step(vl)
        hist.append((tot / len(tr), vl))
        if vl < best:
            best, best_ep = vl, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep - best_ep >= a.early_stop:
            break
    model.load_state_dict(best_state)
    if a.freeze_encoder:
        assert all(torch.equal(p, r) for p, r in zip(model.encoder.parameters(), enc_ref)), "frozen encoder changed"
    val = DY.metrics(DY.predict(model, P["val"], 16, device), P["val"], P["disp_scale"])
    test = DY.metrics(DY.predict(model, P["test"], 16, device), P["test"], P["disp_scale"])
    return model, {"best_epoch": best_ep, "epochs_run": len(hist), "val_loss": best, "val": val, "test": test,
                   "history": hist}


def main(argv=None):
    a = parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    split = json.load(open(a.split))
    tr_ids = split["train"][: a.n_train]
    va_ids, te_ids = split["val"], split["test"]
    if a.limit_eval:
        va_ids, te_ids = va_ids[: a.limit_eval], te_ids[: a.limit_eval]
    if len(tr_ids) < a.n_train:
        raise SystemExit(f"split has {len(tr_ids)} training frames < {a.n_train}")
    arch, consts, state, info = encoder_of(a, device)
    log(f"loading {len(tr_ids)} / {len(va_ids)} / {len(te_ids)} frames")
    recs = DY.load_records(a.data_root, tr_ids + va_ids + te_ids)
    if consts is None:
        consts = N.fit_input_constants(recs[k][0]["x"].float() for k in tr_ids)
    gm_scale, disp_scale = DY.fit_scales(recs, tr_ids)
    mk = lambda ids: DY.build_items(recs, ids, consts, gm_scale, disp_scale, N.normalize_inputs)  # noqa: E731
    P = {"arch": arch, "state": state, "train": mk(tr_ids), "val": mk(va_ids), "test": mk(te_ids),
         "disp_scale": disp_scale}
    del recs
    d = os.path.join(a.out, "dynamic", a.config)
    os.makedirs(d, exist_ok=True)
    for seed in [int(s) for s in a.seeds.split(",")]:
        for lr in [float(v) for v in a.lrs.split(",")]:
            path = os.path.join(d, f"{os.path.splitext(os.path.basename(a.split))[0]}_seed{seed}_n{a.n_train}_lr{lr:g}.json")
            if os.path.exists(path):
                log(f"exists, skipped: {path}")
                continue
            t0 = time.time()
            model, res = fit_one(a, P, seed, lr, device)
            rec = {"task": "dynamic_story_disp", "config": a.config, "seed": seed, "lr": lr, "n_train": a.n_train,
                   "split": a.split, "ids_sha256": {"train": R.ids_sha256(tr_ids), "val": R.ids_sha256(va_ids),
                                                    "test": R.ids_sha256(te_ids)},
                   "encoder": info, "arch": arch, "freeze_encoder": a.freeze_encoder,
                   "recipe": {"epochs": a.epochs, "early_stop": a.early_stop, "batch_size": a.batch_size,
                              "hidden": a.hidden, "step_s": 0.02 * DY.STEP, "loss": "masked MSE, normalised",
                              "encoder_lr_mult": a.encoder_lr_mult},
                   "normalization": {"input": consts, "gm_scale": gm_scale, "disp_scale": disp_scale.tolist()},
                   "env": R.environment(), "minutes": (time.time() - t0) / 60, **res}
            R.write_json_atomic(path, rec)
            if a.save_model:
                torch.save({"model": model.state_dict()}, path[:-5] + ".pt")
            log(f"seed {seed} lr {lr:g}: best epoch {res['best_epoch']}, val series R2 {res['val']['series_R2']:.3f}, "
                f"test series R2 {res['test']['series_R2']:.3f}, peak R2 {res['test']['peak_R2']:.3f}")


if __name__ == "__main__":
    main()
