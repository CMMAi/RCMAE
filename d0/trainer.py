"""Training with validation-only epoch selection.

`fit` never receives the test set: it trains on `train_data`, evaluates the whole validation set
after every epoch (one masked MSE over all valid cells, not a batch average), steps
ReduceLROnPlateau on that loss, and keeps the state of e* = argmin_e L_val(e) (earliest on ties).
The caller evaluates the test set once with `predict_all` after `fit` returns.

`step_fn(model, batch) -> (pred_n, target_n, mask_or_None)` adapts a task's model call.
"""
import copy
import random
import time

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from d0 import metrics as M
from Utils.training import build_optimizer


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def masked_mse(pred, target, mask=None):
    d = (pred - target) ** 2
    if mask is None:
        return d.mean()
    m = mask.to(d.dtype)
    return (d * m).sum() / m.sum().clamp_min(1.0)


@torch.no_grad()
def predict_all(model, data, step_fn, batch_size, device):
    """Concatenated (pred_n, target_n, mask) over the whole set, in dataset order."""
    model.eval()
    P, T, Mk = [], [], []
    for b in DataLoader(data, batch_size=batch_size, shuffle=False):
        b = b.to(device)
        p, t, m = step_fn(model, b)
        P.append(p.detach().float().cpu())
        T.append(t.detach().float().cpu())
        Mk.append(None if m is None else m.detach().cpu())
    mask = None if Mk[0] is None else torch.cat(Mk)
    return torch.cat(P), torch.cat(T), mask


def whole_set_loss(pred, target, mask=None):
    return float(masked_mse(pred.double(), target.double(), None if mask is None else mask))


def encoder_param_ids(model):
    return {id(p) for p in model.encoder.parameters()}


def build_group_optimizer(model, lr, encoder_lr_mult):
    """Discriminative lr: Adam with a 'head' group (every trainable parameter outside model.encoder) at
    lr and an 'encoder' group at lr * encoder_lr_mult."""
    enc = encoder_param_ids(model)
    head = [p for p in model.parameters() if p.requires_grad and id(p) not in enc]
    groups = [{"params": head, "lr": lr, "name": "head", "lr_mult": 1.0}]
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    if enc_params:
        groups.append({"params": enc_params, "lr": lr * encoder_lr_mult, "name": "encoder",
                       "lr_mult": float(encoder_lr_mult)})
    return torch.optim.Adam(groups, lr=lr)


def check_optimizer(model, opt):
    """Bug A guard: the optimizer must hold every trainable parameter (encoder and head)."""
    in_opt = {id(p) for g in opt.param_groups for p in g["params"]}
    n_opt = sum(p.numel() for g in opt.param_groups for p in g["params"])
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    head_in_opt = in_opt >= {id(p) for p in model.downstream_head.parameters()}
    all_in_opt = in_opt >= {id(p) for p in model.parameters() if p.requires_grad}
    if n_opt != n_trainable or not head_in_opt or not all_in_opt:
        raise RuntimeError("optimizer does not cover every trainable parameter (bug A)")
    return n_opt, n_trainable, head_in_opt


def _abs_diff(params, ref):
    return float(sum((p.detach() - q).abs().sum() for p, q in zip(params, ref)))


def fit(model, train_data, val_data, step_fn, *, epochs, lr, batch_size, eval_batch_size, device, seed,
        groups, sch_factor=0.5, patience=10, min_lr=1e-4, early_stop=0, log=None,
        lpft_epochs=0, lpft_lr=None, encoder_lr_mult=1.0):
    """Returns dict(history, best_epoch, best_stage, best_state, optimizer_info, wall_min).

    Opt-in fine-tuning options (the defaults give the plain recipe, bit-identical):
      lpft_epochs K > 0 : LP-FT (Kumar et al., ICLR 2022). Stage 1 = epochs 0..K-1 with the encoder
                          frozen and only the head trained at lpft_lr (default lr); stage 2 = epochs
                          K..epochs-1 with everything trainable at lr. Each stage gets a fresh Adam and
                          a fresh ReduceLROnPlateau. Selection is argmin whole-validation MSE over BOTH
                          stages; best_stage says which stage e* fell in. early_stop counts only in
                          stage 2 (its counter restarts at epoch K).
      encoder_lr_mult m : the encoder parameters form their own param group at lr * m (head at lr);
                          with LP-FT it applies to stage 2. The scheduler's min_lr is scaled by m for
                          that group, so plateau reductions keep the ratio m.
    """
    lpft_epochs = int(lpft_epochs)
    lpft = lpft_epochs > 0
    lpft_lr = lr if lpft_lr is None else lpft_lr
    enc_params = list(model.encoder.parameters())
    if lpft:
        if not 0 < lpft_epochs < epochs:
            raise ValueError(f"lpft_epochs must be in 1..epochs-1 (got {lpft_epochs}, epochs {epochs})")
        if not any(p.requires_grad for p in enc_params):
            raise ValueError("LP-FT needs a trainable encoder (stage 2 fine-tunes it); got a frozen encoder")
    enc_grad0 = [p.requires_grad for p in enc_params]

    def start_stage(stage):
        if stage == 1:
            for p in enc_params:
                p.requires_grad_(False)
            opt = build_optimizer(model, lpft_lr)  # head only: the encoder is frozen
            mins = min_lr
        else:
            if lpft:
                for p, g in zip(enc_params, enc_grad0):
                    p.requires_grad_(g)
            if encoder_lr_mult == 1.0:
                opt = build_optimizer(model, lr)  # bug A fix: every trainable parameter, encoder and head
                mins = min_lr
            else:
                opt = build_group_optimizer(model, lr, encoder_lr_mult)
                mins = None
        n_opt, n_trainable, head_in_opt = check_optimizer(model, opt)  # before anything else uses opt
        if mins is None:
            mins = [min_lr * g.get("lr_mult", 1.0) for g in opt.param_groups]
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", factor=sch_factor, patience=patience, min_lr=mins)
        enc_ids = encoder_param_ids(model)
        st = {"n_params_optimized": int(n_opt), "n_params_trainable": int(n_trainable),
              "n_params_encoder_trainable": int(sum(p.numel() for p in enc_params if p.requires_grad)),
              "n_params_head_trainable": int(sum(p.numel() for p in model.parameters()
                                                 if p.requires_grad and id(p) not in enc_ids)),
              "lr_initial": [float(g["lr"]) for g in opt.param_groups]}
        if len(opt.param_groups) > 1:
            st["param_groups"] = [{"name": g.get("name"), "lr_initial": float(g["lr"]), "min_lr": float(m),
                                   "n_params": int(sum(p.numel() for p in g["params"]))}
                                  for g, m in zip(opt.param_groups, mins)]
        return opt, sch, n_opt, n_trainable, head_in_opt, st

    stage = 1 if lpft else 2
    opt, sch, n_opt, n_trainable, head_in_opt, st_info = start_stage(stage)
    stage_info = {stage: st_info}
    n_head = sum(p.numel() for p in model.downstream_head.parameters())
    gen = torch.Generator()
    gen.manual_seed(seed)
    loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, generator=gen)
    head0 = [p.detach().clone() for p in model.downstream_head.parameters()]
    enc0 = [p.detach().clone() for p in enc_params] if lpft else None
    enc_k = None
    hist = {"train_loss": [], "val_loss": [], "val_macro_R2": [], "lr": []}
    if lpft:
        hist["stage"] = []
    if encoder_lr_mult != 1.0:
        hist["lr_encoder"] = []
    best_state, best_loss, best_ep, since = None, float("inf"), -1, 0
    t0 = time.time()
    for ep in range(epochs):
        if lpft and ep == lpft_epochs:  # stage 2: unfreeze, fresh optimizer and scheduler
            enc_k = [p.detach().clone() for p in enc_params]
            stage = 2
            opt, sch, n_opt, n_trainable, head_in_opt, stage_info[2] = start_stage(2)
            since = 0
            if log:
                log(f"LP-FT stage 2 from epoch {ep}: encoder unfrozen, lr {lr:g}"
                    + (f", encoder lr x{encoder_lr_mult:g}" if encoder_lr_mult != 1.0 else ""))
        model.train()
        tot, cnt = 0.0, 0.0
        for b in loader:
            b = b.to(device)
            p, t, m = step_fn(model, b)
            loss = masked_mse(p, t, m)
            opt.zero_grad()
            loss.backward()
            opt.step()
            w = float(m.sum()) if m is not None else float(t.numel())
            tot += float(loss) * w
            cnt += w
        pv, tv, mv = predict_all(model, val_data, step_fn, eval_batch_size, device)
        lval = whole_set_loss(pv, tv, mv)
        # R2 per group is invariant to the per-group scale, so the normalised values suffice
        vm = M.evaluate(tv.numpy(), pv.numpy(), groups, np.ones(tv.shape[1]), mask=None if mv is None else mv.numpy())
        hist["train_loss"].append(tot / max(cnt, 1.0))
        hist["val_loss"].append(lval)
        hist["val_macro_R2"].append(vm["macro_R2"])
        hist["lr"].append(opt.param_groups[0]["lr"])
        if lpft:
            hist["stage"].append(stage)
        if encoder_lr_mult != 1.0:
            eg = [g for g in opt.param_groups if g.get("name") == "encoder"]
            hist["lr_encoder"].append(eg[0]["lr"] if eg else None)
        sch.step(lval)
        if lval < best_loss:  # strict: ties keep the earliest epoch
            best_loss, best_ep, since = lval, ep, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            since += 1
        if log and (ep % 20 == 0 or ep == epochs - 1):
            log(f"ep {ep:4d} train {hist['train_loss'][-1]:.6f} val {lval:.6f} valR2 {vm['macro_R2']:.4f} lr {hist['lr'][-1]:.2e}"
                + (f" stage {stage}" if lpft else ""))
        if early_stop and stage == 2 and since >= early_stop:
            break
    wall = (time.time() - t0) / 60
    assert best_ep == M.select_epoch(hist["val_loss"])
    best_stage = (1 if best_ep < lpft_epochs else 2) if lpft else None
    head_change = float(sum((p.detach() - q).abs().sum() for p, q in zip(model.downstream_head.parameters(), head0)))
    info = {"optimizer": "Adam", "n_params_optimized": int(n_opt), "n_params_trainable": int(n_trainable),
            "n_params_model": int(sum(p.numel() for p in model.parameters())), "n_params_head": int(n_head),
            "head_in_optimizer": bool(head_in_opt), "head_abs_change_after_training": head_change,
            "epochs_run": len(hist["val_loss"])}
    if encoder_lr_mult != 1.0:
        info["encoder_lr_mult"] = float(encoder_lr_mult)
        info["param_groups"] = stage_info[2].get("param_groups")
    if lpft:
        info["lpft"] = {"lpft_epochs": lpft_epochs, "lpft_lr": float(lpft_lr), "best_stage": best_stage,
                        "stage1": dict(stage_info[1], epochs=lpft_epochs),
                        "stage2": dict(stage_info[2], epochs=len(hist["val_loss"]) - lpft_epochs),
                        "encoder_abs_change_stage1": _abs_diff(enc_k, enc0),
                        "encoder_abs_change_stage2": _abs_diff(enc_params, enc_k)}
    return {"history": hist, "best_epoch": best_ep, "best_stage": best_stage, "best_state": best_state,
            "optimizer_info": info, "wall_min": wall}
