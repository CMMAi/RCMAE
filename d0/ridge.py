"""Closed-form ridge probe (scale-free, deterministic linear probe of frozen features).

Everything here is torch float64 (numpy linear algebra and torch in one process crash on the
development machine with a duplicate OpenMP runtime, so no np.linalg anywhere in this path).

  standardiser    mean / std of each feature over the TRAINING rows only; a feature whose train std
                  is zero, or below REL_TOL times its largest train |value| (float noise around a
                  constant), is dropped (its standardised value is set to 0). The rule is relative,
                  so multiplying a feature by any non-zero constant does not change which features
                  are kept, and the probe output is invariant to feature scale.
  ridge_path      W(alpha) = argmin ||Yc - Xc W||^2 + alpha ||W||^2 for every alpha of a grid, on
                  rows centred with their own means, so the intercept b = ybar - xbar W is NOT
                  penalised. Solved once per mask pattern by an eigendecomposition of the Gram
                  matrix (primal X'X when n >= p, dual XX' when n < p); all alphas then cost one
                  matrix product each. Columns of Y with a validity mask are fitted on their own valid
                  rows.
  select_alpha    argmax of a VALIDATION score over the grid (earliest = smallest alpha on ties);
                  it receives only the validation scores.
"""
import math

import torch

REL_TOL = 1e-10
DEFAULT_ALPHAS = [10.0 ** (k / 2) for k in range(-12, 9)]  # 1e-6 ... 1e4, half-decade steps


def _t(a):
    return torch.as_tensor(a, dtype=torch.float64)


class Standardiser:
    """Feature (or target) standardisation fitted on training rows only."""

    def __init__(self, X_train, mask=None, rel_tol=REL_TOL):
        X = _t(X_train)
        if mask is None:
            self.mean = X.mean(0)
            self.std = X.std(0, unbiased=False)
            amax = X.abs().max(0).values
        else:  # per-column statistics over the valid rows of that column (targets)
            m = torch.as_tensor(mask, dtype=torch.bool)
            cnt = m.sum(0).clamp_min(1).to(torch.float64)
            Xm = torch.where(m, X, torch.zeros_like(X))
            self.mean = Xm.sum(0) / cnt
            self.std = (torch.where(m, X - self.mean, torch.zeros_like(X)) ** 2).sum(0).div(cnt).sqrt()
            amax = Xm.abs().max(0).values
        self.keep = (self.std > 0) & (self.std > rel_tol * amax)
        self.std = torch.where(self.keep, self.std, torch.ones_like(self.std))

    @property
    def n_dropped(self):
        return int((~self.keep).sum())

    def transform(self, X):
        Z = (_t(X) - self.mean) / self.std
        return Z * self.keep.to(Z.dtype)

    def inverse(self, Z):
        return _t(Z) * self.std + self.mean


def _solve_path(Xc, yc, alphas):
    """Xc [n, p], yc [n, k] centred. Returns W [A, p, k]."""
    n, p = Xc.shape
    a = _t(alphas).view(-1, 1, 1)
    if n >= p:
        lam, V = torch.linalg.eigh(Xc.T @ Xc)
        lam = lam.clamp_min(0)
        Z = V.T @ (Xc.T @ yc)                       # [p, k]
        return V @ (Z.unsqueeze(0) / (lam.view(1, -1, 1) + a))
    lam, U = torch.linalg.eigh(Xc @ Xc.T)
    lam = lam.clamp_min(0)
    Z = U.T @ yc                                    # [n, k]
    return (Xc.T @ U) @ (Z.unsqueeze(0) / (lam.view(1, -1, 1) + a))


def ridge_path(X, Y, alphas, mask=None):
    """X [n, p], Y [n, C], mask [n, C] bool or None. Returns (W [A, p, C], b [A, C]).
    alpha = 0 is allowed only when the system is well posed."""
    X, Y = _t(X), _t(Y)
    A, (n, p), C = len(alphas), X.shape, Y.shape[1]
    W = torch.zeros(A, p, C, dtype=torch.float64)
    b = torch.zeros(A, C, dtype=torch.float64)
    if mask is None:
        patterns = {None: list(range(C))}
    else:
        m = torch.as_tensor(mask, dtype=torch.bool)
        patterns = {}
        for c in range(C):
            patterns.setdefault(m[:, c].numpy().tobytes(), []).append(c)
    for key, cols in patterns.items():
        rows = slice(None) if key is None else torch.as_tensor(mask, dtype=torch.bool)[:, cols[0]]
        Xr, Yr = X[rows], Y[rows][:, cols]
        if Xr.shape[0] == 0:
            continue
        xm, ym = Xr.mean(0), Yr.mean(0)
        Wc = _solve_path(Xr - xm, Yr - ym, alphas)  # [A, p, k]
        W[:, :, cols] = Wc
        b[:, cols] = ym.unsqueeze(0) - torch.einsum("p,apk->ak", xm, Wc)
    return W, b


def predict(X, W, b):
    """X [n, p]; W [A, p, C] / b [A, C] -> [A, n, C], or W [p, C] / b [C] -> [n, C]."""
    X = _t(X)
    if W.dim() == 3:
        return torch.einsum("np,apc->anc", X, W) + b.unsqueeze(1)
    return X @ W + b


def select_alpha(alphas, val_scores):
    """Index of the best validation score (NaN = -inf; ties -> earliest, i.e. the smallest alpha
    when the grid is increasing). Receives only validation scores."""
    s = [(-math.inf if (v is None or math.isnan(v)) else float(v)) for v in val_scores]
    if len(s) != len(alphas) or not s:
        raise ValueError("one validation score per alpha required")
    if all(v == -math.inf for v in s):
        raise ValueError("all validation scores are NaN")
    best = max(s)
    return s.index(best)


def feature_diagnostics(X_train):
    """PCA-free diagnostics of a raw training feature matrix [n, p]:
    std_mean     mean over features of the per-feature std (scale of the raw features)
    eff_rank     exp(entropy of the normalised singular values) of the centred matrix (Roy & Vetterli)
    eff_rank_std the same after standardisation
    num_rank     singular values above 1e-6 times the largest (centred raw matrix)"""
    X = _t(X_train)
    if X.numel() == 0 or X.shape[1] == 0:
        return {"std_mean": float("nan"), "eff_rank": float("nan"), "eff_rank_std": float("nan"), "num_rank": 0}
    out = {"std_mean": float(X.std(0, unbiased=False).mean())}
    st = Standardiser(X)
    for tag, M in (("eff_rank", X - X.mean(0)), ("eff_rank_std", st.transform(X))):
        s = torch.linalg.svdvals(M)
        tot = float(s.sum())
        if tot <= 0:
            out[tag] = 0.0
        else:
            q = s / tot
            q = q[q > 0]
            out[tag] = float(torch.exp(-(q * q.log()).sum()))
        if tag == "eff_rank":
            out["num_rank"] = int((s > 1e-6 * s.max()).sum()) if tot > 0 else 0
    return out
