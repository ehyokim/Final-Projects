#!/usr/bin/env python3
r"""Replicate Figure 1(a, b) of Ji & Telgarsky (2019),
"Gradient descent aligns the layers of deep linear networks" (arXiv:1810.02032).

    Fig. 1a  a 1-layer and an L-layer linear network trained on the same separable
             data both converge in direction to the max-margin predictor u_bar.
    Fig. 1b  the risk goes to 0 and every layer becomes rank-1:
             ||W_k||_2 / ||W_k||_F -> 1.

A third figure (diagnostics) checks the other claims of Theorems 3.6 / 3.7 and the
invariants used in their proofs, so you can see the assumptions doing their job.

Setting (Section 1.2)
---------------------
x_i in R^d, ||x_i|| <= 1, y_i in {-1, +1}, z_i := y_i x_i.  The data must be linearly
separable *through the origin* (no bias term): some unit u has <u, z_i> > 0 for all i.
Network: W_k in R^{d_k x d_{k-1}}, d_0 = d, d_L = 1, w_prod := (W_L ... W_1)^T, and
R(W) = (1/n) sum_i l(<w_prod, z_i>).

How each assumption is met
--------------------------
1.1  l' < 0 continuous, l(-inf) = inf, l(+inf) = 0  ->  logistic (default) or exp.
1.2  grad R(W(0)) != 0 and R(W(0)) <= R(0) = l(0)  ->  a random Gaussian init is
     redrawn until both hold (we sample the Gaussian *conditioned* on 1.2), or use
     --init zero-first (W_1(0) = 0, W_k(0) random: Appendix A shows this satisfies 1.2).
2.7  the support vectors span R^d  ->  checked on the exact SVM solution; the data
     set is redrawn until it holds.
3.1  l' is beta-Lipschitz and |l'| <= G  ->  logistic: beta = 1/4, G = 1.  The exp
     loss fails 3.1, so the GD theorems (3.6, 3.7) do not cover it; only the
     gradient-flow ones do.
3.5  step size.  --step selects one of three rules:
       theory    exactly Assumption 3.5: eta_t = min{1/beta(R_t), 1} with
                 beta(R) = 2 L^2 R^(2L-2) (beta + G), and R_t kept so that
                 W(t) in B(R_t - 1), raised only when W(t+1) leaves B(R_t - 1).
                 Provably covered, but very small steps for deep networks.
       armijo    (default) the line search the paper says can meet 3.5:
                 backtracking until R(W(t+1)) <= R(W(t)) - eta_t/2 ||grad R||^2
                 (eq. 3.3, the inequality every GD proof uses), with eta_t <= 1
                 and eta_t ||dR/dW_k||_F <= 1 (eq. C.6).
       constant  a fixed --lr.  Practical, and probably what Fig. 1 used, but
                 constant steps are outside the paper's theorems (Section 4).

Usage
-----
    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # once
    .venv/bin/python ex.py                          # d = 2, L = 4, armijo, 1e5 its (~7 s)
    .venv/bin/python ex.py --layers 6 --dim 5 --width 8
    .venv/bin/python ex.py --step theory --iters 2000000    # literal Assumption 3.5
    .venv/bin/python ex.py --help
    .venv/bin/python sweep.py                       # the same experiment for L = 1..10

Outputs (results/L{L}_d{dim}_{step}_seed{seed}/, every figure as .png and .pdf)
    fig1a_margin            data, max-margin direction, w_prod(t) of the 1- and L-layer nets
    fig1b_alignment         risk and ||W_k||_2/||W_k||_F, first --fig1b-iters its (paper: 250)
    fig1b_alignment_logx    the same over the whole run, log x-axis
    diagnostics             alignment, direction, margin, norms, and the proof invariants
    run_L*.npz / .csv       every recorded statistic;  data.npz;  summary.json

Note: convergence in direction to u_bar is only logarithmic in t (as for logistic
regression, Soudry et al. 2018), and the paper's step size is capped at 1, so the
angle to u_bar shrinks slowly; summary.json and the diagnostics give the final angles.
README.md explains the choices made here and the results.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.collections  # noqa: E402
import matplotlib.colors  # noqa: E402
import matplotlib.legend_handler  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402


# =============================================================================
# Losses (Assumptions 1.1 and 3.1)
# =============================================================================
@dataclass(frozen=True)
class Loss:
    name: str
    beta: float | None  # Lipschitz constant of l' (Assumption 3.1); None: not global
    G: float | None     # sup |l'| (Assumption 3.1); None: unbounded

    def value(self, m):
        if self.name == "logistic":
            return np.logaddexp(0.0, -m)        # ln(1 + e^{-m}), overflow-safe
        return np.exp(-m)

    def deriv(self, m):
        if self.name == "logistic":
            return -np.exp(-np.logaddexp(0.0, m))  # -1 / (1 + e^{m}), overflow-safe
        return -np.exp(-m)

    @property
    def at_zero(self) -> float:
        return float(self.value(np.array(0.0)))


LOSSES = {"logistic": Loss("logistic", 0.25, 1.0), "exp": Loss("exp", None, None)}


def _unit(v):
    return v / np.linalg.norm(v)


# =============================================================================
# Data: separable through the origin, ||x|| <= 1, exact max-margin solution
# =============================================================================
def make_data(n, d, rng, sep=2.0, long_std=1.0, short_std=0.35, shift=0.8, gap=0.2):
    """Two elongated Gaussian clouds (labels +1 / -1) on either side of a hyperplane
    through the origin.  Points with y<u*, x> < gap are redrawn, which guarantees
    homogeneous separability (no bias) with a positive margin; with these defaults
    that trims only a far tail, so the clouds still look Gaussian.  The clouds are
    tilted and shifted so the max-margin direction u_bar differs from u*.
    Finally X is rescaled so that max_i ||x_i|| = 1 (the paper's ||x_i|| <= 1)."""
    u_star = _unit(rng.standard_normal(d))
    if d > 1:
        perp = rng.standard_normal(d)
        perp = _unit(perp - (perp @ u_star) * u_star)
        theta = rng.uniform(-np.pi / 6, np.pi / 6)          # long axis ~ along boundary
        long_axis = np.cos(theta) * perp + np.sin(theta) * u_star
        s = rng.standard_normal(d)
        s = shift * _unit(s - (s @ u_star) * u_star)         # common offset, keeps gap
    else:
        long_axis, s = u_star.copy(), np.zeros(d)
    xs, ys = [], []
    have = 0
    while have < n:
        m = 2 * (n - have) + 16
        y = rng.choice([-1.0, 1.0], size=m)
        noise = short_std * rng.standard_normal((m, d)) + np.sqrt(
            long_std**2 - short_std**2) * rng.standard_normal((m, 1)) * long_axis
        x = y[:, None] * sep * u_star + s + noise
        keep = y * (x @ u_star) >= gap
        xs.append(x[keep])
        ys.append(y[keep])
        have += int(keep.sum())
    X = np.concatenate(xs)[:n]
    y = np.concatenate(ys)[:n]
    X = X / np.linalg.norm(X, axis=1).max()
    return X, y


def max_margin(Z, rng, max_sweeps=50_000):
    """Exact hard-margin SVM through the origin:  min ||w||^2  s.t.  <w, z_i> >= 1.
    Dual coordinate ascent finds the active set; the KKT system on that set is then
    solved exactly and verified.  Returns u_bar = w/||w||, gamma = 1/||w||, and the
    support-vector indices S (those with a positive dual variable)."""
    n, d = Z.shape
    sq = np.einsum("ij,ij->i", Z, Z)
    alpha = np.zeros(n)
    w = np.zeros(d)
    for sweep in range(max_sweeps):
        for i in rng.permutation(n):
            a_new = max(0.0, alpha[i] + (1.0 - Z[i] @ w) / sq[i])
            if a_new != alpha[i]:
                w += (a_new - alpha[i]) * Z[i]
                alpha[i] = a_new
        if sweep % 5 == 4:
            S = np.flatnonzero(alpha > 1e-9 * alpha.max())
            if 0 < len(S) <= d:
                ZS = Z[S]
                try:
                    a_S = np.linalg.solve(ZS @ ZS.T, np.ones(len(S)))
                except np.linalg.LinAlgError:
                    continue
                w_ex = ZS.T @ a_S
                # KKT: dual feasible (a_S > 0), primal feasible, tight on S by construction
                if np.all(a_S > 0) and (Z @ w_ex).min() >= 1.0 - 1e-10:
                    norm = np.linalg.norm(w_ex)
                    return w_ex / norm, 1.0 / norm, S
    raise RuntimeError("SVM did not converge: is the data separable through the origin?")


def build_dataset(n, d, rng, max_tries=200):
    """Draw data until Assumption 2.7 (support vectors span R^d) holds."""
    for tries in range(1, max_tries + 1):
        X, y = make_data(n, d, rng)
        Z = y[:, None] * X
        ubar, gamma, S = max_margin(Z, rng)
        if np.linalg.matrix_rank(Z[S]) == d:
            return dict(X=X, y=y, Z=Z, ubar=ubar, gamma=gamma, S=S, tries=tries)
    raise RuntimeError(f"Assumption 2.7 failed on {max_tries} draws")


# =============================================================================
# Deep linear network: risk and exact gradients
# =============================================================================
def risk_and_grads(Ws, Z, loss):
    """R(W), [dR/dW_k], w_prod, margins <w_prod, z_i>.  With g := grad R(w_prod),
    dR/dW_k = (W_L...W_{k+1})^T g^T (W_{k-1}...W_1)^T   (Section 2), a rank-1 matrix."""
    d = Z.shape[1]
    P = [np.eye(d)]                      # P[k] = W_k ... W_1   (d_k x d)
    for W in Ws:
        P.append(W @ P[-1])
    w = P[-1].ravel()
    m = Z @ w
    R = float(loss.value(m).mean())
    g = Z.T @ loss.deriv(m) / len(m)     # grad R(w_prod) in R^d
    grads = [None] * len(Ws)
    left = np.ones(1)                    # W_L ... W_{k+1} as a vector of length d_k
    for k in reversed(range(len(Ws))):
        grads[k] = np.outer(left, P[k] @ g)
        left = left @ Ws[k]
    return R, grads, w, m


def risk_only(Ws, Z, loss):
    v = Ws[-1]
    for W in reversed(Ws[:-1]):
        v = v @ W
    return float(loss.value(Z @ v.ravel()).mean())


def constant_D(Ws0):
    """D of Lemma 2.6 (depends only on the initialization)."""
    fro2 = [np.sum(W * W) for W in Ws0]
    D = max(fro2) - fro2[-1]
    for k in range(len(Ws0) - 1):
        A = Ws0[k] @ Ws0[k].T - Ws0[k + 1].T @ Ws0[k + 1]
        D += np.linalg.norm(A, 2)
    return float(D)


# =============================================================================
# Initialization (Assumption 1.2)
# =============================================================================
def draw_init(dims, mode, scale, rng):
    Ws = []
    for k in range(len(dims) - 1):
        d_in, d_out = dims[k], dims[k + 1]
        W = rng.standard_normal((d_out, d_in))
        if mode == "equal-norm":                 # every layer has ||W_k||_F = scale
            W *= scale / np.linalg.norm(W)
        else:                                    # N(0, scale^2 / fan_in)
            W *= scale / np.sqrt(d_in)
        if mode == "zero-first" and k == 0:
            W[:] = 0.0
        Ws.append(W)
    return Ws


def init_satisfying_1_2(dims, mode, scale, Z, loss, rng, max_draws=10_000):
    """Redraw until R(W(0)) <= l(0) and grad R(W(0)) != 0 (Assumption 1.2)."""
    l0 = loss.at_zero
    for draw in range(1, max_draws + 1):
        Ws = draw_init(dims, mode, scale, rng)
        R0, G, _, _ = risk_and_grads(Ws, Z, loss)
        gnorm = np.sqrt(sum(np.sum(g * g) for g in G))
        if R0 <= l0 * (1 + 1e-12) and gnorm > 1e-10:
            return Ws, dict(draws=draw, risk0=R0, loss_at_0=l0, grad_norm0=float(gnorm))
    raise RuntimeError("could not satisfy Assumption 1.2; try a smaller --init-scale")


def seed_streams(seed):
    """Independent random streams for one seed: [data, init of an L-layer network with
    L >= 2, init of the 1-layer network].  Every call starts them afresh, so a run is
    fixed by (seed, L) alone: `ex.py -L 6` and the L = 6 run of sweep.py coincide, and
    the 1-layer run is the same whether it is the baseline or the main run."""
    return [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]


def init_rng(seed, L):
    return seed_streams(seed)[2 if L == 1 else 1]


# =============================================================================
# Gradient descent with statistics
# =============================================================================
def log_schedule(iters, dense_until=250, n_lin=400, n_geo=250):
    """Iterations at which statistics are recorded: every iteration up to
    dense_until (the paper's Fig. 1b window), evenly spaced (linear-x plots), and
    geometrically spaced (log-x plots)."""
    dense = np.linspace(0, dense_until, min(dense_until, 2000) + 1)
    lin = np.linspace(0, iters, n_lin)
    geo = np.geomspace(1, max(iters, 1), n_geo)
    ts = np.unique(np.concatenate([[0, iters], dense, lin, geo]).round().astype(np.int64))
    return ts[(ts >= 0) & (ts <= iters)]


def _objarr(mats):
    """1-D object array of matrices (np.array(..., dtype=object) fails on some shapes)."""
    out = np.empty(len(mats), dtype=object)
    for i, M in enumerate(mats):
        out[i] = M
    return out


def top_singular(W):
    if not np.any(W):
        return 0.0, None, None
    U, s, Vt = np.linalg.svd(W, full_matrices=False)
    return float(s[0]), U[:, 0], Vt[0]


def run_gd(Ws0, Z, loss, ubar, *, iters, step, lr, label="", dense_until=250):
    L = len(Ws0)
    Ws = [W.copy() for W in Ws0]
    R, G, w, m = risk_and_grads(Ws, Z, loss)
    R_init = R
    fro2_0 = np.array([np.sum(W * W) for W in Ws0])
    D = constant_D(Ws0)
    ball = np.sqrt(fro2_0.max()) + 1.0          # R_t of Assumption 3.5 (R_0 >= 1)
    lip = None
    if step == "theory":
        if loss.beta is None:
            raise SystemExit("--step theory needs Assumption 3.1 (beta, G); "
                             "use --loss logistic")
        lip = loss.beta + loss.G

    log_ts = set(log_schedule(iters, dense_until).tolist())
    H = {k: [] for k in ("t", "eta", "eff_time", "risk", "grad_norm", "w", "w_norm",
                         "cos_w_ubar", "norm_margin", "cor_margin", "v1_ubar",
                         "fro", "spec", "adj", "fro_gap", "balance_dev", "ball")}
    eta_prev, eff_time, n_increase, stop_reason = None, 0.0, 0, "max iterations"
    t0 = time.time()
    t = 0
    while True:
        gn2 = sum(float(np.sum(g * g)) for g in G)
        done = t >= iters
        if not done and gn2 == 0.0:
            done, stop_reason = True, "exact critical point"
        # ---- step size for this iteration --------------------------------------
        eta = np.nan
        if not done:
            if step == "constant":
                eta = lr
            elif step == "theory":
                eta = min(1.0 / (2 * L**2 * ball ** (2 * L - 2) * lip), 1.0)
            else:  # armijo with sufficient-decrease constant 1/2 (eq. 3.3)
                cap = min(1.0, 1.0 / max(np.linalg.norm(g) for g in G))  # eta<=1, C.6
                eta = cap if eta_prev is None else min(cap, 2.0 * eta_prev)
                while risk_only([W - eta * g for W, g in zip(Ws, G)], Z, loss) > R - 0.5 * eta * gn2:
                    eta *= 0.5
                    if eta < 1e-14 * cap:
                        done, stop_reason, eta = True, "float precision (risk ~ 0)", np.nan
                        break
        # ---- record --------------------------------------------------------------
        if t in log_ts or done:
            svd = [top_singular(W) for W in Ws]
            fro = np.array([np.linalg.norm(W) for W in Ws])
            spec = np.array([s[0] for s in svd])
            wn = np.linalg.norm(w)
            H["t"].append(t)
            H["eta"].append(eta)
            H["eff_time"].append(eff_time)
            H["risk"].append(R)
            H["grad_norm"].append(np.sqrt(gn2))
            H["w"].append(w.copy())
            H["w_norm"].append(wn)
            H["cos_w_ubar"].append(w @ ubar / wn if wn > 0 else np.nan)
            H["norm_margin"].append(m.min() / wn if wn > 0 else np.nan)
            H["cor_margin"].append(m.min() / np.prod(fro) if np.all(fro > 0) else np.nan)
            H["v1_ubar"].append(abs(svd[0][2] @ ubar) if svd[0][2] is not None else np.nan)
            H["fro"].append(fro)
            H["spec"].append(spec)
            H["adj"].append([abs(svd[k + 1][2] @ svd[k][1])
                             if svd[k][1] is not None and svd[k + 1][2] is not None else np.nan
                             for k in range(L - 1)])
            H["fro_gap"].append(fro**2 - spec**2)
            dev = (fro**2 - fro2_0)
            H["balance_dev"].append(float(dev.max() - dev.min()) if L > 1 else 0.0)
            H["ball"].append(ball if step == "theory" else np.nan)
        if done:
            break
        # ---- update --------------------------------------------------------------
        Ws = [W - eta * g for W, g in zip(Ws, G)]
        R_new, G, w, m = risk_and_grads(Ws, Z, loss)
        if R_new > R:
            n_increase += 1
        R = R_new
        eff_time += eta
        eta_prev = eta
        if step == "theory":
            mf = max(np.linalg.norm(W) for W in Ws)
            if mf > ball - 1.0:                  # W(t+1) left B(R_t - 1): grow R_t
                ball = mf + 1.0
        t += 1
        if iters >= 200_000 and t % (iters // 10) == 0:
            print(f"    [{label}] t = {t:,}/{iters:,}  risk = {R:.3e}  "
                  f"({time.time() - t0:.0f}s)", flush=True)

    hist = {k: np.asarray(v, dtype=float) for k, v in H.items()}
    hist["t"] = hist["t"].astype(np.int64)
    hist.update(Ws0=_objarr(Ws0), Ws_final=_objarr(Ws))
    info = dict(L=L, D=D, risk_W0=R_init, iterations_run=int(hist["t"][-1]),
                stop_reason=stop_reason, risk_increases=n_increase,
                seconds=round(time.time() - t0, 2))
    return hist, info


# =============================================================================
# Plots
# =============================================================================
# Reference palette (validated): categorical slots in their documented order (only
# slots 1-2 are used, for the two classes), and the blue ordinal ramp, steps 250..700
# (250 is the lightest step an ordinal ramp may use on a white surface).
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE_RAMP = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd",
             "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
INK, INK2, RUN1 = "#191919", "#666666", "#9a9a9a"   # L-layer run = INK, 1-layer = RUN1


def _style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 10,
        "axes.titlecolor": INK, "text.color": INK, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#c2c2c2",
        "axes.linewidth": 0.8, "axes.grid": True, "grid.color": "#e7e7e7",
        "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "savefig.dpi": 200,
        "savefig.bbox": "tight", "mathtext.fontset": "dejavusans",
    })


def layer_colors(L):
    """Color of layer k = 1..L: the ordinal blue ramp at relative depth (k-1)/(L-1),
    so for every depth the input layer W_1 is lightest and the output layer W_L darkest
    (depths are compared side by side, and L > 8 rules out one hue per layer)."""
    if L == 1:
        return [BLUE_RAMP[-1]]
    if L <= len(BLUE_RAMP):
        return [BLUE_RAMP[i] for i in np.linspace(0, len(BLUE_RAMP) - 1, L).round().astype(int)]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("ramp", BLUE_RAMP)
    return [matplotlib.colors.to_hex(cmap(v)) for v in np.linspace(0, 1, L)]


class RampKey:
    """Legend key for the layer ramp: a line made of one short segment per color."""

    def __init__(self, colors, lw=2.4):
        self.colors, self.lw = list(colors), lw


class _RampHandler(matplotlib.legend_handler.HandlerBase):
    def create_artists(self, legend, key, xdescent, ydescent, width, height, fontsize, trans):
        xs = np.linspace(-xdescent, width - xdescent, len(key.colors) + 1)
        yc = height / 2 - ydescent
        segs = [[(xs[i], yc), (xs[i + 1], yc)] for i in range(len(key.colors))]
        return [matplotlib.collections.LineCollection(segs, colors=key.colors,
                                                      linewidths=key.lw, transform=trans)]


RAMP_HANDLER = {RampKey: _RampHandler()}


def _marks(x, k=14, log=False):
    """Indices of ~k points evenly spaced along x (linear or log)."""
    lo, hi = (np.log(x[0]), np.log(x[-1])) if log else (x[0], x[-1])
    targets = np.exp(np.linspace(lo, hi, k)) if log else np.linspace(lo, hi, k)
    return sorted(set(np.clip(np.searchsorted(x, targets), 0, len(x) - 1).tolist()))


def _save(fig, base, tight=True):
    """Write base.png and base.pdf.  tight=False keeps the figure's own size, so a
    figure laid out by hand comes out the same size whatever its legend holds."""
    for ext in ("png", "pdf"):    # (bbox_inches=None would fall back to rcParams: tight)
        fig.savefig(f"{base}.{ext}", bbox_inches="tight" if tight else fig.bbox_inches)
    plt.close(fig)


def _ref_line(ax, y, text):
    ax.axhline(y, color=INK2, lw=1.1, ls=(0, (6, 4)), zorder=1)
    ax.annotate(text, xy=(1, y), xycoords=("axes fraction", "data"), xytext=(-2, 3),
                textcoords="offset points", ha="right", va="bottom", color=INK2, fontsize=8)


def fig1a_frame(data, hists, radius="log"):
    """Geometry shared by every Fig. 1a panel drawn from it: the plotting plane, the map
    that brings the iterates w_prod(t) into the data window, and the axis box.  It is
    computed from all the runs in `hists`, so panels built from one frame (one per depth,
    say) use identical scales and can be compared directly."""
    X, ubar = data["X"], data["ubar"]
    d = X.shape[1]
    if d == 2:
        B, labels = np.eye(2), (r"$x_1$", r"$x_2$")
    else:
        # Plane spanned by u_bar and the main direction in which the iterates deviate
        # from u_bar, so the plot shows the approach to u_bar rather than hiding it in
        # the d - 2 dropped coordinates.  (True angles are printed with the plot.)
        Wd = np.vstack([h["w"] for h in hists])
        nrm = np.linalg.norm(Wd, axis=1)
        Wd = Wd[nrm > 0] / nrm[nrm > 0, None]      # directions of all logged iterates
        Wd = Wd - np.outer(Wd @ ubar, ubar)
        if np.linalg.norm(Wd) < 1e-12:            # iterates exactly on u_bar: use the data
            Wd = X - np.outer(X @ ubar, ubar)
        e2 = np.linalg.svd(Wd, full_matrices=False)[2][0]
        e2 = _unit(e2 - (e2 @ ubar) * ubar)
        B, labels = np.stack([ubar, e2]), (r"$\langle x, \bar u\rangle$",
                                           r"$\langle x, e_2\rangle$,  $e_2 \perp \bar u$")
    # ||w_prod(t)|| grows like log(t)/gamma, far beyond the data (||x|| <= 1), so the
    # paths are mapped into the data window.  'linear': one common factor c (shape kept).
    # 'log': every iterate keeps its exact direction, radius c*log(1 + ||w||), so the
    # early turn toward u_bar (at small ||w||) stays visible next to the long tail.
    big = max(np.linalg.norm(h["w"] @ B.T, axis=1).max() for h in hists)
    if radius == "linear":
        c = 1.15 / big
        fit = lambda T: c * T  # noqa: E731
    else:
        c = 1.15 / np.log1p(big)

        def fit(T):
            r = np.linalg.norm(T, axis=1, keepdims=True)
            return T / np.where(r > 0, r, 1.0) * c * np.log1p(r)
    P = X @ B.T
    pts = np.vstack([P] + [fit(h["w"] @ B.T) for h in hists] + [np.zeros((1, 2))])
    lo, hi = pts.min(0), pts.max(0)
    pad = 0.08 * (hi - lo).max()
    return dict(B=B, labels=labels, fit=fit, P=P,
                box=(lo[0] - pad, hi[0] + pad, lo[1] - pad, hi[1] + pad))


def draw_fig1a(ax, data, frame, runs, main, size=1.0):
    """Data, max-margin direction and boundary, and the path of w_prod(t) of every run in
    `runs` ({depth: history}): depth `main` in ink, any other in gray.  `size` scales
    every mark (for small panels)."""
    y = data["y"]
    P, fit, B = frame["P"], frame["fit"], frame["B"]
    x0, x1, y0, y1 = frame["box"]
    area = size * size
    pos = y > 0
    ax.scatter(P[pos, 0], P[pos, 1], marker="+", s=26 * area, lw=0.9 * size, c=SLOTS[0],
               alpha=0.75, label=r"$y=+1$", zorder=2)
    ax.scatter(P[~pos, 0], P[~pos, 1], marker="_", s=26 * area, lw=1.1 * size, c=SLOTS[1],
               alpha=0.85, label=r"$y=-1$", zorder=2)

    for Lr in sorted(runs, key=lambda k: (k == main, k)):    # main run last, on top
        h = runs[Lr]
        T = fit(h["w"] @ B.T)
        idx = _marks(h["t"].astype(float) + 1, k=16, log=True)
        col, ms, z = (INK, 6.0 * size, 5) if Lr == main else (RUN1, 5.5 * size, 4)
        name = "1 layer" if Lr == 1 else f"{Lr} layers"
        ax.plot(T[:, 0], T[:, 1], color=col, lw=1.5 * size, zorder=z)
        ax.plot(T[idx, 0], T[idx, 1], ls="none", marker="D", ms=ms, color=col, mec="white",
                mew=0.8 * size, zorder=z + 0.1, label=name + r": $w_{\rm prod}(t)$")
        ax.plot(*T[0], marker="o", ms=ms + size, color="white", mec=col, mew=1.5 * size,
                zorder=z + 0.2)
        ax.plot(*T[-1], marker="D", ms=ms + 4 * size, color=col, mec="white",
                mew=1.2 * size, zorder=z + 0.2)
    ax.plot([], [], ls="none", marker="o", ms=6, color="white", mec=INK2, mew=1.5,
            label=r"start $w_{\rm prod}(0)$")

    def to_edge(v):  # largest s with s * v inside the axes box (origin is inside)
        s = np.inf
        for i, (lo, hi) in enumerate(((x0, x1), (y0, y1))):
            if v[i] > 1e-12:
                s = min(s, hi / v[i])
            elif v[i] < -1e-12:
                s = min(s, lo / v[i])
        return s

    # Reference lines through the origin, named in the legend (trajectories end on the
    # u_bar ray, so a label at its end would sit on top of them).
    ub = _unit(B @ data["ubar"])
    perp = np.array([-ub[1], ub[0]])
    ax.plot([0, to_edge(ub) * ub[0]], [0, to_edge(ub) * ub[1]], color=INK2, lw=1.1 * size,
            ls=(0, (6, 4)), zorder=1, label=r"max-margin direction $\bar u$")
    ax.plot([to_edge(-perp) * -perp[0], to_edge(perp) * perp[0]],
            [to_edge(-perp) * -perp[1], to_edge(perp) * perp[1]], color=INK2, lw=1.0 * size,
            ls=(0, (1, 2.5)), zorder=1, label="max-margin boundary")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xlabel(frame["labels"][0])
    ax.set_ylabel(frame["labels"][1])


def plot_fig1a(data, runs, L, base, radius="log", frame=None):
    """Fig. 1a for one depth L against the 1-layer run.  Pass a shared `frame` to give
    several such figures identical scales."""
    hists = {Lr: h for Lr, (h, _) in runs.items()}
    frame = frame or fig1a_frame(data, list(hists.values()), radius)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    draw_fig1a(ax, data, frame, hists, main=L)
    ax.set_title(f"Margin maximization ({L} layer{'s' if L > 1 else ''})", loc="center")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    _save(fig, base)


def draw_fig1b(ax, hist, L, logx=False, k_marks=14, ms=6.0):
    """Risk and ||W_k||_2 / ||W_k||_F of every layer against the iteration (Fig. 1b).
    The layer ratios are plain lines in the ordinal ramp (deep networks put up to ten of
    them in the band near 1, where markers would pile up); the risk keeps its markers."""
    t = hist["t"].astype(float)
    x = t + 1 if logx else t
    ax.plot(x, hist["risk"], color=INK, marker="^", ms=ms, mec="white", mew=0.8 * ms / 6.0,
            markevery=_marks(x, k=k_marks, log=logx), label="risk", zorder=4)
    ratio = hist["spec"] / np.where(hist["fro"] > 0, hist["fro"], np.nan)
    for k, col in enumerate(layer_colors(L)):
        ax.plot(x, ratio[:, k], color=col, lw=1.6,
                label=rf"$\|W_{{{k+1}}}\|_2\,/\,\|W_{{{k+1}}}\|_F$", zorder=3)
    if logx:
        ax.set_xscale("log")
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlim(x[0], x[-1])
    ax.set_xlabel("iteration")


def plot_fig1b(hist, L, base, logx=False):
    # Axes placed by hand and the figure saved at its own size: the legend (1 to L + 1
    # entries) sits in a fixed right margin, so every depth gives the same-size figure.
    fig = plt.figure(figsize=(6.3, 3.6))
    ax = fig.add_axes((0.085, 0.15, 0.68, 0.76))
    draw_fig1b(ax, hist, L, logx)
    ax.set_title(f"Alignment and risk minimization ({L} layer{'s' if L > 1 else ''})",
                 loc="center")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8,
              ncol=1 if L <= 10 else 2)
    _save(fig, base, tight=False)


def plot_diagnostics(runs, L, data, step, base):
    hL, iL = runs[L]
    h1 = runs[1][0] if 1 in runs and L != 1 else None
    cols = layer_colors(L)
    fig, axs = plt.subplots(2, 4, figsize=(15, 6.6), constrained_layout=True)
    axs = axs.ravel()
    xt = lambda h: h["t"].astype(float) + 1  # noqa: E731

    def both(ax, key, f=lambda v: v, logy=False):
        ax.plot(xt(hL), f(hL[key]), color=INK, label="1 layer" if L == 1 else f"{L} layers",
                zorder=3)
        if h1 is not None:
            ax.plot(xt(h1), f(h1[key]), color=RUN1, label="1 layer", zorder=2)
        if logy:
            ax.set_yscale("log")
        ax.legend(fontsize=7.5)

    ax = axs[0]
    ax.set_title(r"(a) alignment $|\langle v_{k+1},u_k\rangle|$, $|\langle v_1,\bar u\rangle|$ $\to 1$", loc="left")
    for k in range(L - 1):
        ax.plot(xt(hL), hL["adj"][:, k], color=cols[k + 1],
                label=rf"$|\langle v_{{{k+2}}},u_{{{k+1}}}\rangle|$")
    ax.plot(xt(hL), hL["v1_ubar"], color=INK, label=r"$|\langle v_1,\bar u\rangle|$")
    ax.set_ylim(-0.02, 1.03)
    ax.legend(fontsize=7.5, ncol=2 if L > 5 else 1)

    ax = axs[1]
    ax.set_title(r"(b) direction: $1-\cos\angle(w_{\rm prod},\bar u)\to 0$", loc="left")
    both(ax, "cos_w_ubar", lambda v: np.maximum(1 - v, 1e-16), logy=True)

    ax = axs[2]
    ax.set_title(r"(c) normalized margin $\mathrm{min}_i\langle w,z_i\rangle/\|w\|\to\gamma$", loc="left")
    both(ax, "norm_margin")
    _ref_line(ax, data["gamma"], rf"$\gamma$ = {data['gamma']:.4f}")
    lo = np.nanmin(hL["norm_margin"][len(hL["t"]) // 2:])
    if h1 is not None:
        lo = min(lo, np.nanmin(h1["norm_margin"][len(h1["t"]) // 2:]))
    ax.set_ylim(min(lo, data["gamma"]) - 0.15 * data["gamma"], 1.25 * data["gamma"])

    ax = axs[3]
    ax.set_title(r"(d) risk $\mathcal{R}(W(t))\to 0$", loc="left")
    both(ax, "risk", logy=True)

    ax = axs[4]
    ax.set_title(r"(e) $\|W_k\|_F\to\infty$", loc="left")
    for k in range(L):
        ax.plot(xt(hL), hL["fro"][:, k], color=cols[k], label=rf"$W_{{{k+1}}}$")
    ax.legend(fontsize=7.5, ncol=2 if L > 5 else 1)

    ax = axs[5]
    ax.set_title(r"(f) Lemma C.7: $\|W_k\|_F^2-\|W_k\|_2^2\leq D+2\mathcal{R}(W(0))$", loc="left")
    for k in range(L):
        ax.plot(xt(hL), hL["fro_gap"][:, k], color=cols[k], label=rf"$W_{{{k+1}}}$")
    bound = iL["D"] + 2 * iL["risk_W0"]
    _ref_line(ax, bound, "bound" + (" (not guaranteed: constant step)" if step == "constant" else ""))
    ax.set_ylim(bottom=0, top=1.15 * max(bound, np.nanmax(hL["fro_gap"])))
    ax.legend(fontsize=7.5, ncol=2 if L > 5 else 1, loc="center right")

    ax = axs[6]
    ax.set_title(r"(g) eq. C.17: $\mathrm{max}_{j,k}|\Delta_{jk}(t)-\Delta_{jk}(0)|\leq 2\mathcal{R}(W(0))$", loc="left")
    if L > 1:
        ax.plot(xt(hL), hL["balance_dev"], color=INK)
        bnd = 2 * iL["risk_W0"]
        _ref_line(ax, bnd, "bound" + (" (not guaranteed: constant step)" if step == "constant" else ""))
        ax.set_ylim(bottom=0, top=1.2 * max(bnd, np.nanmax(hL["balance_dev"])))
    ax.text(0.02, 0.97, r"$\Delta_{jk}=\|W_k\|_F^2-\|W_j\|_F^2$", transform=ax.transAxes,
            color=INK2, fontsize=8, va="top")

    ax = axs[7]
    ax.set_title(r"(h) step size $\eta_t$", loc="left")
    both(ax, "eta", logy=True)

    for ax in axs:
        ax.set_xscale("log")
        ax.set_xlabel("iteration + 1")
    fig.suptitle(f"Diagnostics: Theorems 3.6/3.7 and proof invariants  "
                 f"(L = {L}, step = {step})", x=0.01, ha="left", fontsize=11)
    _save(fig, base)


# =============================================================================
# Output
# =============================================================================
SCALARS = ["t", "eta", "eff_time", "risk", "grad_norm", "w_norm", "cos_w_ubar",
           "norm_margin", "cor_margin", "v1_ubar", "balance_dev", "ball"]


def save_run(hist, info, path_base):
    L = info["L"]
    np.savez_compressed(path_base + ".npz", allow_pickle=True,
                        **{k: v for k, v in hist.items()}, info=json.dumps(info))
    with open(path_base + ".csv", "w", newline="") as f:
        wr = csv.writer(f)
        head = SCALARS + [f"fro_W{k+1}" for k in range(L)] + [f"spec_W{k+1}" for k in range(L)] \
            + [f"ratio_W{k+1}" for k in range(L)] + [f"adj_v{k+2}_u{k+1}" for k in range(L - 1)]
        wr.writerow(head)
        ratio = hist["spec"] / np.where(hist["fro"] > 0, hist["fro"], np.nan)
        for i in range(len(hist["t"])):
            row = [hist[k][i] for k in SCALARS] + list(hist["fro"][i]) + list(hist["spec"][i]) \
                + list(ratio[i]) + (list(hist["adj"][i]) if L > 1 else [])
            wr.writerow([f"{v:.10g}" if isinstance(v, (float, np.floating)) else v for v in row])


def final_metrics(hist, info):
    i = -1
    ratio = hist["spec"][i] / np.where(hist["fro"][i] > 0, hist["fro"][i], np.nan)
    return dict(
        iterations=int(hist["t"][i]), risk=float(hist["risk"][i]),
        ratio_spec_over_fro=[round(float(r), 6) for r in ratio],
        adjacent_alignment=[round(float(a), 6) for a in hist["adj"][i]] if info["L"] > 1 else [],
        v1_dot_ubar=float(hist["v1_ubar"][i]), cos_wprod_ubar=float(hist["cos_w_ubar"][i]),
        normalized_margin=float(hist["norm_margin"][i]),
        corollary_3_8_margin=float(hist["cor_margin"][i]),
        fro_norms=[round(float(v), 6) for v in hist["fro"][i]],
        effective_time_sum_eta=float(hist["eff_time"][i]))


# =============================================================================
# Main
# =============================================================================
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("data")
    g.add_argument("--dim", type=int, default=2, help="input dimension d")
    g.add_argument("--n", type=int, default=400, help="number of data points")
    g = p.add_argument_group("network")
    g.add_argument("--layers", "-L", type=int, default=4, help="depth L (>= 1)")
    g.add_argument("--width", type=int, default=None,
                   help="width of every hidden layer; None means = dim (square layers)")
    g.add_argument("--widths", type=str, default=None,
                   help="comma-separated hidden widths d_1..d_{L-1}; overrides --width")
    g.add_argument("--init", choices=["gaussian", "equal-norm", "zero-first"], default="gaussian",
                   help="gaussian: N(0, s^2/fan_in); equal-norm: every ||W_k||_F = s; "
                        "zero-first: W_1 = 0 (Appendix A), others gaussian")
    g.add_argument("--init-scale", type=float, default=1.0, help="s in --init")
    g = p.add_argument_group("optimization")
    g.add_argument("--loss", choices=list(LOSSES), default="logistic",
                   help="loss l (exp fails Assumption 3.1, so only the gradient-flow "
                        "theorems cover it)")
    g.add_argument("--step", choices=["armijo", "theory", "constant"], default="armijo",
                   help="step-size rule (see module docstring)")
    g.add_argument("--lr", type=float, default=0.5, help="step size for --step constant")
    g.add_argument("--iters", type=int, default=100_000,
                   help="gradient-descent iterations (direction convergence is only "
                        "logarithmic in t, so Fig. 1a needs many)")
    g.add_argument("--no-baseline", action="store_true",
                   help="skip the 1-layer (linear predictor) comparison run")
    g = p.add_argument_group("output")
    g.add_argument("--seed", type=int, default=5,
                   help="RNG seed (5: both random inits start far from u_bar, so the "
                        "turn toward it is visible in Fig. 1a)")
    g.add_argument("--data-seed", type=int, default=None,
                   help="seed for the data alone; None means = --seed (so --seed changes "
                        "the data and the initialization together)")
    g.add_argument("--out", type=str, default=None,
                   help="output folder (default: results/L{L}_d{dim}_{step}_seed{seed}, "
                        "plus _data{data-seed} when that differs)")
    g.add_argument("--fig1b-iters", type=int, default=250,
                   help="x-range of fig1b_alignment (linear axis, as in the paper); "
                        "fig1b_alignment_logx always shows the whole run")
    g.add_argument("--fig1a-radius", choices=["log", "linear"], default="log",
                   help="how trajectories are mapped into the data window in Fig. 1a: "
                        "exact direction with radius log(1+||w||), or one common scale factor")
    a = p.parse_args(argv)
    if a.layers < 1 or a.dim < 1 or a.n < 2:
        p.error("need --layers >= 1, --dim >= 1, --n >= 2")
    if a.widths:
        hidden = [int(s) for s in a.widths.split(",") if s.strip()]
        if len(hidden) != a.layers - 1:
            p.error(f"--widths needs {a.layers - 1} values for L = {a.layers}")
    else:
        hidden = [a.width or a.dim] * (a.layers - 1)
    a.dims = [a.dim] + hidden + [1]
    return a


def main(argv=None):
    a = parse_args(argv)
    data_seed = a.seed if a.data_seed is None else a.data_seed
    here = os.path.dirname(os.path.abspath(__file__))
    out = a.out or os.path.join(here, "results", f"L{a.layers}_d{a.dim}_{a.step}_seed{a.seed}"
                                + (f"_data{data_seed}" if data_seed != a.seed else ""))
    os.makedirs(out, exist_ok=True)
    loss = LOSSES[a.loss]
    _style()

    print(f"[data] n = {a.n}, d = {a.dim}")
    data = build_dataset(a.n, a.dim, seed_streams(data_seed)[0])
    X, Z = data["X"], data["Z"]
    print(f"       max ||x_i|| = {np.linalg.norm(X, axis=1).max():.3f}   gamma = {data['gamma']:.5f}"
          f"   |S| = {len(data['S'])} support vectors (rank {np.linalg.matrix_rank(Z[data['S']])})"
          f"   draws = {data['tries']}")

    notes = []
    if a.loss == "exp":
        notes.append("exp loss violates Assumption 3.1: Theorems 3.6/3.7 (GD) do not apply; "
                     "only the gradient-flow results (2.2/2.8) cover it.")
    if a.step == "constant":
        notes.append("constant step size is outside Assumption 3.5; no GD guarantee "
                     "(monotone risk and the Lemma C.7 / C.17 bounds may fail).")

    depths = [a.layers] + ([1] if (a.layers != 1 and not a.no_baseline) else [])
    runs, inits = {}, {}
    for Lr in depths:
        dims = a.dims if Lr == a.layers else [a.dim, 1]
        Ws0, init_info = init_satisfying_1_2(dims, a.init, a.init_scale, Z, loss,
                                             init_rng(a.seed, Lr))
        inits[Lr] = init_info
        print(f"[init] L = {Lr}, dims = {dims}: R(W(0)) = {init_info['risk0']:.4f} <= l(0) = "
              f"{init_info['loss_at_0']:.4f}, ||grad|| = {init_info['grad_norm0']:.3e} "
              f"(Assumption 1.2 after {init_info['draws']} draw(s))")
        hist, info = run_gd(Ws0, Z, loss, data["ubar"], iters=a.iters, step=a.step,
                            lr=a.lr, label=f"L={Lr}", dense_until=a.fig1b_iters)
        runs[Lr] = (hist, info)
        fm = final_metrics(hist, info)
        print(f"[gd]   L = {Lr}: {info['iterations_run']} its ({info['stop_reason']}, "
              f"{info['seconds']}s)  risk = {fm['risk']:.3e}  cos(w, u_bar) = "
              f"{fm['cos_wprod_ubar']:.6f}  ratios = {fm['ratio_spec_over_fro']}"
              f"  risk increases = {info['risk_increases']}")
        save_run(hist, info, os.path.join(out, f"run_L{Lr}"))

    np.savez_compressed(os.path.join(out, "data.npz"), X=X, y=data["y"], ubar=data["ubar"],
                        gamma=data["gamma"], support=data["S"])

    hL = runs[a.layers][0]
    keep = hL["t"] <= a.fig1b_iters
    hL_b = {k: v[keep] for k, v in hL.items() if v.dtype != object}
    plot_fig1a(data, runs, a.layers, os.path.join(out, "fig1a_margin"), radius=a.fig1a_radius)
    plot_fig1b(hL_b, a.layers, os.path.join(out, "fig1b_alignment"), logx=False)
    plot_fig1b(hL, a.layers, os.path.join(out, "fig1b_alignment_logx"), logx=True)
    plot_diagnostics(runs, a.layers, data, a.step, os.path.join(out, "diagnostics"))

    infoL = runs[a.layers][1]
    summary = dict(
        paper="Ji & Telgarsky (2019), Gradient descent aligns the layers of deep linear networks",
        config={k: v for k, v in vars(a).items()},
        data=dict(n=a.n, d=a.dim, seed=data_seed, gamma=data["gamma"],
                  ubar=data["ubar"].tolist(), n_support_vectors=int(len(data["S"])),
                  draws=data["tries"]),
        assumptions={
            "data: ||x_i|| <= 1": bool(np.linalg.norm(X, axis=1).max() <= 1 + 1e-12),
            "data: separable through origin (gamma > 0)": bool(data["gamma"] > 0),
            "2.7: support vectors span R^d": True,
            "1.1: loss": a.loss,
            "3.1: l' Lipschitz and bounded": loss.beta is not None,
            "1.2: init (per depth)": {str(k): v for k, v in inits.items()},
            "3.5: step rule": {"theory": "exactly Assumption 3.5",
                               "armijo": "line search enforcing eq. (3.3), eta<=1, eq. (C.6)",
                               "constant": "NOT covered (constant step)"}[a.step],
        },
        D_lemma_2_6=infoL["D"],
        runs={str(Lr): dict(info=info, final=final_metrics(h, info)) for Lr, (h, info) in runs.items()},
        notes=notes,
    )
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    for s in notes:
        print("[note] " + s)
    print(f"[out]  {out}")
    return runs, data


if __name__ == "__main__":
    main(sys.argv[1:])
