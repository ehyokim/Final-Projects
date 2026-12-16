#!/usr/bin/env python3
r"""Depth sweep of Figure 1(a, b) of Ji & Telgarsky (2019) for L = 1..10.

Every depth uses the same data (d = 2, n = 400), the same hidden width (= d, so every
hidden layer is 2 x 2 as in the paper's figure and the output layer is 1 x 2), the same
initialization rule (Gaussian N(0, 1/fan_in), redrawn until Assumption 1.2 holds), the
same step rule and the same number of steps.  The run for depth L is exactly what
`ex.py -L <L>` does with the same seed, and the L = 1 run is the 1-layer baseline that
every ex.py run draws (see ex.seed_streams).

A single initialization per depth is too noisy to show how depth changes things, so
every depth is also rerun from --replicates - 1 further initializations (seeds
--seed + 1, --seed + 2, ...) on the same data.  Only their final statistics are kept;
they feed the depth-summary figure and final_metrics.csv.

Usage
    .venv/bin/python sweep.py                             # L = 1..10, about 2 minutes
    .venv/bin/python sweep.py --grid-depths 1,3,5,7,9 --replicates 20
    .venv/bin/python sweep.py --help

Outputs (results/depth_sweep_d{dim}_w{width}_{step}_seed{seed}/, figures as .png + .pdf)
    fig1a_depths         Fig. 1a, one panel per grid depth, all on identical scales
    fig1b_depths         Fig. 1b, one panel per grid depth, first --fig1b-iters steps
    fig1b_depths_logx    the same over the whole run, log x-axis
    depth_summary        final angle to u_bar, risk, layer ratios and layer alignment
                         against L, over all initializations
    L01/ .. L10/         ex.py's single-run figures for every depth (Fig. 1a on the
                         shared scale) and run_L<L>.csv / .npz
    final_metrics.csv    one row per (initialization, depth);  summary.json;  data.npz
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")      # the matrices are tiny: one thread per process

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator  # noqa: E402

import ex  # noqa: E402
from ex import INK, INK2, RUN1, SLOTS, plt  # noqa: E402


# =============================================================================
# Runs
# =============================================================================
def _run(job):
    """One gradient-descent run: depth L, initialization stream of `seed`."""
    L, seed, cfg, data, keep_history = job
    loss = ex.LOSSES[cfg["loss"]]
    dims = [cfg["dim"]] + [cfg["width"]] * (L - 1) + [1]
    Ws0, init_info = ex.init_satisfying_1_2(dims, cfg["init"], cfg["init_scale"], data["Z"],
                                            loss, ex.init_rng(seed, L))
    hist, info = ex.run_gd(Ws0, data["Z"], loss, data["ubar"], iters=cfg["iters"],
                           step=cfg["step"], lr=cfg["lr"], label=f"L={L} seed={seed}",
                           dense_until=cfg["fig1b_iters"])
    row = metrics_row(L, seed, dims, hist, info, init_info)
    return row, ((hist, info, init_info) if keep_history else None)


def metrics_row(L, seed, dims, hist, info, init_info):
    """Start and end statistics of one run, plus the checks of the GD analysis.
    The output layer W_L has a single row, so its ratio ||W_L||_2/||W_L||_F is always 1;
    min_ratio_* is therefore taken over W_1 .. W_{L-1} (undefined for L = 1)."""
    ratio = hist["spec"] / np.where(hist["fro"] > 0, hist["fro"], np.nan)
    ang = np.degrees(np.arccos(np.clip(hist["cos_w_ubar"], -1.0, 1.0)))
    below = np.flatnonzero(hist["risk"] < 0.01)
    deep = L > 1
    return dict(
        seed=seed, L=L, dims="-".join(map(str, dims)), init_draws=init_info["draws"],
        risk0=init_info["risk0"], grad_norm0=init_info["grad_norm0"],
        iterations=int(hist["t"][-1]), stop_reason=info["stop_reason"],
        seconds=info["seconds"], risk_end=float(hist["risk"][-1]),
        steps_to_risk_0p01=int(hist["t"][below[0]]) if len(below) else None,
        angle0_deg=float(ang[0]), angle_end_deg=float(ang[-1]),
        norm_margin_end=float(hist["norm_margin"][-1]), w_norm_end=float(hist["w_norm"][-1]),
        min_ratio0=float(ratio[0, :L - 1].min()) if deep else None,
        min_ratio_end=float(ratio[-1, :L - 1].min()) if deep else None,
        min_adj0=float(np.min(hist["adj"][0])) if deep else None,
        min_adj_end=float(np.min(hist["adj"][-1])) if deep else None,
        v1_ubar_end=float(hist["v1_ubar"][-1]),
        risk_increases=info["risk_increases"],
        lemma_C7_holds=bool(np.all(hist["fro_gap"] <= info["D"] + 2 * info["risk_W0"] + 1e-9)),
        eq_C17_holds=bool(np.all(hist["balance_dev"] <= 2 * info["risk_W0"] + 1e-9)),
    )


# =============================================================================
# Figures
# =============================================================================
def _name(L):
    return "1 layer" if L == 1 else f"{L} layers"


def _grid(n, ncols=3):
    ncols = min(ncols, n)
    return -(-n // ncols), ncols


def plot_fig1a_grid(data, frame, main, depths, base):
    nrows, ncols = _grid(len(depths))
    x0, x1, y0, y1 = frame["box"]
    pw = 2.4                                            # panel width, inches
    fig = plt.figure(figsize=(ncols * pw + 0.5, nrows * pw * (y1 - y0) / (x1 - x0) + 1.6),
                     layout="compressed")
    axs = fig.subplots(nrows, ncols, sharex=True, sharey=True, squeeze=False)
    h1 = main[1][0]
    for ax, L in zip(axs.flat, depths):
        runs = {1: h1} if L == 1 else {L: main[L][0], 1: h1}
        ex.draw_fig1a(ax, data, frame, runs, main=L, size=0.72)
        ax.set_title(_name(L), loc="center", fontsize=9.5)
        ax.label_outer()
    for ax in axs.flat[len(depths):]:
        ax.set_visible(False)
    handles = [
        Line2D([], [], ls="none", marker="+", ms=7, mew=1.0, color=SLOTS[0], label=r"$y=+1$"),
        Line2D([], [], ls="none", marker="_", ms=7, mew=1.2, color=SLOTS[1], label=r"$y=-1$"),
        Line2D([], [], ls="none", marker="o", ms=5.5, color="white", mec=INK2, mew=1.4,
               label=r"start $w_{\rm prod}(0)$"),
        Line2D([], [], color=INK, lw=1.3, marker="D", ms=4.5, mec="white", mew=0.6,
               label=r"$w_{\rm prod}(t)$ of the panel's network"),
        Line2D([], [], color=RUN1, lw=1.3, marker="D", ms=4.5, mec="white", mew=0.6,
               label=r"$w_{\rm prod}(t)$ of the 1-layer network"),
        Line2D([], [], color=INK2, lw=1.1, ls=(0, (6, 4)), label=r"max-margin direction $\bar u$"),
        Line2D([], [], color=INK2, lw=1.0, ls=(0, (1, 2.5)), label="max-margin boundary"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=7.5,
               columnspacing=1.6, handlelength=2.6)
    fig.suptitle("Margin maximization: the same data, depths " + ", ".join(map(str, depths)),
                 fontsize=11)
    ex._save(fig, base)


def plot_fig1b_grid(main, depths, base, window=None, logx=False):
    nrows, ncols = _grid(len(depths))
    fig = plt.figure(figsize=(ncols * 2.45 + 0.3, nrows * 2.35 + 1.0), layout="constrained")
    axs = fig.subplots(nrows, ncols, sharex=True, sharey=True, squeeze=False)
    for ax, L in zip(axs.flat, depths):
        h = main[L][0]
        if window is not None:
            keep = h["t"] <= window
            h = {k: v[keep] for k, v in h.items() if v.dtype != object}
        ex.draw_fig1b(ax, h, L, logx=logx, k_marks=8 if not logx else 9, ms=4.6)
        ax.set_title(_name(L), loc="center", fontsize=9.5)
        ax.label_outer()
    for ax in axs.flat[len(depths):]:
        ax.set_visible(False)
    handles = [Line2D([], [], color=INK, lw=1.5, marker="^", ms=5.5, mec="white", mew=0.7),
               ex.RampKey(ex.BLUE_RAMP)]
    labels = [r"risk $\mathcal{R}(W(t))$",
              r"$\|W_k\|_2\,/\,\|W_k\|_F$ for layers $k = 1,\dots,L$ "
              r"(light: input layer $W_1$, dark: output layer $W_L$; $W_L$ has one row, so its ratio is 1)"]
    fig.legend(handles, labels, handler_map=ex.RAMP_HANDLER, loc="outside lower center",
               ncol=1, fontsize=7.5, handlelength=4.5)
    span = (f"first {window} steps" if window is not None
            else f"all {int(main[depths[0]][0]['t'][-1]):,} steps, log scale")
    fig.suptitle(f"Alignment and risk minimization at depths {', '.join(map(str, depths))} ({span})",
                 fontsize=11)
    ex._save(fig, base)


def plot_depth_summary(rows, depths, main_seed, n_init, iters, base):
    fig = plt.figure(figsize=(7.4, 5.6), layout="constrained")
    axs = fig.subplots(2, 2, sharex=True).ravel()
    specs = [("angle_end_deg", None, r"(a) final angle $\angle(w_{\rm prod},\bar u)$, degrees", "log"),
             ("risk_end", None, r"(b) final risk $\mathcal{R}(W(T))$", "log"),
             ("min_ratio_end", "min_ratio0",
              r"(c) least aligned layer: $\mathrm{min}_{k<L}\,\|W_k\|_2/\|W_k\|_F$", "linear"),
             ("min_adj_end", "min_adj0",
              r"(d) adjacent layers: $\mathrm{min}_{k}\,|\langle v_{k+1},u_k\rangle|$", "linear")]
    jitter = np.random.default_rng(0)
    for ax, (key, key0, title, scale) in zip(axs, specs):
        Ls = [L for L in depths if any(r["L"] == L and r[key] is not None for r in rows)]
        vals = {L: np.array([r[key] for r in rows if r["L"] == L]) for L in Ls}
        for L in Ls:
            ax.scatter(L + 0.32 * (jitter.random(len(vals[L])) - 0.5), vals[L], s=10, lw=0,
                       color=RUN1, alpha=0.7, zorder=2)
        if key0:
            ax.plot(Ls, [np.median([r[key0] for r in rows if r["L"] == L]) for L in Ls],
                    color=INK2, lw=1.1, ls=(0, (4, 3)), marker="o", ms=3.8, mfc="white",
                    mec=INK2, zorder=3)
        ax.plot(Ls, [np.median(vals[L]) for L in Ls], color=INK, lw=1.5, marker="o", ms=4.2,
                zorder=4)
        ax.scatter(Ls, [next(r[key] for r in rows if r["L"] == L and r["seed"] == main_seed)
                        for L in Ls], s=46, facecolors="none", edgecolors=INK, lw=1.0, zorder=5)
        ax.set_yscale(scale)
        if scale == "linear":
            ax.set_ylim(top=1.01)
        elif key == "angle_end_deg":                  # degrees: plain numbers, not 10^k
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_title(title, loc="left", fontsize=9)
    for ax in axs[2:]:
        ax.set_xlabel("depth L")
    axs[0].set_xticks(depths)
    handles = [Line2D([], [], ls="none", marker="o", ms=4, color=RUN1),
               Line2D([], [], color=INK, lw=1.5, marker="o", ms=4.2),
               Line2D([], [], color=INK2, lw=1.1, ls=(0, (4, 3)), marker="o", ms=3.8,
                      mfc="white", mec=INK2),
               Line2D([], [], ls="none", marker="o", ms=7, mfc="none", mec=INK, mew=1.0)]
    labels = [f"one initialization ({n_init} per depth, same data)", "median at the end",
              "median at the start (c, d)", f"seed {main_seed}: the runs in the other figures"]
    fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=7.5)
    fig.suptitle(f"How depth changes the end state after T = {iters:,} steps",
                 x=0.02, ha="left", fontsize=11)
    ex._save(fig, base)


# =============================================================================
# Main
# =============================================================================
def parse_depths(s):
    out = set()
    for part in (p.strip() for p in s.split(",")):
        if "-" in part:
            lo, hi = (int(v) for v in part.split("-"))
            out.update(range(lo, hi + 1))
        elif part:
            out.add(int(part))
    return sorted(out)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--depths", default="1-10", help="depths to run, e.g. 1-10 or 1,2,4,8 (must include 1)")
    p.add_argument("--grid-depths", default="1,2,4,6,8,10",
                   help="depths shown in the fig1a/fig1b grids (a subset of --depths)")
    p.add_argument("--dim", type=int, default=2, help="input dimension d")
    p.add_argument("--n", type=int, default=400, help="number of data points")
    p.add_argument("--width", type=int, default=None,
                   help="width of every hidden layer; None means = dim (square layers)")
    p.add_argument("--init", choices=["gaussian", "equal-norm", "zero-first"], default="gaussian",
                   help="initialization rule (see ex.py)")
    p.add_argument("--init-scale", type=float, default=1.0, help="s in --init")
    p.add_argument("--loss", choices=list(ex.LOSSES), default="logistic", help="loss l")
    p.add_argument("--step", choices=["armijo", "theory", "constant"], default="armijo",
                   help="step-size rule (see ex.py; 'theory' is hopeless for deep networks)")
    p.add_argument("--lr", type=float, default=0.5, help="step size for --step constant")
    p.add_argument("--iters", type=int, default=100_000, help="gradient-descent steps per run")
    p.add_argument("--seed", type=int, default=5,
                   help="seed of the data and of the initializations in the figures (as in ex.py)")
    p.add_argument("--replicates", type=int, default=30,
                   help="initializations per depth for the depth summary: seeds --seed, "
                        "--seed + 1, ..., all on the data of --seed")
    p.add_argument("--workers", type=int, default=None,
                   help="parallel processes (default: number of CPUs - 2)")
    p.add_argument("--out", default=None,
                   help="output folder (default: results/depth_sweep_d{dim}_w{width}_{step}_seed{seed})")
    p.add_argument("--fig1b-iters", type=int, default=250,
                   help="x-range of fig1b_depths (linear axis, as in the paper)")
    p.add_argument("--fig1a-radius", choices=["log", "linear"], default="log",
                   help="how trajectories are mapped into the data window in Fig. 1a")
    a = p.parse_args(argv)
    a.depths, a.grid_depths = parse_depths(a.depths), parse_depths(a.grid_depths)
    if not a.depths or a.depths[0] < 1 or 1 not in a.depths:
        p.error("--depths must be >= 1 and include 1 (the 1-layer reference)")
    if not a.grid_depths or not set(a.grid_depths) <= set(a.depths):
        p.error("--grid-depths must be a non-empty subset of --depths")
    if a.replicates < 1:
        p.error("--replicates must be >= 1")
    if a.step == "theory" and a.loss == "exp":
        p.error("--step theory needs Assumption 3.1 (beta, G); use --loss logistic")
    a.width = a.width or a.dim
    return a


def main(argv=None):
    a = parse_args(argv)
    here = os.path.dirname(os.path.abspath(__file__))
    out = a.out or os.path.join(here, "results",
                                f"depth_sweep_d{a.dim}_w{a.width}_{a.step}_seed{a.seed}")
    os.makedirs(out, exist_ok=True)
    ex._style()

    data = ex.build_dataset(a.n, a.dim, ex.seed_streams(a.seed)[0])
    X = data["X"]
    print(f"[data] n = {a.n}, d = {a.dim}, seed {a.seed}: gamma = {data['gamma']:.5f}, "
          f"|S| = {len(data['S'])} support vectors (rank {np.linalg.matrix_rank(data['Z'][data['S']])})")
    np.savez_compressed(os.path.join(out, "data.npz"), X=X, y=data["y"], ubar=data["ubar"],
                        gamma=data["gamma"], support=data["S"])

    cfg = dict(dim=a.dim, width=a.width, init=a.init, init_scale=a.init_scale, loss=a.loss,
               step=a.step, lr=a.lr, iters=a.iters, fig1b_iters=a.fig1b_iters)
    seeds = [a.seed + r for r in range(a.replicates)]
    small = dict(Z=data["Z"], ubar=data["ubar"])
    jobs = sorted(((L, s, cfg, small, s == a.seed) for s in seeds for L in a.depths),
                  key=lambda j: -j[0])                      # deepest (slowest) first
    workers = min(len(jobs), a.workers or max(1, (os.cpu_count() or 2) - 2))
    print(f"[runs] depths {a.depths} x {len(seeds)} initialization(s) = {len(jobs)} runs of "
          f"{a.iters:,} {a.step} steps, {workers} processes")
    t0 = time.time()
    rows, main_runs = [], {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run, j) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            row, full = f.result()
            rows.append(row)
            if full is not None:
                main_runs[row["L"]] = full
            if i % max(1, len(jobs) // 10) == 0 or i == len(jobs):
                print(f"       {i}/{len(jobs)} done ({time.time() - t0:.0f}s)", flush=True)
    rows.sort(key=lambda r: (r["seed"], r["L"]))

    with open(os.path.join(out, "final_metrics.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.10g}" if isinstance(v, float) else ("" if v is None else v))
                         for k, v in r.items()})

    # ---- per-depth folders: the ex.py figures, with one shared Fig. 1a scale ---------
    frame = ex.fig1a_frame(data, [main_runs[L][0] for L in a.depths], a.fig1a_radius)
    h1, i1, _ = main_runs[1]
    for L in a.depths:
        hist, info, _ = main_runs[L]
        folder = os.path.join(out, f"L{L:02d}")
        os.makedirs(folder, exist_ok=True)
        ex.save_run(hist, info, os.path.join(folder, f"run_L{L}"))
        runs = {1: (h1, i1)} if L == 1 else {L: (hist, info), 1: (h1, i1)}
        ex.plot_fig1a(data, runs, L, os.path.join(folder, "fig1a_margin"), frame=frame)
        keep = hist["t"] <= a.fig1b_iters
        ex.plot_fig1b({k: v[keep] for k, v in hist.items() if v.dtype != object}, L,
                      os.path.join(folder, "fig1b_alignment"))
        ex.plot_fig1b(hist, L, os.path.join(folder, "fig1b_alignment_logx"), logx=True)
        ex.plot_diagnostics(runs, L, data, a.step, os.path.join(folder, "diagnostics"))

    # ---- cross-depth figures --------------------------------------------------------
    main_h = {L: main_runs[L] for L in a.depths}
    plot_fig1a_grid(data, frame, main_h, a.grid_depths, os.path.join(out, "fig1a_depths"))
    plot_fig1b_grid(main_h, a.grid_depths, os.path.join(out, "fig1b_depths"), window=a.fig1b_iters)
    plot_fig1b_grid(main_h, a.grid_depths, os.path.join(out, "fig1b_depths_logx"), logx=True)
    plot_depth_summary(rows, a.depths, a.seed, len(seeds), a.iters,
                       os.path.join(out, "depth_summary"))

    # ---- summary --------------------------------------------------------------------
    def med(L, key):
        v = [r[key] for r in rows if r["L"] == L and r[key] is not None]
        return float(np.median(v)) if v else None

    checks = dict(runs=len(rows),
                  all_stopped_at_max_iterations=all(r["stop_reason"] == "max iterations" for r in rows),
                  runs_with_a_risk_increase=sum(r["risk_increases"] > 0 for r in rows),
                  runs_violating_lemma_C7=sum(not r["lemma_C7_holds"] for r in rows),
                  runs_violating_eq_C17=sum(not r["eq_C17_holds"] for r in rows))
    summary = dict(
        paper="Ji & Telgarsky (2019), Gradient descent aligns the layers of deep linear networks",
        config={k: v for k, v in vars(a).items()}, init_seeds=seeds,
        data=dict(n=a.n, d=a.dim, seed=a.seed, gamma=data["gamma"], ubar=data["ubar"].tolist(),
                  n_support_vectors=int(len(data["S"]))),
        assumptions={
            "data: ||x_i|| <= 1": bool(np.linalg.norm(X, axis=1).max() <= 1 + 1e-12),
            "data: separable through origin (gamma > 0)": bool(data["gamma"] > 0),
            "2.7: support vectors span R^d": True,
            "1.1: loss": a.loss,
            "3.1: l' Lipschitz and bounded": ex.LOSSES[a.loss].beta is not None,
            "1.2: init": "redrawn until R(W(0)) <= l(0) and grad != 0 (every run)",
            "3.5: step rule": {"theory": "exactly Assumption 3.5",
                               "armijo": "line search enforcing eq. (3.3), eta<=1, eq. (C.6)",
                               "constant": "NOT covered (constant step)"}[a.step],
        },
        checks=checks,
        main_seed={str(L): dict(dims=[a.dim] + [a.width] * (L - 1) + [1],
                                init=main_runs[L][2], info=main_runs[L][1],
                                final=ex.final_metrics(main_runs[L][0], main_runs[L][1]))
                   for L in a.depths},
        median_over_initializations={str(L): {k: med(L, k) for k in (
            "angle0_deg", "angle_end_deg", "risk_end", "steps_to_risk_0p01", "min_ratio0",
            "min_ratio_end", "min_adj0", "min_adj_end")} for L in a.depths},
        seconds=round(time.time() - t0, 1),
    )
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2,
                  default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

    print(f"[main] seed {a.seed}:  L  risk_end   angle_end  min_ratio_end  min_adj_end")
    for L in a.depths:
        r = next(r for r in rows if r["L"] == L and r["seed"] == a.seed)
        fmt = lambda v: "   -  " if v is None else f"{v:.4f}"  # noqa: E731
        print(f"       {L:9d}  {r['risk_end']:.2e}  {r['angle_end_deg']:7.2f}°   "
              f"{fmt(r['min_ratio_end'])}         {fmt(r['min_adj_end'])}")
    print(f"[checks] {checks}")
    print(f"[out]  {out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main(sys.argv[1:])
