# Replicating Figure 1 of Ji & Telgarsky (2019)

Experiments for *Gradient descent aligns the layers of deep linear networks* (Ji & Telgarsky, ICLR 2019, arXiv:1810.02032). Separable data, an L-layer linear network trained by gradient descent, and plots in the style of the paper's Figure 1:
- **Fig 1(a), margin maximization:** the path of w_prod(t).
- **Fig 1(b), alignment and risk minimization:** risk and ‖W_k‖₂/‖W_k‖_F over iterations.

The repo has two scripts:
- **[ex.py](ex.py):** one network of depth L (default 4), plus the 1-layer baseline.
- **[sweep.py](sweep.py):** the same experiment for every depth L = 1, …, 10, plus a summary of how depth changes the result.

The default ex.py run matches the paper's Figure 1 closely. At iteration 250 its layer ratios ‖W_k‖₂/‖W_k‖_F are 0.97, 0.87, 0.97 and 1. Reading the paper's plot gives roughly 0.94, 0.88, 0.94 and 1. In both, ‖W₄‖₂/‖W₄‖_F sits at exactly 1 because W₄ is a single row.

## How to run

Run these from this folder (`Experiments `; the folder name ends in a space):

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # once
.venv/bin/python ex.py                                # d=2, L=4, n=400, seed 5, 100k steps, about 7 s
.venv/bin/python ex.py --dim 5 --layers 6 --width 8   # change dimension, depth and width
.venv/bin/python ex.py --step theory --iters 2000000  # the paper's exact step-size rule, about 75 s
.venv/bin/python sweep.py                             # depths 1-10, about 2 minutes on this machine
.venv/bin/python ex.py -h                             # all options (sweep.py -h likewise)
```

## What ex.py writes

Each run gets its own folder, for example [results/L4_d2_armijo_seed5/](results/L4_d2_armijo_seed5/). Every figure is saved as both png and pdf:
- **`fig1a_margin`:** the data, ū, the max-margin boundary, and the path of w_prod(t) for the L-layer network and a 1-layer baseline.
- **`fig1b_alignment`:** risk and the layer ratios over the first 250 steps. `fig1b_alignment_logx` covers the whole run.
- **`diagnostics`:** 8 panels checking Theorems 3.6/3.7 and the bounds from Lemma C.7 and eq. C.17.
- **Raw data:** `run_L*.csv`/`.npz` hold all logged statistics and the starting and final weights. `summary.json` holds the settings, the assumption checks and the final numbers.

## How the assumptions are met

- **§1.2:** the data are separable through the origin with no bias term and scaled so ‖x_i‖ ≤ 1. ū and γ come from an exact max-margin solver, checked against a brute-force search.
- **2.7:** the data are redrawn until the support vectors span R^d.
- **1.1 and 3.1:** the default loss is logistic. The exponential loss (`--loss exp`) is allowed, but it violates 3.1, so `--step theory` refuses to run with it.
- **1.2:** the random initialization is redrawn until R(W(0)) ≤ ℓ(0) and the gradient is nonzero.
- **3.5:** see the first point under "Choices you may want to change".
- **Gradients:** checked against finite differences, with a maximum error of 2.3e-9.

## Results for L = 4

d = 2, L = 4, γ = 0.2146. "Angle" is the final angle between w_prod and ū.

| step rule, depth | steps | total step size Σ η | risk | angle | ‖W_k‖₂/‖W_k‖_F |
|---|---|---|---|---|---|
| line search, L = 4 | 1e5 | 1e5 | 1.3e-7 | 0.74° | 0.976, 0.904, 0.979, 1 |
| line search, L = 1 | 1e5 | 1e5 | 1.2e-4 | 1.87° | — |
| paper's rule, L = 4 | 2e6 | 32 | 1.6e-3 | 10.7° | 0.958, 0.852, 0.970, 1 |
| paper's rule, L = 1 | 2e6 | 8e5 | 1.8e-5 | 1.07° | — |

- Adjacent layers aligned to at least 0.998.
- The risk never went up in any run.
- The Lemma C.7 and eq. C.17 bounds held at every logged step.

The paper's-rule runs are in [results/L4_d2_theory_seed5/](results/L4_d2_theory_seed5/).

## Depth sweep (L = 1, …, 10)

### Setup

Every depth is run under the same conditions:
- **Data:** the same as ex.py (seed 5): n = 400, d = 2, γ = 0.2146.
- **Width:** 2 for every hidden layer, so hidden layers are 2×2 and W_L is 1×2, as in the paper's figure.
- **Initialization:** the same Gaussian N(0, 1/fan_in), redrawn until Assumption 1.2 holds, with no tuning per depth.
- **Optimizer:** the same line search for 100,000 steps.

The figures use one initialization per depth (seed 5). That run is exactly what `ex.py -L <L>` produces. The 1-layer run is the gray reference in every panel.

One initialization per depth is too noisy to show a trend, so every depth is also rerun from 30 initializations (seeds 5–34) on the same data. Their final statistics feed the depth summary. Any of these runs can be reproduced with `ex.py -L <L> --seed <s> --data-seed 5`; I checked this on one of them.

### Outputs

In [results/depth_sweep_d2_w2_armijo_seed5/](results/depth_sweep_d2_w2_armijo_seed5/), each figure as png and pdf:
- **`fig1a_depths`:** Fig 1(a) for depths 1, 2, 4, 6, 8 and 10. All panels share one scale; the final angles are in the table below and in `summary.json`.
- **`fig1b_depths`:** Fig 1(b) for the same depths over the first 250 steps. `fig1b_depths_logx` covers all 100,000 steps on a log axis.
- **`depth_summary`:** final angle, final risk, least-aligned layer and adjacent-layer alignment against L, showing all 30 initializations.
- **`L01/` … `L10/`:** the four ex.py figures for every depth, plus `run_L<L>.csv`/`.npz`. Fig 1(a) uses the same shared scale as the grid, and each figure type has the same size at every depth.
- **`final_metrics.csv`** (one row per initialization and depth), **`summary.json`** and **`data.npz`**.

The grid figures are 7.5–7.8 in wide, so they shrink only slightly at full text width in LaTeX. To show other depths in the grids, pass something like `--grid-depths 1,3,5,7,9`.

### Results

Medians over the 30 initializations, after 100,000 steps:

| L | steps to risk < 0.01 | final risk | final angle | least-aligned layer ratio, start → end | adjacent alignment, start → end |
|---|---|---|---|---|---|
| 1 | 744 | 1.2e-4 | 1.87° | — | — |
| 2 | 47 | 2.2e-6 | 0.75° | 0.988 → 0.998 | 0.64 → 1.00 |
| 3 | 17 | 3.7e-7 | 0.55° | 0.958 → 0.989 | 0.36 → 1.00 |
| 4 | 10 | 1.3e-7 | 0.53° | 0.883 → 0.948 | 0.28 → 0.99 |
| 5 | 8 | 6.6e-8 | 0.68° | 0.891 → 0.932 | 0.24 → 0.98 |
| 6 | 6 | 3.9e-8 | 1.20° | 0.859 → 0.898 | 0.23 → 0.94 |
| 7 | 5 | 2.5e-8 | 1.00° | 0.838 → 0.893 | 0.26 → 0.92 |
| 8 | 6 | 1.8e-8 | 1.22° | 0.846 → 0.875 | 0.20 → 0.89 |
| 9 | 7 | 1.4e-8 | 1.47° | 0.850 → 0.829 | 0.13 → 0.81 |
| 10 | 5 | 1.1e-8 | 3.58° | 0.823 → 0.826 | 0.15 → 0.68 |

How the columns are defined:
- **Least-aligned layer:** the smallest ‖W_k‖₂/‖W_k‖_F over W₁ … W_{L−1}. W_L is left out because its ratio is always 1.
- **Adjacent alignment:** the smallest |⟨v_{k+1}, u_k⟩| over adjacent pairs of layers.

Both are minimums over more layers as L grows, so they fall with depth even at a random start. Compare each end value with its start value, not across rows.

All 300 runs ran the full 100,000 steps, the risk never went up, and the Lemma C.7 and eq. C.17 bounds held at every logged step.

What the sweep shows:
- **Depth speeds up risk minimization.**
  - Reaching risk 0.01 takes a median of 744 steps with one layer, 47 with two, and 5–10 with four or more.
  - The final risk falls steadily with depth, from 1.2e-4 at L = 1 to 1.1e-8 at L = 10, and barely differs across initializations.
  - Deep networks can first sit on a short plateau; the 10-layer seed-5 run stays near ℓ(0) for about 15 steps.
- **The final angle to ū is U-shaped in depth.**
  - The median is 1.87° at L = 1, 0.5–0.75° at L = 2–5, 1.0–1.5° at L = 6–9 and 3.6° at L = 10.
  - It varies a lot between initializations, from under 0.01° to about 10°.
  - Direction convergence is logarithmic in t, so these are snapshots at T = 100,000, not limits.
- **Adjacent layers align at every depth, but less completely when the network is deeper.**
  - The median |⟨v_{k+1}, u_k⟩| rises from 0.13–0.64 at the start to 1.00 at L = 2–3, 0.92–0.99 at L = 4–7, and 0.68–0.89 at L = 8–10.
- **Each layer becomes rank-1 more slowly as depth grows.**
  - The least-aligned layer improves at L ≤ 8 (for example 0.883 → 0.948 at L = 4), but not at L = 9–10 within 100,000 steps.
  - Why: with balanced layers each layer only grows like ‖w_prod‖^(1/L), and ‖w_prod‖ grows only like log t. Meanwhile Lemma C.7 bounds the rank-1 defect ‖W_k‖_F² − ‖W_k‖₂² without shrinking it, so the ratio approaches 1 only as ‖W_k‖_F → ∞.
  - In the 10-layer run, the layer norms grew only from 0.6–2.0 to 1.3–2.2 (diagnostics panel e).
  - None of this contradicts the paper: its alignment results are limits as t → ∞.

## Choices you may want to change

1. **Step size.** The default (`--step armijo`) is a backtracking line search, not the paper's Assumption 3.5 rule. It checks the descent condition (3.3) at every step and keeps η ≤ 1 and each step's length ≤ 1 (C.6). In the L = 4 runs it took η = 1 at every step. In the seed-5 sweep runs it did too, except for one halved step at L = 7 and one at L = 8.
   - The paper's rule (`--step theory`) gives η ≈ 5e-5 for L = 4, falling to about 1e-5, so 2 million steps add up to a total step size of only about 32. It shows the same trends, just much less far along.
   - For theory runs, use the log-x Fig 1(b), because nothing moves in the first 250 steps.
   - The sweep uses the line search at every depth. The paper's rule would start at η = 0.4, 3e-2, 5e-5, 2e-7 and 1.4e-11 for L = 1, 2, 4, 6 and 10 (seed 5), which is hopeless for deep networks.
   - For plain fixed-step descent, use `--step constant --lr <η>`.
2. **How fast the risk falls.** Our risk drops within about 10 steps at L = 4, against about 50 in the paper's plot, because η = 1. A smaller constant step spreads the drop out.
3. **Fig 1(a) layout.** The direction of w_prod converges to ū only logarithmically. So each point is drawn at its exact direction but at a radius that grows with log‖w_prod‖. The plot itself no longer says this or shows the final angle (both were removed to keep it close to the paper's figure); the final angles are in `summary.json` and the diagnostics.
   - `--fig1a-radius linear` plots w_prod(t) itself instead.
   - In the sweep, the radius scale is the same in every panel and every per-depth figure.
4. **Seed.** The default is seed 5, not 0, because with seed 0 both networks started only 2–8° from ū, which made Fig 1(a) look flat. Starting angles across seeds ranged from 10° to 87°. Nothing else was tuned.
   - `--seed` sets the data and the initialization together; `--data-seed` fixes the data on its own.
   - The 1-layer network has its own random stream, so for a given seed it is the same run in every ex.py call and in the sweep.
5. **Widths and data scale.**
   - Hidden layers default to d × d, also in the sweep. I inferred this from the paper's plot: W₁'s ratio starts at about 0.73, just above the 1/√2 minimum for a 2×2 matrix.
   - Random 2×2 Gaussian matrices are often already close to rank 1: the median ratio before training is 0.966. So in Fig 1(b) most layers start near 1, and the visible movement comes from the few that don't. Wider layers (`--width`) start further from rank 1.
   - The paper's data reach about ±4, so they apparently didn't normalize it. I kept ‖x_i‖ ≤ 1 as §1.2 requires.
6. **Depths in the grids.** 1, 2, 4, 6, 8 and 10: evenly spaced and including the paper's L = 4. Every depth from 1 to 10 has its own figures in `L01/` … `L10/`.
7. **Layer colors.** In every Fig 1(b) and diagnostics plot, layer k takes its color from one blue ramp, light for W₁ (input) to dark for W_L (output).
   - Depths up to 10 exceed the 8-color categorical palette, and one encoding keeps depths comparable.
   - The layer-ratio curves are plain lines, because up to ten of them crowd the band near 1. The risk keeps its triangle markers.

## Housekeeping

- [ex.py](ex.py) originally held the request text, identical to the request message. It was replaced by the script.
- I added [requirements.txt](requirements.txt), a [.gitignore](.gitignore) and a `.venv` with numpy and matplotlib, because no Python on this machine had matplotlib.
- The plot colors come from a palette that was checked in advance for colorblind safety. I couldn't re-run its checker because Node.js isn't installed.
- Nothing is committed.
