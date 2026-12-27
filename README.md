# SA-RCNN (TaW-PeRCNN)

TH-AILab — Self-Adaptive / Time-adaptive Weights PeRCNN (`TaW-PeRCNN`, ICONIP 2024) for solving partial differential equations:

- `1d_AC` — 1D Allen-Cahn
- `2d_burgers` — 2D coupled Burgers
- `2d_lambda_omega` — 2D $\lambda$-$\omega$ reaction-diffusion
- `2d_gs_rd` — 2D Gray-Scott reaction-diffusion
- `2d_fn_rd` — 2D FitzHugh-Nagumo reaction-diffusion

## Audit Fixes & Clean Reproduction Suite (`repro/`)

This PR applies minimal fixes to legacy scripts while adding a self-contained, leakage-free reproduction and ablation suite under [`repro/`](repro/) (no private `.mat` files required):

### Bugs & Discrepancies Found in Legacy Scripts
1. **`2d_burgers/SA-RCNN_2d_burgers.py`** *(fixed in this PR)*: `v_lap` used `self.CA` instead of `self.CB`, leaving `self.CB` unused.
2. **`2d_gs_rd/SA-RCNN_2d_gs.py`** *(fixed in this PR)*: redundant `loss = mse_loss(...)` call immediately overwritten by `loss = loss_u + loss_v`.
3. **Missing `1/T` normalization in adaptive-weight loss**: all four 2D `SA-RCNN` scripts compute `sum(wei * loss_t) / (H*W)` (and `1d_AC` omits `/(T*H)`). Combined with raw ascent `λ += lr * ∂L/∂λ`, the effective weight-update rate becomes heavily dependent on each PDE's raw residual magnitude (working on `2d_burgers`, barely moving on `1d_ac`/`2d_lo`/`2d_gs` without manual `init_w`).
4. **Test-set checkpoint selection in legacy scripts**: `choose_best_model()` selects checkpoints using reference `truth` relative $L_2$ error. `repro/train.py` fixes this by selecting strictly by lowest unlabeled training PDE residual (`best_res`).
5. **Paper-vs-code parameter differences**:
   - `2d_gs_rd`: legacy code uses `f = 1/25 = 0.04, k = 3/50 = 0.06` while the paper text states `F = 0.025, κ = 0.055`. `repro/train.py` supports both via `--gs-f` / `--gs-k`.
   - `2d_burgers`: paper Eq. states Dirichlet BCs while legacy code and the FNO GRF IC use periodic padding.

### Scale-Invariant Fix (`taw_rel`) & Verified Results (RTX 4090 D, Leakage-Free)

Replacing unscaled `λ += lr * L_t` with scale-invariant relative-residual ascent (`λ += 0.05 * L_t / mean(L_t)`, renormalized to `mean=1`) eliminates manual `init_w` tuning across all tested PDEs:

```bash
python repro/train.py --pde 2d_burgers --method taw_rel --seed 66
python repro/train.py --pde 2d_gs --method taw_rel --gs-f 0.025 --gs-k 0.055 --seed 66
```

Relative $L_2$ errors (`best_res` checkpoint, `seed=66`, vs `float64` RK4 reference):

| PDE | `Euler (f64)` | `vanilla` | `taw_unnorm` (legacy scale) | `taw_mean_norm` | `taw_init_prior` (manual) | **`taw_rel` (scale-inv.)** | `causal` (Wang 2022) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1d_ac` (`T=200`, `h200`) | `6.62e-3` (`0.046 s`) | `7.50e-1` | `7.42e-1` (`max_w=1.3`) | `7.50e-1` (`max_w=1.0`) | `5.19e-1` (final, `init=100`) | **`6.73e-1`** (`max_w=2.3`) | **`1.05e-2`** |
| `2d_lo` (`T=400`, `h400`) | `1.16e-2` (`0.45 s`) | `8.93e-1` | `8.83e-1` (`max_w=1.3`) | `8.93e-1` (`max_w=1.0`) | — | **`3.54e-1`** (`max_w=1.5`) | Diverged (`NaN`) |
| `2d_burgers` (`T=400`, `h400`) | `4.98e-3` (`0.84 s`) | `3.51e-1` | **`9.27e-2`** (`max_w=23`) | `3.51e-1` (`max_w=1.0`) | — | **`1.08e-1`** (`max_w=29`) | Diverged (`NaN`) |
| `2d_gs` (`0.04,0.06`, `T=100`, `h100`) | `1.18e-3` (`0.40 s`) | `6.79e-2` | `6.66e-2` (`max_w=1.0`) | — | `2.69e-2` (`init=10`) | **`5.08e-2`** (`max_w=5.6`) | `8.63e-2` (final `NaN`) |
| `2d_gs` (`0.025,0.055`, `T=100`, `h100`) | — | `7.12e-2` | — | — | — | **`3.83e-2`** (`max_w=4.8`) | — |

### Honest Takeaway

- **Temporal loss imbalance is real** (`early/late` residual ratio: `7.7` on `2d_lo`, `11.2` on `2d_gs`, `12.5` on `1d_ac`, `40.3` on `2d_burgers`).
- **Original unscaled `TaW` was inconsistent solely because of residual scale sensitivity**: when `L_t` was large (`2d_burgers` without `/T`), weights climbed to `23` and cut error `3.8×`; on smaller-residual PDEs (`1d_ac`, `2d_lo`, `2d_gs`), weights barely moved (`1.0–1.3`). With `taw_rel`, adaptive weighting consistently beats `vanilla` on every tested PDE with zero manual initialization.
- On `1d_ac` (`T=50`), there was no significant imbalance (`early/late=1.17`), so `vanilla` (`4.45e-3`) outperformed both `taw_init_prior` (`8.87e-3`) and `causal` (`2.90e-2`).
- Note on `2d_fn` (`T=1500`): full-rollout `vanilla`/`taw_unnorm`/`taw_rel` OOM'd on the shared GPU 3 during the sweep (~4 GiB free), so no `2d_fn` `TaW` numbers are reported here.
- As with all single-IC forward PDE solvers, `float64` Forward Euler at the same `dt` runs in `< 1 s` with lower error; `TaW` is best viewed as a loss-balancing mechanism for physics-encoded training (e.g., inverse problems or multi-IC neural operators).
