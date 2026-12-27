"""Controlled, leakage-free reproduction & confounder audit for TaW-PeRCNN and MtS-PeRCNN.

Zero test-set checkpoint selection: reports both `final` epoch metrics and
`best_res` (lowest unlabeled training PDE residual) metrics.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from models import PeRCNN
from pdes import euler_solve, get_pde_spec, make_initial_condition, rel_l2, residual, rk4_solve


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model: PeRCNN, u0_f32: torch.Tensor, ref_f32: torch.Tensor, horizons: tuple[int, ...]) -> dict:
    max_h = max(horizons)
    with torch.no_grad():
        pred = model.rollout(u0_f32, max_h)
    if not torch.isfinite(pred).all():
        return {f"h{h}": float("nan") for h in horizons} | {"diverged": True}
    out = {"diverged": False}
    for h in horizons:
        out[f"h{h}"] = rel_l2(pred[: h + 1], ref_f32[: h + 1])
    return out


def compute_step_mse(res: torch.Tensor) -> torch.Tensor:
    # res: [T, C, ...] -> [T, C] mean over spatial dims
    spatial_dims = tuple(range(2, res.ndim))
    return (res * res).mean(dim=spatial_dims)


def run_one(args) -> dict:
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")
    spec = get_pde_spec(args.pde, mode=args.mode, gs_f=args.gs_f, gs_k=args.gs_k)
    n_iters = args.iters if args.iters is not None else spec.default_iters
    lr = args.lr if args.lr is not None else spec.lr
    p_chunk = args.mts_p if args.mts_p is not None else spec.mts_p
    max_h = max(spec.eval_horizons)

    # Reference solution in float64 (cached to disk so sweeps don't recompute RK4 per seed)
    cache_file = Path(args.cache_dir) / f"{spec.name}_{args.mode}_ic{args.ic_seed}_f{spec.params.get('f','')}_k{spec.params.get('k','')}.pt"
    if cache_file.exists():
        blob = torch.load(cache_file, map_location=device, weights_only=True)
        u0_f64 = blob["u0_f64"].to(device)
        ref_f64 = blob["ref_f64"].to(device)
        eu_f64 = blob["eu_f64"].to(device)
        rk4_time = float(blob["rk4_time"])
        eu_time = float(blob["eu_time"])
    else:
        u0_f64 = make_initial_condition(spec, device, ic_seed=args.ic_seed)
        ref_f64, rk4_time = rk4_solve(spec, u0_f64, max_h)
        eu_f64, eu_time = euler_solve(spec, u0_f64, max_h)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "u0_f64": u0_f64.cpu(), "ref_f64": ref_f64.cpu(), "eu_f64": eu_f64.cpu(),
            "rk4_time": rk4_time, "eu_time": eu_time,
        }, cache_file)
    ref_f32 = ref_f64.to(torch.float32)
    u0_f32 = u0_f64.to(torch.float32)

    if args.method == "numerical":
        return {
            "pde": spec.name, "mode": args.mode, "method": "numerical", "seed": args.seed,
            "rk4_time_s": rk4_time, "euler_time_s": eu_time,
            "euler_err": {f"h{h}": rel_l2(eu_f64[: h + 1], ref_f64[: h + 1]) for h in spec.eval_horizons},
            "euler_finite": bool(torch.isfinite(eu_f64).all()),
        }

    set_seed(args.seed)
    model = PeRCNN(
        spec,
        hidden_size=args.hidden,
        kernel_size=args.kernel,
        buggy_shared_ca=args.buggy_shared_ca,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=spec.lr_step, gamma=spec.lr_gamma)

    T = spec.train_steps
    C = spec.channels

    # Adaptive weight state for TaW variants
    init_w = torch.ones((T, C), device=device, dtype=torch.float32)
    if args.method in ("taw_init_prior", "taw_fast") and spec.paper_front_steps > 0:
        if args.method == "taw_init_prior":
            init_w[: spec.paper_front_steps] = spec.paper_front_weight
    wei = init_w.clone().requires_grad_(True)
    taw_lr = args.taw_lr if args.taw_lr is not None else (
        0.05 if args.method == "taw_rel" else (1.0 if args.method == "taw_fast" else lr)
    )

    best_res_val = float("inf")
    best_state = None
    best_epoch = -1
    opt_steps = 0
    diverged_train = False
    early_late_ratio = float("nan")
    final_loss_val = float("nan")
    max_weight = 1.0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t_start = time.perf_counter()

    for epoch in range(n_iters):
        if args.method in ("mts", "mts_accum"):
            # Algorithm 1 (MtS-PeRCNN): split T into chunks of length p
            h_cur = u0_f32
            total_unweighted = 0.0
            n_chunks = 0
            if args.method == "mts_accum":
                optimizer.zero_grad(set_to_none=True)
            for s in range(0, T, p_chunk):
                cur_p = min(p_chunk, T - s)
                if args.method == "mts":
                    optimizer.zero_grad(set_to_none=True)
                traj_c = model.rollout(h_cur, cur_p)
                res_c = residual(spec, traj_c)
                loss_c = (res_c * res_c).mean()
                if not torch.isfinite(loss_c):
                    diverged_train = True
                    break
                if args.method == "mts":
                    loss_c.backward()
                    optimizer.step()
                    opt_steps += 1
                else:
                    # Exact unweighted average across T steps with 1 optimizer step per epoch
                    (loss_c * (cur_p / T)).backward()
                total_unweighted += loss_c.item() * cur_p
                n_chunks += cur_p
                h_cur = traj_c[-1:].detach()
            if diverged_train:
                break
            if args.method == "mts_accum":
                optimizer.step()
                opt_steps += 1
            unweighted_mse = total_unweighted / max(1, n_chunks)
            scheduler.step()
        else:
            optimizer.zero_grad(set_to_none=True)
            traj = model.rollout(u0_f32, T)
            res = residual(spec, traj)
            step_mse = compute_step_mse(res)  # [T, C]
            if not torch.isfinite(step_mse).all():
                diverged_train = True
                break
            unweighted_mse = step_mse.mean().item()

            if args.method == "vanilla":
                loss = step_mse.mean()
            elif args.method == "vanilla_scaled":
                # Isolates SA-RCNN's missing /T factor (sum over T, mean over space)
                loss = step_mse.sum()
            elif args.method == "taw_unnorm":
                # Original SA-RCNN formulation: missing /T + unbounded monotonic ascent
                if wei.grad is not None:
                    wei.grad = None
                loss = (wei * step_mse).sum()
            elif args.method == "taw_raw_norm":
                # TaW with /T normalized scale, unbounded monotonic ascent
                if wei.grad is not None:
                    wei.grad = None
                loss = (wei * step_mse).mean()
            elif args.method in ("taw_mean_norm", "taw_init_prior", "taw_fast", "taw_rel"):
                # Purest test of time-adaptive weighting: weights always normalized to mean=1
                if wei.grad is not None:
                    wei.grad = None
                w_norm = wei / (wei.mean(dim=0, keepdim=True) + 1e-12)
                loss = (w_norm * step_mse).mean()
            elif args.method == "causal":
                # Wang et al. (2022) causal weighting per channel, normalized to mean=1
                with torch.no_grad():
                    per_t = step_mse.detach()
                    cum_prev = torch.cumsum(per_t, dim=0) - per_t
                    eps = args.causal_eps / (per_t.mean(dim=0, keepdim=True) + 1e-12)
                    w_c = torch.exp(-torch.clamp(eps * cum_prev, max=50.0))
                    w_c = w_c / (w_c.mean(dim=0, keepdim=True) + 1e-12)
                loss = (w_c * step_mse).mean()
            else:
                raise ValueError(f"Unknown method: {args.method}")

            loss.backward()
            optimizer.step()
            opt_steps += 1

            if args.method in ("taw_unnorm", "taw_raw_norm", "taw_mean_norm", "taw_init_prior", "taw_fast", "taw_rel"):
                with torch.no_grad():
                    if args.method == "taw_rel":
                        # Scale-invariant ascent: normalize per-step residual by epoch mean so update speed is PDE-independent
                        rel_r = step_mse.detach() / (step_mse.detach().mean(dim=0, keepdim=True) + 1e-12)
                        wei.add_(taw_lr * rel_r)
                        # Renormalize to keep mean=1 and prevent unbounded drift
                        wei.div_(wei.mean(dim=0, keepdim=True) + 1e-12)
                        wei.clamp_(min=1e-2, max=1e2)
                    else:
                        # Ascent step matching paper Eq. (17)
                        wei.add_(taw_lr * wei.grad)
                        if args.method in ("taw_mean_norm", "taw_init_prior", "taw_fast"):
                            wei.clamp_(min=1e-3, max=1e3)
                    max_weight = float(wei.max().item())

            scheduler.step()

            if epoch == n_iters - 1:
                with torch.no_grad():
                    pt = step_mse.mean(dim=1)
                    q = max(1, T // 10)
                    early_late_ratio = float((pt[:q].mean() / (pt[-q:].mean() + 1e-18)).item())

        final_loss_val = unweighted_mse
        # Checkpoint selection strictly by UNLABELED training PDE residual (zero test leakage!)
        if unweighted_mse < best_res_val:
            best_res_val = unweighted_mse
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_time = time.perf_counter() - t_start
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0

    final_metrics = evaluate(model, u0_f32, ref_f32, spec.eval_horizons)
    if best_state is not None:
        model.load_state_dict(best_state)
        best_metrics = evaluate(model, u0_f32, ref_f32, spec.eval_horizons)
    else:
        best_metrics = final_metrics

    return {
        "pde": spec.name,
        "mode": args.mode,
        "method": args.method,
        "seed": args.seed,
        "iters": n_iters,
        "lr": lr,
        "mts_p": p_chunk if "mts" in args.method else None,
        "opt_steps": opt_steps,
        "wall_time_s": round(wall_time, 3),
        "peak_vram_mb": round(peak_mb, 1),
        "rk4_time_s": round(rk4_time, 4),
        "euler_time_s": round(eu_time, 4),
        "diverged_train": diverged_train,
        "final_res_mse": final_loss_val,
        "best_res_mse": best_res_val,
        "best_epoch": best_epoch,
        "early_late_ratio": early_late_ratio,
        "max_weight": max_weight,
        "final_err": final_metrics,
        "best_res_err": best_metrics,
        "buggy_shared_ca": args.buggy_shared_ca,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pde", required=True, choices=["1d_ac", "2d_burgers", "2d_lo", "2d_gs", "2d_fn"])
    ap.add_argument("--mode", default="taw", choices=["taw", "mts"])
    ap.add_argument("--method", required=True, choices=[
        "numerical", "vanilla", "vanilla_scaled", "taw_unnorm", "taw_raw_norm",
        "taw_mean_norm", "taw_init_prior", "taw_fast", "taw_rel", "causal", "mts", "mts_accum",
    ])
    ap.add_argument("--taw-lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=66)
    ap.add_argument("--ic-seed", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=8)
    ap.add_argument("--kernel", type=int, default=5)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--mts-p", type=int, default=None)
    ap.add_argument("--causal-eps", type=float, default=1.0)
    ap.add_argument("--gs-f", type=float, default=0.04)
    ap.add_argument("--gs-k", type=float, default=0.06)
    ap.add_argument("--buggy-shared-ca", action="store_true")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    res = run_one(args)
    line = json.dumps(res, ensure_ascii=False)
    print(line)
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
