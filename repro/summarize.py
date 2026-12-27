"""Summarize results/sweep.jsonl into a compact scientific audit table."""
from __future__ import annotations

import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def fmt_stats(vals: list[float]) -> str:
    clean = [v for v in vals if v is not None and math.isfinite(v)]
    if not clean:
        return "NaN"
    if len(clean) == 1:
        return f"{clean[0]:.3e}"
    return f"{statistics.mean(clean):.2e}±{statistics.stdev(clean):.1e}"


def main() -> int:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "results/sweep.jsonl")
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_pde = defaultdict(list)
    for r in rows:
        by_pde[r["pde"]].append(r)

    for pde in ["1d_ac", "2d_lo", "2d_burgers", "2d_gs", "2d_fn"]:
        pr = by_pde.get(pde)
        if not pr:
            continue
        print(f"\n### {pde}")
        num = [r for r in pr if r.get("method") == "numerical" and "error" not in r]
        if num:
            nr = num[0]
            e_str = ", ".join(f"{k}={v:.2e}" for k, v in nr["euler_err"].items())
            print(f"- **Numerical baseline**: RK4(f64)={nr['rk4_time_s']:.3f}s | Euler(f64)={nr['euler_time_s']:.3f}s (finite={nr['euler_finite']}: {e_str})")
        # Determine horizon keys
        sample = next((r for r in pr if r.get("method") != "numerical" and "error" not in r), None)
        if not sample:
            continue
        hkeys = [k for k in sample["best_res_err"].keys() if k.startswith("h")]
        header = "| method | seeds(ok/n) | opt_steps | wall_s | " + " | ".join(f"best_res {k}" for k in hkeys) + " | " + f"final {hkeys[-1]} | early/late | max_w |"
        sep = "| --- | --- | --- | --- | " + " | ".join("---" for _ in hkeys) + " | --- | --- | --- |"
        print(header)
        print(sep)
        order = ["vanilla", "vanilla_scaled", "taw_unnorm", "taw_mean_norm", "causal", "mts", "mts_accum", "taw_raw_norm", "taw_init_prior"]
        seen = set(r["method"] for r in pr if r["method"] != "numerical")
        for m in [x for x in order if x in seen] + sorted(seen - set(order)):
            mr = [r for r in pr if r["method"] == m]
            errs = [r for r in mr if "error" in r]
            ok = [r for r in mr if "error" not in r]
            n_fin = sum(1 for r in ok if not r["diverged_train"] and not r["best_res_err"].get("diverged", True))
            steps = ok[0]["opt_steps"] if ok else "-"
            wt = f"{statistics.mean([r['wall_time_s'] for r in ok]):.1f}" if ok else "-"
            hs = " | ".join(fmt_stats([r["best_res_err"].get(k, float("nan")) for r in ok]) for k in hkeys)
            fin_last = fmt_stats([r["final_err"].get(hkeys[-1], float("nan")) for r in ok])
            el = fmt_stats([r.get("early_late_ratio", float("nan")) for r in ok])
            mw = f"{max(r.get('max_weight', 1.0) for r in ok):.2g}" if ok else "-"
            extra = f" (err={len(errs)})" if errs else ""
            print(f"| `{m}` | {n_fin}/{len(mr)}{extra} | {steps} | {wt} | {hs} | {fin_last} | {el} | {mw} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
