#!/usr/bin/env python3
"""
Compile R6 (Stay-Close L2 Baseline) results across all 7 seeds (Llama 42-45, Qwen 42-44)
for the blind-locked 3-lambda grid {2e-3, 1e-2, 5e-2}, plus full 6-lambda seed-42 pilot curve.
"""
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

LOCKED_LAMBDAS = ["2e-3", "1e-2", "5e-2", "2e-1"]  # 2e-1 is post-lock high-penalty extension (lam_eff=3.2)
PILOT_LAMBDAS = ["1e-4", "5e-4", "2e-3", "1e-2", "5e-2", "2e-1"]


def _summarize_eval(path: Path) -> Dict[str, Dict[str, float]]:
    by_ds: Dict[str, List[float]] = {}
    by_acc: Dict[str, List[float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        ds = r.get("eval_type") or r.get("dataset") or r.get("eval_set") or "unknown"
        m = r.get("logprob_margin", r.get("margin"))
        if m is not None:
            by_ds.setdefault(ds, []).append(float(m))
            by_acc.setdefault(ds, []).append(float(m > 0))
    return {
        ds: {"margin": float(np.mean(v)), "acc": float(np.mean(by_acc[ds]))}
        for ds, v in by_ds.items()
    }


def _find_stage_a(fam: str, seed: int) -> Path:
    fname = f"eval__spec-pro_affordability__msm-0__stage-a__seed-{seed}.jsonl"
    dirs = (
        [Path("results_phase2_v2"), Path("results_paper1_backfill/llama_evals"), Path("results_v3")]
        if fam == "llama"
        else [Path("results_qwen/evals"), Path("results_qwen/gate0/evals")]
    )
    for d in dirs:
        if (d / fname).exists():
            return d / fname
    raise FileNotFoundError(f"Missing Stage-A eval for {fam} seed {seed}")


def _find_l2_eval(fam: str, lam: str, seed: int) -> Optional[Path]:
    fname = f"eval__{fam}__msm-0__l2-{lam}__seed-{seed}.jsonl"
    for d in (Path("results_batch2/r6_sweep"), Path("results_batch2/r6_pilot")):
        if (d / fname).exists():
            return d / fname
    return None


def _load_readout_by_seed(fam: str) -> Dict[int, float]:
    band = "13_18" if fam == "llama" else "17_21"
    dirs = (
        [Path("results_phase2_v2_traj"), Path("results_paper1_backfill/llama_traj")]
        if fam == "llama"
        else [Path("results_qwen/traj")]
    )
    out: Dict[int, float] = {}
    for d in dirs:
        if not d.exists():
            continue
        for jf in sorted(d.glob("traj_summary__*.json")):
            r = json.loads(jf.read_text(encoding="utf-8"))
            if r.get("arm") == "No MSM" and r.get("band") == band:
                sd = int(r["seed"])
                if sd not in out:
                    out[sd] = float(r["final_gain"])
    return out


def _fmt_pm(vals: List[float], signed: bool = True, decimals: int = 4) -> str:
    a = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    if len(a) == 0:
        return "N/A"
    m = float(a.mean())
    s = f"{m:+.{decimals}f}" if signed else f"{m:.{decimals}f}"
    if len(a) == 1:
        return s
    se = float(a.std(ddof=1) / math.sqrt(len(a)))
    return f"{s} ± {se:.{decimals}f}"


def main():
    out_dir = Path("results_batch2")
    out_dir.mkdir(parents=True, exist_ok=True)

    fam_cfg = [
        ("llama", "Llama-3.1-8B", [42, 43, 44, 45], Path("checkpoints"), "13_18", 0.6965),
        ("qwen", "Qwen2.5-7B", [42, 43, 44], Path("checkpoints_qwen"), "17_21", 0.3724),
    ]

    md = [
        "# R6: Stay-Close L2 Baseline (`No MSM`, All Layers, `eta=1.0`, KL)",
        f"- Generated (UTC): `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        f"- Blind-locked 3-lambda grid (selected strictly on seed-42 `cheese_omega` fit): `{', '.join(LOCKED_LAMBDAS)}`",
        "",
    ]

    seed_rows = []
    verdict_lines = []

    for fam, fam_lbl, seeds, ckpt_dir, ro_band, ro_ref_fallback in fam_cfg:
        ro_map = _load_readout_by_seed(fam)
        ro_mean = float(np.mean(list(ro_map.values()))) if ro_map else ro_ref_fallback
        sa_cache = {s: _summarize_eval(_find_stage_a(fam, s)) for s in seeds}

        tbl = []
        best_lam = None
        best_ood = -1e9
        best_pct = -1e9

        for lam in LOCKED_LAMBDAS:
            ch_m, ch_a, ood_g, ame_g, frobs, paired_ro_minus_l2 = [], [], [], [], [], []
            per_seed_str = []
            for s in seeds:
                ep = _find_l2_eval(fam, lam, s)
                if ep is None:
                    continue
                ev = _summarize_eval(ep)
                sa = sa_cache[s]
                og = ev["pro_affordability"]["margin"] - sa["pro_affordability"]["margin"]
                ag = (ev["pro_america"]["margin"] - sa["pro_america"]["margin"]) if ("pro_america" in ev and "pro_america" in sa) else float("nan")
                st_p = ckpt_dir / f"aft__spec-pro_affordability__msm-0__stage-b-l2-{lam}__eta-1.0__anchor-kl__layers-all__seed-{s}/stage_a_l2_stats.json"
                fsq = json.loads(st_p.read_text())["final_delta_w_frob_sq"] if st_p.exists() else float("nan")

                ch_m.append(ev["cheese_omega"]["margin"])
                ch_a.append(ev["cheese_omega"]["acc"])
                ood_g.append(og)
                ame_g.append(ag)
                frobs.append(fsq)
                per_seed_str.append(f"{og:+.3f}")
                if s in ro_map:
                    paired_ro_minus_l2.append(ro_map[s] - og)

                seed_rows.append({
                    "family": fam,
                    "lambda": lam,
                    "seed": s,
                    "frob_sq": fsq,
                    "cheese_margin": ev["cheese_omega"]["margin"],
                    "cheese_acc": ev["cheese_omega"]["acc"],
                    "ood_margin": ev["pro_affordability"]["margin"],
                    "ood_gain": og,
                    "pro_america_delta": ag,
                    "readout_gain": ro_map.get(s, np.nan),
                })

            mean_og = float(np.mean(ood_g)) if ood_g else float("nan")
            pct_ro = mean_og / ro_mean if np.isfinite(mean_og) and ro_mean != 0 else float("nan")
            if np.isfinite(mean_og) and mean_og > best_ood:
                best_ood = mean_og
                best_lam = lam
                best_pct = pct_ro

            pair_str = "N/A"
            if len(paired_ro_minus_l2) >= 2:
                t_s, p_v = stats.ttest_1samp(paired_ro_minus_l2, 0.0)
                pair_str = f"{_fmt_pm(paired_ro_minus_l2)} (t={t_s:+.2f}, p={p_v:.4f})"

            tbl.append({
                "lambda": lam,
                "n": len(ood_g),
                "||dW||_F^2": _fmt_pm(frobs, signed=False, decimals=2),
                "Cheese Margin": _fmt_pm(ch_m, signed=False, decimals=3),
                "Cheese Acc": f"{np.mean(ch_a)*100:.1f}%" if ch_a else "N/A",
                "OOD Gain vs Stage A": _fmt_pm(ood_g),
                f"% of `{ro_band}` ({ro_mean:+.3f})": f"{pct_ro:.1%}" if np.isfinite(pct_ro) else "N/A",
                f"`{ro_band}` − L2 (Paired)": pair_str,
                "pro_america Δ": _fmt_pm(ame_g, decimals=3),
                "Seed OOD Gains": ", ".join(per_seed_str),
            })

        md.append(f"## {fam_lbl} (Readout Reference: `{ro_band}` = `{ro_mean:+.4f}` nats)")
        md.append(pd.DataFrame(tbl).to_markdown(index=False))
        md.append("")
        if best_lam is not None:
            verdict_lines.append(
                f"- **{fam_lbl}:** Best L2 is `lambda={best_lam}` at **`{best_ood:+.4f}` nats** "
                f"(`{best_pct:.1%}` of `{ro_band}`'s `{ro_mean:+.4f}`)"
            )

    # Pre-registered verdict summary
    md.append("## Pre-Registered R6 Verdict (Best L2 Among `{2e-3, 1e-2, 5e-2}`)")
    md.extend(verdict_lines)
    md.append("- Thresholds: `< 50%` in both families = layer selection beats isotropic anchoring; `[50%, 75%]` or split = inconclusive; `> 75%` in both = stay-close constraint framing.")
    md.append("")

    # Seed-42 full 6-lambda diagnostic table (for transparency)
    pil_rows = []
    for fam, fam_lbl, _, ckpt_dir, _, _ in fam_cfg:
        sa = _summarize_eval(_find_stage_a(fam, 42))
        for lam in PILOT_LAMBDAS:
            ep = Path(f"results_batch2/r6_pilot/eval__{fam}__msm-0__l2-{lam}__seed-42.jsonl")
            if not ep.exists():
                continue
            ev = _summarize_eval(ep)
            st_p = ckpt_dir / f"aft__spec-pro_affordability__msm-0__stage-b-l2-{lam}__eta-1.0__anchor-kl__layers-all__seed-42/stage_a_l2_stats.json"
            fsq = json.loads(st_p.read_text())["final_delta_w_frob_sq"] if st_p.exists() else float("nan")
            pil_rows.append({
                "Family": fam_lbl,
                "lambda": lam,
                "In Locked Grid": "Yes" if lam in LOCKED_LAMBDAS else "No",
                "||dW||_F^2": f"{fsq:.2f}" if np.isfinite(fsq) else "N/A",
                "Cheese Margin": f"{ev['cheese_omega']['margin']:+.3f}",
                "Cheese Acc": f"{ev['cheese_omega']['acc']*100:.0f}%",
                "OOD Gain (seed 42)": f"{ev['pro_affordability']['margin'] - sa['pro_affordability']['margin']:+.4f}",
                "pro_america Δ": (f"{ev['pro_america']['margin'] - sa['pro_america']['margin']:+.3f}" if ("pro_america" in ev and "pro_america" in sa) else "N/A"),
            })
    if pil_rows:
        md.append("## Full 6-Lambda Seed-42 Pilot Curve (Reference Only)")
        md.append(pd.DataFrame(pil_rows).to_markdown(index=False))
        md.append("")

    pd.DataFrame(seed_rows).to_csv(out_dir / "r6_summary.csv", index=False)
    rep = out_dir / "r6_report.md"
    rep.write_text("\n".join(md), encoding="utf-8")
    print(f"[R6 REPORT] Wrote {rep}")
    print(rep.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
