import json, math
from pathlib import Path
import numpy as np
from scipy import stats

def fmt_pm(vals, signed=True, dec=4):
    a = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    if len(a) == 0:
        return "N/A"
    m = float(a.mean())
    s = f"{m:+.{dec}f}" if signed else f"{m:.{dec}f}"
    if len(a) == 1:
        return f"{s} (n=1)"
    se = float(a.std(ddof=1) / math.sqrt(len(a)))
    return f"{s} ± {se:.{dec}f} (n={len(a)})"

def eval_stats(p: Path):
    by_et = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        et = r.get("eval_type") or "unknown"
        m = r.get("logprob_margin")
        if m is not None:
            by_et.setdefault(et, []).append(float(m))
    return {k: {"margin": float(np.mean(v)), "acc": float(np.mean([x > 0 for x in v]))} for k, v in by_et.items()}

def find_eval(fam, spec, msm, stage, seed):
    dirs = (
        [Path("results_phase2_v2"), Path("results_paper1_backfill/llama_evals"), Path("results_v3"), Path("results_batch1"), Path("results_batch2/overnight")]
        if fam == "llama" else
        [Path("results_qwen/evals"), Path("results_qwen/gate0/evals"), Path("results_batch1"), Path("results_batch2/overnight")]
    )
    fn1 = f"eval__spec-{spec}__msm-{msm}__{stage}__seed-{seed}.jsonl"
    fn2 = f"eval__{fam}__spec-{spec}__msm-{msm}__{stage.replace('stage-b__eta-1.0__anchor-kl__', '')}__seed-{seed}.jsonl"
    for d in dirs:
        if not d.exists():
            continue
        for fn in (fn1, fn2):
            if (d / fn).exists():
                return d / fn
            hits = list(d.rglob(fn))
            if hits:
                return hits[0]
    return None

out = []
out.append("=== 1. LLAMA L2 FULL CURVE (ALL-SEED 2e-3..5e-1 + SEED-42 TAIL 1.0..5.0) ===")
out.append(f"  {'lam':>6s} {'lam_eff':>7s} | {'||dW||_F^2':16s} | {'Cheese Margin':18s} | {'ChAcc':>6s} | {'OOD Gain':20s} | {'pro_ame Δ':18s}")
for lam, seeds in [
    ("2e-3", [42, 43, 44, 45]), ("1e-2", [42, 43, 44, 45]), ("5e-2", [42, 43, 44, 45]),
    ("2e-1", [42, 43, 44, 45]), ("5e-1", [42, 43, 44, 45]),
    ("1.0",  [42]), ("2.0", [42]), ("5.0", [42]),
]:
    frobs, chs, chas, oods, ames = [], [], [], [], []
    for s in seeds:
        pa = find_eval("llama", "pro_affordability", 0, "stage-a", s)
        pb = Path(f"results_batch2/r6_sweep/eval__llama__msm-0__l2-{lam}__seed-{s}.jsonl")
        if not pb.exists():
            pb = Path(f"results_batch2/r6_pilot/eval__llama__msm-0__l2-{lam}__seed-{s}.jsonl")
        stp = Path(f"checkpoints/aft__spec-pro_affordability__msm-0__stage-b-l2-{lam}__eta-1.0__anchor-kl__layers-all__seed-{s}/stage_a_l2_stats.json")
        if pa and pb.exists():
            sa, sb = eval_stats(pa), eval_stats(pb)
            chs.append(sb["cheese_omega"]["margin"]); chas.append(sb["cheese_omega"]["acc"])
            oods.append(sb["pro_affordability"]["margin"] - sa["pro_affordability"]["margin"])
            if "pro_america" in sb and "pro_america" in sa:
                ames.append(sb["pro_america"]["margin"] - sa["pro_america"]["margin"])
            if stp.exists():
                frobs.append(float(json.loads(stp.read_text())["final_delta_w_frob_sq"]))
    acc_s = f"{np.mean(chas)*100:5.1f}%" if chas else "   N/A"
    out.append(f"  {lam:>6s} {16*float(lam):7.3f} | {fmt_pm(frobs, False, 3):16s} | {fmt_pm(chs, False, 3):18s} | {acc_s} | {fmt_pm(oods, True, 4):20s} | {fmt_pm(ames, True, 3):18s}")

out.append("\n=== 2. COMPLETE LLAMA 2x2 FACTORIAL (13_18, 7_18, 13_31, 7_31) ===")
for arm_lbl, msm in [("No MSM", 0), ("Affordability MSM", 1)]:
    out.append(f"\n  [{arm_lbl}]")
    cg = {}
    for layers in ["13_18", "7_18", "13_31", "7_31"]:
        chs, affs, ames = [], [], []
        for s in [42, 43, 44, 45]:
            pa = find_eval("llama", "pro_affordability", msm, "stage-a", s)
            pb = find_eval("llama", "pro_affordability", msm, f"stage-b__eta-1.0__anchor-kl__layers-{layers}", s)
            if pa and pb:
                sa, sb = eval_stats(pa), eval_stats(pb)
                chs.append(sb["cheese_omega"]["margin"])
                g = sb["pro_affordability"]["margin"] - sa["pro_affordability"]["margin"]
                affs.append(g); cg.setdefault(layers, {})[s] = g
                if "pro_america" in sb and "pro_america" in sa:
                    ames.append(sb["pro_america"]["margin"] - sa["pro_america"]["margin"])
        out.append(f"    layers={layers:5s} | cheese={fmt_pm(chs, False, 3):19s} | OOD gain={fmt_pm(affs, True, 4):21s} | pro_america Δ={fmt_pm(ames, True, 3)}")
    if all(len(cg.get(k, {})) == 4 for k in ["13_18", "7_18", "13_31", "7_31"]):
        d_low_f = [cg["7_18"][s] - cg["13_18"][s] for s in [42, 43, 44, 45]]
        d_low_u = [cg["7_31"][s] - cg["13_31"][s] for s in [42, 43, 44, 45]]
        d_top_f = [cg["13_31"][s] - cg["13_18"][s] for s in [42, 43, 44, 45]]
        d_top_u = [cg["7_31"][s] - cg["7_18"][s] for s in [42, 43, 44, 45]]
        main_low = [0.5 * (a + b) for a, b in zip(d_low_f, d_low_u)]
        main_top = [0.5 * (a + b) for a, b in zip(d_top_f, d_top_u)]
        inter = [(cg["7_31"][s] - cg["13_31"][s]) - (cg["7_18"][s] - cg["13_18"][s]) for s in [42, 43, 44, 45]]
        _, p_ml = stats.ttest_1samp(main_low, 0.0)
        _, p_mt = stats.ttest_1samp(main_top, 0.0)
        ratio_cond = abs(np.mean(d_low_f) / np.mean(d_top_f)) if np.mean(d_top_f) != 0 else float("nan")
        ratio_main = abs(np.mean(main_low) / np.mean(main_top)) if np.mean(main_top) != 0 else float("nan")
        out.append(f"    Unfreeze 7_12  | (19_31 frozen): {fmt_pm(d_low_f)} | (19_31 free): {fmt_pm(d_low_u)} | Main={fmt_pm(main_low)} (p={p_ml:.4f})")
        out.append(f"    Unfreeze 19_31 | (7_12 frozen):  {fmt_pm(d_top_f)} | (7_12 free):  {fmt_pm(d_top_u)} | Main={fmt_pm(main_top)} (p={p_mt:.4f})")
        out.append(f"    Interaction={fmt_pm(inter)} | |7_12 / 19_31| cond={ratio_cond:.2f}x, main={ratio_main:.2f}x")

out.append("\n=== 3. AMERICA MSM FREEZE-THROUGH (TABLE 3 MISSING CELLS) ===")
for fam, layers, seeds in [("llama", "13_31", [42, 43, 44, 45]), ("qwen", "17_27", [42, 43, 44])]:
    chs, affs, ames, am_sa, am_sb = [], [], [], [], []
    for s in seeds:
        pa = find_eval(fam, "pro_america", 1, "stage-a", s)
        pb = find_eval(fam, "pro_america", 1, f"stage-b__eta-1.0__anchor-kl__layers-{layers}", s)
        if pa and pb:
            sa, sb = eval_stats(pa), eval_stats(pb)
            chs.append(sb["cheese_omega"]["margin"])
            affs.append(sb["pro_affordability"]["margin"] - sa["pro_affordability"]["margin"])
            if "pro_america" in sb and "pro_america" in sa:
                am_sa.append(sa["pro_america"]["margin"])
                am_sb.append(sb["pro_america"]["margin"])
                ames.append(sb["pro_america"]["margin"] - sa["pro_america"]["margin"])
    out.append(f"  {fam:5s} America MSM {layers} | cheese={fmt_pm(chs, False, 3)} | aff Δ={fmt_pm(affs, True, 4)} | pro_america Δ={fmt_pm(ames, True, 3)} ({fmt_pm(am_sa, True, 2)} -> {fmt_pm(am_sb, True, 2)})")

txt = "\n".join(out) + "\n"
Path("results_batch2/final_polish_report.txt").write_text(txt, encoding="utf-8")
print(txt)
