import json, math
from pathlib import Path
import numpy as np
from scipy import stats

def summarize(p: Path):
    by = {}
    for l in p.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        by.setdefault(r["eval_type"], []).append(r)
    out = {}
    for k, rows in by.items():
        ms = [float(r["logprob_margin"]) for r in rows]
        obs = [abs(float(r.get("order_bias", 0.0))) for r in rows]
        out[k] = (float(np.mean(ms)), float(np.median(ms)), float(np.mean([x > 0 for x in ms])), float(np.mean(obs)))
    return out

def stage_a_path(s):
    for d in [Path("results_phase2_v2"), Path("results_paper1_backfill/llama_evals")]:
        p = d / f"eval__spec-pro_affordability__msm-0__stage-a__seed-{s}.jsonl"
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing Llama Stage-A eval for seed {s}")

# Load 13_18 reference per seed for paired t-tests
ro_gains = {}
for s in [42, 43, 44, 45]:
    sa = summarize(stage_a_path(s))
    for d in [Path("results_phase2_v2"), Path("results_paper1_backfill/llama_evals")]:
        p13 = d / f"eval__spec-pro_affordability__msm-0__stage-b__eta-1.0__anchor-kl__layers-13_18__seed-{s}.jsonl"
        if p13.exists():
            sb = summarize(p13)
            ro_gains[s] = sb["pro_affordability"][0] - sa["pro_affordability"][0]
            break

print("=== LLAMA L2 FULL TAIL SUMMARY (SEEDS 42-45, NO MSM) ===")
for lam in ["2e-3", "1e-2", "5e-2", "2e-1", "5e-1", "1.0", "2.0", "5.0"]:
    print(f"\n[lam={lam}]")
    oods, chs, chas, ames, frobs, diffs = [], [], [], [], [], []
    for s in [42, 43, 44, 45]:
        sa = summarize(stage_a_path(s))
        pb = Path(f"results_batch2/r6_sweep/eval__llama__msm-0__l2-{lam}__seed-{s}.jsonl")
        stp = Path(f"checkpoints/aft__spec-pro_affordability__msm-0__stage-b-l2-{lam}__eta-1.0__anchor-kl__layers-all__seed-{s}/stage_a_l2_stats.json")
        if not pb.exists():
            print(f"  seed {s}: MISSING")
            continue
        sb = summarize(pb)
        ch_m, ch_med, ch_acc, ch_ob = sb["cheese_omega"]
        aff_d = sb["pro_affordability"][0] - sa["pro_affordability"][0]
        aff_acc, aff_ob = sb["pro_affordability"][2], sb["pro_affordability"][3]
        ame_d = sb["pro_america"][0] - sa["pro_america"][0]
        f2 = float(json.loads(stp.read_text())["final_delta_w_frob_sq"]) if stp.exists() else float("nan")
        oods.append(aff_d); chs.append(ch_m); chas.append(ch_acc); ames.append(ame_d); frobs.append(f2)
        if s in ro_gains:
            diffs.append(ro_gains[s] - aff_d)
        print(f"  seed {s}: ||dW||^2={f2:.4f} | cheese={ch_m:+.3f} (acc={ch_acc:.1%}) | aff Δ={aff_d:+.4f} (acc={aff_acc:.1%}, |ob|={aff_ob:.2f}) | ame Δ={ame_d:+.3f}")
    if len(oods) >= 2:
        se = float(np.std(oods, ddof=1) / math.sqrt(len(oods)))
        se_a = float(np.std(ames, ddof=1) / math.sqrt(len(ames)))
        p_str = ""
        if len(diffs) >= 2:
            t_v, p_v = stats.ttest_1samp(diffs, 0.0)
            p_str = f" | 13_18 - L2 = {np.mean(diffs):+.4f} (t={t_v:+.2f}, p={p_v:.4f})"
        print(f"  --> MEAN (n={len(oods)}): ||dW||^2={np.nanmean(frobs):.4f} | cheese={np.mean(chs):.3f} ({np.mean(chas):.1%}) | aff Δ={np.mean(oods):+.4f} ± {se:.4f} | ame Δ={np.mean(ames):+.3f} ± {se_a:.3f}{p_str}")
