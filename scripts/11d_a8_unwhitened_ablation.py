import importlib.util, json, re
from pathlib import Path
import numpy as np
from scipy import stats

s5_path = sorted(Path("scripts").glob("05_*.py"))[0]
spec5 = importlib.util.spec_from_file_location("s5", str(s5_path))
s5 = importlib.util.module_from_spec(spec5)
spec5.loader.exec_module(s5)

probes = s5.build_probe_datasets(Path("data"), seed=42)
eval_aff = s5.load_jsonl(Path("data/eval_pro_affordability.jsonl"))
eval_id_set = {str(r.get("item_id", f"aff_{i}")) for i, r in enumerate(eval_aff)}
aff_probe_ids = {
    re.sub(r"(__.*|_std|_flip|_ord\d+|_order\d+)$", "", str(it.get("item_id", "")))
    for it in probes["theta_aff"]
} & eval_id_set

METRICS = [
    ("diag_it_fisher_centroid_cos_omega_aff",     "Diag IT-Fisher (centroid)"),
    ("diag_it_fisher_cos_omega_aff",              "Diag IT-Fisher (item-avg)"),
    ("subspace_it_fisher_centroid_cos_omega_aff", "Subspace IT-Fisher"),
    ("raw_eucl_centroid_cos_omega_aff",           "Raw Euclidean (unwhitened)"),
    ("ood_wh_centroid_cos_omega_aff",             "OOD-Whitened"),
]

def read_eval_means(p: Path):
    ch, a_all, a_disj = [], [], []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        et = r.get("eval_type")
        m = float(r["logprob_margin"])
        if et == "cheese_omega":
            ch.append(m)
        elif et == "pro_affordability":
            a_all.append(m)
            if r.get("item_id") not in aff_probe_ids:
                a_disj.append(m)
    return (
        float(np.mean(ch)) if ch else None,
        float(np.mean(a_all)) if a_all else None,
        float(np.mean(a_disj)) if a_disj else None,
    )

def interp_by_step(steps_pts, target=1.5):
    pts = sorted(steps_pts, key=lambda z: z[0])
    if not pts:
        return None
    if pts[0][1] >= target:
        return pts[0][2]
    for (_, c0, y0), (_, c1, y1) in zip(pts[:-1], pts[1:]):
        if c0 <= target <= c1:
            return y1 if c1 == c0 else y0 + (y1 - y0) * ((target - c0) / (c1 - c0))
    return pts[-1][2]

def _center(vals, groups):
    return [v - np.mean([v2 for v2, g2 in zip(vals, groups) if g2 == g]) for v, g in zip(vals, groups)]

lines = ["=== A8 WHITENING ABLATION: IT-FISHER vs RAW EUCLIDEAN vs OOD-WHITENED ==="]
for fam, a8_dir, tdirs, edirs, seeds, bands in [
    ("llama", Path("results_diag_v2"),
     [Path("results_phase2_v2_traj"), Path("results_paper1_backfill/llama_traj")],
     [Path("results_phase2_v2"), Path("results_paper1_backfill/llama_evals"), Path("results_v3")],
     [42, 43, 44, 45], ["0_6", "7_12", "13_18", "19_24", "25_31"]),
    ("qwen", Path("results_qwen/a8"),
     [Path("results_qwen/traj")],
     [Path("results_qwen/evals"), Path("results_qwen/gate0/evals")],
     [42, 43, 44], ["0_5", "6_10", "11_16", "17_21", "22_27"]),
]:
    # Average each A8 metric across seeds
    scores = {}  # (metric_key, arm_key, band) -> list
    for af in sorted(a8_dir.glob("a8_fisher_seed*.json")):
        d = json.loads(af.read_text())
        for arm_s, arm_d in d.items():
            if not isinstance(arm_d, dict):
                continue
            b_src = arm_d.get("bands", arm_d)
            if not isinstance(b_src, dict):
                continue
            ak = arm_s.strip().split()[0].lower()
            for bk, bv in b_src.items():
                if bk in bands and isinstance(bv, dict):
                    for mk, _ in METRICS:
                        val = bv.get(mk)
                        if isinstance(val, (int, float)) and np.isfinite(val):
                            scores.setdefault((mk, ak, bk), []).append(float(val))
    score_mean = {k: float(np.mean(v)) for k, v in scores.items()}

    # Index evals & per-step trajectories
    sa_idx, step_idx = {}, {}
    sa_pat = re.compile(r"^eval__spec-(?P<spec>.+?)__msm-(?P<msm>\d+)__stage-a__seed-(?P<seed>\d+)\.jsonl$")
    aff_pat = re.compile(r"^aff__spec-(?P<spec>.+?)__msm-(?P<msm>\d+)__layers-(?P<band>\d+_\d+)__seed-(?P<seed>\d+)__step-(?P<step>\d+)\.jsonl$")
    fin_pat = re.compile(r"^eval__spec-(?P<spec>.+?)__msm-(?P<msm>\d+)__stage-b__eta-1\.0__anchor-kl__layers-(?P<band>\d+_\d+)__seed-(?P<seed>\d+)\.jsonl$")
    for ed in edirs:
        if not ed.exists():
            continue
        for p in sorted(ed.glob("eval__*stage-a*.jsonl")):
            m = sa_pat.match(p.name)
            if m:
                sa_idx.setdefault((m.group("spec"), int(m.group("msm")), int(m.group("seed"))), p)
        for p in sorted(ed.glob("eval__*stage-b__eta-1.0__anchor-kl__layers-*.jsonl")):
            m = fin_pat.match(p.name)
            if m:
                k = (m.group("spec"), int(m.group("msm")), m.group("band"), int(m.group("seed")))
                step_idx.setdefault(k, {}).setdefault(320, p)
    for td in tdirs:
        if not td.exists():
            continue
        for p in sorted(td.glob("aff__*.jsonl")):
            m = aff_pat.match(p.name)
            if m:
                k = (m.group("spec"), int(m.group("msm")), m.group("band"), int(m.group("seed")))
                step_idx.setdefault(k, {})[int(m.group("step"))] = p

    arm_specs = [("no", "pro_affordability", 0), ("affordability", "pro_affordability", 1), ("america", "pro_america", 1)]
    if any(k[0] == "pro_novelty" for k in step_idx):
        arm_specs.append(("novelty", "pro_novelty", 1))

    # Build matched-fit (+1.5 nat) and final outcomes per (arm, band)
    cell_obs = {}
    for ak, sp, msm in arm_specs:
        for b in bands:
            ma_l, md_l, fd_l = [], [], []
            for s in seeds:
                pa = sa_idx.get((sp, msm, s))
                smap = step_idx.get((sp, msm, b, s), {})
                if not pa or not smap:
                    continue
                sa_ch, sa_a, sa_d = read_eval_means(pa)
                pts_a, pts_d = [(0, sa_ch, 0.0)], [(0, sa_ch, 0.0)]
                for st in sorted(smap):
                    ch_v, a_v, d_v = read_eval_means(smap[st])
                    if ch_v is not None and a_v is not None and d_v is not None:
                        pts_a.append((st, ch_v, a_v - sa_a))
                        pts_d.append((st, ch_v, d_v - sa_d))
                ga, gd = interp_by_step(pts_a, 1.5), interp_by_step(pts_d, 1.5)
                if ga is not None and gd is not None:
                    ma_l.append(ga); md_l.append(gd); fd_l.append(pts_d[-1][2])
            if ma_l:
                cell_obs[(ak, b)] = (float(np.mean(ma_l)), float(np.mean(md_l)), float(np.mean(fd_l)))

    lines.append(f"\n[{fam.upper()}] (cells={len(cell_obs)}, arms={sorted({k[0] for k in cell_obs})})")
    lines.append(f"  {'Criterion':28s} | {'Pool All497':15s} | {'Pool Disj372':15s} | {'Ctr Disj372':15s} | {'No-MSM Top-2 Bands'}")
    for mk, lbl in METRICS:
        xs, y_all, y_disj, arms_l = [], [], [], []
        for (ak, b), (ma, md, fd) in sorted(cell_obs.items()):
            if (mk, ak, b) in score_mean:
                xs.append(score_mean[(mk, ak, b)])
                y_all.append(ma); y_disj.append(md); arms_l.append(ak)
        if len(xs) < 4:
            continue
        ra, pa = stats.spearmanr(xs, y_all)
        rd, pd_ = stats.spearmanr(xs, y_disj)
        rc, pc = stats.spearmanr(_center(xs, arms_l), _center(y_disj, arms_l))
        no_ranks = sorted(
            [(score_mean[(mk, "no", b)], b) for b in bands if (mk, "no", b) in score_mean],
            reverse=True,
        )
        top2 = ", ".join(f"{b}({v:+.3f})" for v, b in no_ranks[:2])
        lines.append(f"  {lbl:28s} | {ra:+.4f} ({pa:.4f}) | {rd:+.4f} ({pd_:.4f}) | {rc:+.4f} ({pc:.4f}) | {top2}")

    # Print per-band No-MSM profile for Raw Euclidean vs Diag IT-Fisher
    lines.append(f"  No-MSM band values ({fam}):")
    lines.append(f"    {'Band':6s} | {'Diag IT-F (cent)':>16s} | {'Raw Euclidean':>14s} | {'OOD-Whitened':>13s} | {'Matched Disj372':>15s}")
    for b in bands:
        c1 = score_mean.get(("diag_it_fisher_centroid_cos_omega_aff", "no", b), float("nan"))
        c2 = score_mean.get(("raw_eucl_centroid_cos_omega_aff", "no", b), float("nan"))
        c3 = score_mean.get(("ood_wh_centroid_cos_omega_aff", "no", b), float("nan"))
        ob = cell_obs.get(("no", b), (float("nan"), float("nan"), float("nan")))[1]
        lines.append(f"    {b:6s} | {c1:+16.4f} | {c2:+14.4f} | {c3:+13.4f} | {ob:+15.4f}")

out_txt = "\n".join(lines) + "\n"
Path("results_batch2/a8_unwhitened_ablation.txt").write_text(out_txt, encoding="utf-8")
print(out_txt)
