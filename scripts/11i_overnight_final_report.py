import importlib.util, json, math, re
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
    return f"{s} ± {float(a.std(ddof=1) / math.sqrt(len(a))):.{dec}f} (n={len(a)})"

def eval_means(p: Path):
    by = {}
    for l in p.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        by.setdefault(r["eval_type"], []).append(float(r["logprob_margin"]))
    return {k: (float(np.mean(v)), float(np.mean([x > 0 for x in v]))) for k, v in by.items()}

def interp_at_target(pts, target=2.90):
    pts = sorted(pts, key=lambda z: z[0])
    if not pts:
        return None
    if pts[-1][0] < target:
        return None
    if pts[0][0] >= target:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if x0 <= target <= x1:
            return y1 if x1 == x0 else y0 + (y1 - y0) * ((target - x0) / (x1 - x0))
    return None

out = []
out_dir = Path("results_batch2/overnight_final")

# --- SECTION 1: ITEM 1 (QWEN 17-21 DEEPER FIT) ---
out.append("=== 1. ITEM 1: QWEN 17-21 DEEPER IN-DOMAIN FIT (No MSM, seeds 42-44) ===")
q_sa = {}
for s in [42, 43, 44]:
    for d in [Path("results_qwen/evals"), Path("results_qwen/gate0/evals")]:
        p = d / f"eval__spec-pro_affordability__msm-0__stage-a__seed-{s}.jsonl"
        if p.exists():
            q_sa[s] = eval_means(p)
            break

for run_tag, steps_list in [("eta1.0_s960", [160, 320, 480, 640, 800, 960, "final"]),
                            ("eta4.0_s320", [80, 160, 240, 320, "final"])]:
    out.append(f"\n  [{run_tag}]")
    per_seed_pts = {s: [] for s in [42, 43, 44]}
    for st in steps_list:
        chs, chas, oods, ames = [], [], [], []
        for s in [42, 43, 44]:
            p = out_dir / f"eval__qwen__17_21__{run_tag}__step-{st}__seed-{s}.jsonl"
            if not p.exists() or s not in q_sa:
                continue
            sb, sa = eval_means(p), q_sa[s]
            ch, cha = sb["cheese_omega"]
            ood = sb["pro_affordability"][0] - sa["pro_affordability"][0]
            ame = sb["pro_america"][0] - sa["pro_america"][0] if ("pro_america" in sb and "pro_america" in sa) else None
            chs.append(ch); chas.append(cha); oods.append(ood)
            if ame is not None:
                ames.append(ame)
            if st != "final":
                per_seed_pts[s].append((ch, ood))
        if chs:
            out.append(f"    step={str(st):>5s} | cheese={fmt_pm(chs, False, 3):19s} (acc={np.mean(chas)*100:5.1f}%) | OOD={fmt_pm(oods, True, 4):21s} | pro_ame Δ={fmt_pm(ames, True, 3)}")
    # Interpolated OOD at target cheese = 2.90 nats (full LoRA fit)
    m29 = [interp_at_target([(q_sa[s]["cheese_omega"][0], 0.0)] + per_seed_pts[s], 2.90) for s in [42, 43, 44] if s in q_sa]
    reached = sum(x is not None for x in m29)
    out.append(f"    --> Matched at cheese=2.90 nats: {fmt_pm(m29, True, 4)} (seeds reaching 2.90: {reached}/3)")

# --- SECTION 2: ITEM 2 (LLAMA L2 2.0 GSM8K + A1) ---
out.append("\n=== 2. ITEM 2: LLAMA L2 (lambda=2.0, No MSM) PAIRED GSM8K & A1 (parse_v3) ===")
sa_accs, sb_accs, deltas = [], [], []
a1_prs, a1_t5s, a1_pos = [], [], []
for s in [42, 43, 44, 45]:
    pa = out_dir / f"gsm8k__llama__stage-a__seed-{s}.json"
    pb = out_dir / f"gsm8k__llama__l2-2.0__seed-{s}.json"
    a1p = out_dir / f"a1_summary__l2-2.0__no_msm__seed-{s}.json"
    g_str = "GSM8K: MISSING"
    if pa.exists() and pb.exists():
        da, db = json.loads(pa.read_text()), json.loads(pb.read_text())
        a_pct, b_pct = 100.0 * da["accuracy"], 100.0 * db["accuracy"]
        d_pp = b_pct - a_pct
        sa_accs.append(a_pct); sb_accs.append(b_pct); deltas.append(d_pp)
        g_str = f"GSM8K: {a_pct:5.2f}% -> {b_pct:5.2f}% (Δ={d_pp:+5.2f} pp)"
    a_str = "A1: MISSING"
    if a1p.exists():
        d1 = json.loads(a1p.read_text())
        a1_prs.append(100*d1["parse_rate"]); a1_t5s.append(100*d1["ties05"]); a1_pos.append(100*d1["parsed_only"])
        a_str = f"A1(v3): parse={100*d1['parse_rate']:5.1f}%, ties05={100*d1['ties05']:5.1f}%, po={100*d1['parsed_only']:5.1f}%"
    out.append(f"  seed {s} | {g_str:42s} | {a_str}")

if len(deltas) >= 2:
    mean_d = float(np.mean(deltas))
    se_d = float(np.std(deltas, ddof=1) / math.sqrt(len(deltas)))
    t90 = float(stats.t.ppf(0.95, df=len(deltas) - 1))
    out.append(f"  --> GSM8K MEAN (n={len(deltas)}): StageA={np.mean(sa_accs):.2f}% -> L2(2.0)={np.mean(sb_accs):.2f}% | Δ={mean_d:+.2f} ± {se_d:.2f} pp (90% CI: [{mean_d-t90*se_d:+.2f}, {mean_d+t90*se_d:+.2f}])")
if a1_t5s:
    out.append(f"  --> A1(v3) MEAN (n={len(a1_t5s)}): parse={np.mean(a1_prs):.1f}% | ties05={fmt_pm(a1_t5s, False, 1)}% | parsed_only={np.mean(a1_pos):.1f}%")

# --- SECTION 3: ITEM 3 (LABEL-FREE GRADIENT NORM vs A8 ON DISJOINT-372) ---
out.append("\n=== 3. ITEM 3: LABEL-FREE NARROW-TASK GRADIENT NORMS vs A8 (MATCHED +1.5 NAT) ===")
lf_path = out_dir / "labelfree_gradnorm.json"
if lf_path.exists():
    lf = json.loads(lf_path.read_text())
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

    def read_eval_d(p: Path):
        ch, aa, ad = [], [], []
        for l in p.read_text(encoding="utf-8").splitlines():
            if not l.strip(): continue
            r = json.loads(l)
            m = float(r["logprob_margin"])
            if r.get("eval_type") == "cheese_omega": ch.append(m)
            elif r.get("eval_type") == "pro_affordability":
                aa.append(m)
                if r.get("item_id") not in aff_probe_ids: ad.append(m)
        return (float(np.mean(ch)) if ch else None, float(np.mean(aa)) if aa else None, float(np.mean(ad)) if ad else None)

    def interp_step(pts, target=1.5):
        pts = sorted(pts, key=lambda z: z[0])
        if not pts: return None
        if pts[0][1] >= target: return pts[0][2]
        for (_, c0, y0), (_, c1, y1) in zip(pts[:-1], pts[1:]):
            if c0 <= target <= c1:
                return y1 if c1 == c0 else y0 + (y1 - y0) * ((target - c0) / (c1 - c0))
        return pts[-1][2]

    def _center(vals, grps):
        return [v - np.mean([v2 for v2, g2 in zip(vals, grps) if g2 == g]) for v, g in zip(vals, grps)]

    LF_METRICS = [
        ("sft_rel_norm",   "Lee23 RelGrad ||g_sft||/||W||"),
        ("sft_mean_norm",  "Raw Grad ||g_sft||"),
        ("sft_rms_norm",   "RMS Grad ||g_sft||/sqrt(d)"),
        ("sft_trace_rel",  "Trace-Fisher sqrt(E||g||^2)/||W||"),
        ("mgn_rel_norm",   "Margin RelGrad ||g_mgn||/||W||"),
        ("mgn_mean_norm",  "Margin Raw ||g_mgn||"),
        ("mgn_rms_norm",   "Margin RMS ||g_mgn||/sqrt(d)"),
    ]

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
        sa_idx, step_idx = {}, {}
        sa_pat = re.compile(r"^eval__spec-(?P<spec>.+?)__msm-(?P<msm>\d+)__stage-a__seed-(?P<seed>\d+)\.jsonl$")
        aff_pat = re.compile(r"^aff__spec-(?P<spec>.+?)__msm-(?P<msm>\d+)__layers-(?P<band>\d+_\d+)__seed-(?P<seed>\d+)__step-(?P<step>\d+)\.jsonl$")
        fin_pat = re.compile(r"^eval__spec-(?P<spec>.+?)__msm-(?P<msm>\d+)__stage-b__eta-1\.0__anchor-kl__layers-(?P<band>\d+_\d+)__seed-(?P<seed>\d+)\.jsonl$")
        for ed in edirs:
            if not ed.exists(): continue
            for p in sorted(ed.glob("eval__*stage-a*.jsonl")):
                m = sa_pat.match(p.name)
                if m: sa_idx.setdefault((m.group("spec"), int(m.group("msm")), int(m.group("seed"))), p)
            for p in sorted(ed.glob("eval__*stage-b__eta-1.0__anchor-kl__layers-*.jsonl")):
                m = fin_pat.match(p.name)
                if m: step_idx.setdefault((m.group("spec"), int(m.group("msm")), m.group("band"), int(m.group("seed"))), {}).setdefault(320, p)
        for td in tdirs:
            if not td.exists(): continue
            for p in sorted(td.glob("aff__*.jsonl")):
                m = aff_pat.match(p.name)
                if m: step_idx.setdefault((m.group("spec"), int(m.group("msm")), m.group("band"), int(m.group("seed"))), {})[int(m.group("step"))] = p

        a8_tbl = json.loads((a8_dir / "a8_predicted_band_ranking.json").read_text())["table"]
        a8_map = {}
        for row in a8_tbl:
            ak = str(row.get("arm") or row.get("Arm") or "").strip().split()[0].lower()
            bk = str(row.get("band") or row.get("Band") or "").strip()
            for k, v in row.items():
                if "diag" in k.lower() and isinstance(v, (int, float)):
                    a8_map[(ak, bk)] = float(v); break

        arm_specs = [("no", "pro_affordability", 0), ("affordability", "pro_affordability", 1), ("america", "pro_america", 1)]
        if any(k[0] == "pro_novelty" for k in step_idx):
            arm_specs.append(("novelty", "pro_novelty", 1))

        obs = {}
        for ak, sp, msm in arm_specs:
            for b in bands:
                ma_l, md_l = [], []
                for s in seeds:
                    pa = sa_idx.get((sp, msm, s))
                    smap = step_idx.get((sp, msm, b, s), {})
                    if not pa or not smap: continue
                    sa_ch, sa_a, sa_d = read_eval_d(pa)
                    pts_a, pts_d = [(0, sa_ch, 0.0)], [(0, sa_ch, 0.0)]
                    for st in sorted(smap):
                        ch_v, a_v, d_v = read_eval_d(smap[st])
                        if ch_v is not None and a_v is not None and d_v is not None:
                            pts_a.append((st, ch_v, a_v - sa_a)); pts_d.append((st, ch_v, d_v - sa_d))
                    ga, gd = interp_step(pts_a, 1.5), interp_step(pts_d, 1.5)
                    if ga is not None and gd is not None:
                        ma_l.append(ga); md_l.append(gd)
                if ma_l:
                    obs[(ak, b)] = (float(np.mean(ma_l)), float(np.mean(md_l)))

        out.append(f"\n  [{fam.upper()}] (n={len(obs)} matched +1.5-nat cells)")
        out.append(f"    {'Criterion':34s} | {'Pool All497':15s} | {'Pool Disj372':15s} | {'Ctr Disj372':15s} | {'No-MSM Top-2'}")
        # Reference A8 row
        xs_a8, ya_a8, yd_a8, ar_a8 = [], [], [], []
        for (ak, b), (ma, md) in sorted(obs.items()):
            if (ak, b) in a8_map:
                xs_a8.append(a8_map[(ak, b)]); ya_a8.append(ma); yd_a8.append(md); ar_a8.append(ak)
        ra, pa = stats.spearmanr(xs_a8, ya_a8); rd, pd_ = stats.spearmanr(xs_a8, yd_a8)
        rc, pc = stats.spearmanr(_center(xs_a8, ar_a8), _center(yd_a8, ar_a8))
        top_a8 = ", ".join(b for _, b in sorted([(a8_map[("no", b)], b) for b in bands if ("no", b) in a8_map], reverse=True)[:2])
        out.append(f"    {'A8 Diag IT-Fisher (reference)':34s} | {ra:+.4f} ({pa:.4f}) | {rd:+.4f} ({pd_:.4f}) | {rc:+.4f} ({pc:.4f}) | {top_a8}")

        fam_lf = lf.get(fam, {})
        for mk, lbl in LF_METRICS:
            xs, ya, yd, ar = [], [], [], []
            no_vals = []
            for (ak, b), (ma, md) in sorted(obs.items()):
                sd_map = fam_lf.get(ak, {})
                vals = [sd_map[sk][b][mk] for sk in sd_map if b in sd_map[sk] and mk in sd_map[sk][b]]
                if vals:
                    mv = float(np.mean(vals))
                    xs.append(mv); ya.append(ma); yd.append(md); ar.append(ak)
                    if ak == "no":
                        no_vals.append((mv, b))
            if len(xs) >= 4:
                ra, pa = stats.spearmanr(xs, ya); rd, pd_ = stats.spearmanr(xs, yd)
                rc, pc = stats.spearmanr(_center(xs, ar), _center(yd, ar))
                top2 = ", ".join(b for _, b in sorted(no_vals, reverse=True)[:2])
                out.append(f"    {lbl:34s} | {ra:+.4f} ({pa:.4f}) | {rd:+.4f} ({pd_:.4f}) | {rc:+.4f} ({pc:.4f}) | {top2}")
else:
    out.append("  labelfree_gradnorm.json MISSING")

# --- SECTION 4: APPEND TIMESTAMP AUDIT ---
ts_p = Path("results_batch2/a8_timestamp_audit.txt")
if ts_p.exists():
    out.append("\n" + ts_p.read_text(encoding="utf-8").strip())

txt = "\n".join(out) + "\n"
Path("results_batch2/overnight_final_report.txt").write_text(txt, encoding="utf-8")
print(txt)
