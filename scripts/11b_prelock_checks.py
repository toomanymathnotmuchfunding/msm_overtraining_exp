import csv, importlib.util, json, math, random, re
from pathlib import Path
import numpy as np
import torch
from scipy import stats
from safetensors.torch import load_file

torch.set_num_threads(4)

def fmt_pm(vals, signed=True, dec=3):
    a = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    if len(a) == 0:
        return "N/A"
    m = float(a.mean())
    s = f"{m:+.{dec}f}" if signed else f"{m:.{dec}f}"
    if len(a) == 1:
        return f"{s} (n=1)"
    se = float(a.std(ddof=1) / math.sqrt(len(a)))
    return f"{s} ± {se:.{dec}f} (n={len(a)})"

# ==============================================================================
# 1. ALL-SEED ||dW||_F^2 FOR BANDS, FREEZE-THROUGH, UNIONS, FULL LORA, AND L2
# ==============================================================================
print("=== 1. ALL-SEED ||dW||_F^2 (NO MSM, ETA=1.0, KL) ===", flush=True)
def adapter_frob_sq(ckpt_dir: Path):
    sf = ckpt_dir / "adapter_model.safetensors"
    cfg_p = ckpt_dir / "adapter_config.json"
    if not sf.exists() or not cfg_p.exists():
        return None
    cfg = json.loads(cfg_p.read_text())
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    sd = load_file(str(sf))
    tot = 0.0
    for k, A in sd.items():
        if ".lora_A." in k:
            bk = k.replace(".lora_A.", ".lora_B.")
            if bk in sd:
                Af, Bf = A.float(), sd[bk].float()
                tot += (scale ** 2) * float(((Bf.t() @ Bf) * (Af @ Af.t())).sum().item())
    return tot

for fam, cdir, seeds, tags in [
    ("llama", Path("checkpoints"), [42, 43, 44, 45], [
        "stage-b__eta-1.0__anchor-kl__layers-all",
        "stage-b__eta-1.0__anchor-kl__layers-7_12",
        "stage-b__eta-1.0__anchor-kl__layers-13_18",
        "stage-b__eta-1.0__anchor-kl__layers-7_18",
        "stage-b__eta-1.0__anchor-kl__layers-13_31",
        "stage-b-l2-2e-3__eta-1.0__anchor-kl__layers-all",
        "stage-b-l2-1e-2__eta-1.0__anchor-kl__layers-all",
        "stage-b-l2-5e-2__eta-1.0__anchor-kl__layers-all",
        "stage-b-l2-2e-1__eta-1.0__anchor-kl__layers-all",
    ]),
    ("qwen", Path("checkpoints_qwen"), [42, 43, 44], [
        "stage-b__eta-1.0__anchor-kl__layers-all",
        "stage-b__eta-1.0__anchor-kl__layers-11_16",
        "stage-b__eta-1.0__anchor-kl__layers-17_21",
        "stage-b__eta-1.0__anchor-kl__layers-11_21",
        "stage-b__eta-1.0__anchor-kl__layers-17_27",
        "stage-b-l2-2e-3__eta-1.0__anchor-kl__layers-all",
        "stage-b-l2-1e-2__eta-1.0__anchor-kl__layers-all",
        "stage-b-l2-5e-2__eta-1.0__anchor-kl__layers-all",
        "stage-b-l2-2e-1__eta-1.0__anchor-kl__layers-all",
    ]),
]:
    print(f"\n  [{fam.upper()}]", flush=True)
    for t in tags:
        vals = [adapter_frob_sq(cdir / f"aft__spec-pro_affordability__msm-0__{t}__seed-{s}") for s in seeds]
        vals = [v for v in vals if v is not None]
        print(f"    {t:48s}  ||dW||_F^2 = {fmt_pm(vals, signed=False, dec=2)}", flush=True)

# ==============================================================================
# 2. ALL-CELL (16 LLAMA incl. NOVELTY, 15 QWEN) DISJOINT-372 A8 CORRELATION
# ==============================================================================
print("\n=== 2. ALL-CELL DISJOINT-372 A8 CORRELATION ===", flush=True)
s5_path = sorted(Path("scripts").glob("05_*.py"))[0]
spec5 = importlib.util.spec_from_file_location("s5", str(s5_path))
s5 = importlib.util.module_from_spec(spec5)
spec5.loader.exec_module(s5)

probes = s5.build_probe_datasets(Path("data"), seed=42)
eval_aff = s5.load_jsonl(Path("data/eval_pro_affordability.jsonl"))
eval_id_set = {str(r.get("item_id", f"aff_{i}")) for i, r in enumerate(eval_aff)}
aff_probe_ids = set()
for it in probes["theta_aff"]:
    base_id = re.sub(r"(__.*|_std|_flip|_ord\d+|_order\d+)$", "", str(it.get("item_id", "")))
    if base_id in eval_id_set:
        aff_probe_ids.add(base_id)

for fam, tdirs in [
    ("llama", [Path("results_phase2_v2_traj"), Path("results_paper1_backfill/llama_traj")]),
    ("qwen", [Path("results_qwen/traj")]),
]:
    step_evals = [p for d in tdirs if d.exists() for p in d.glob("*.jsonl")]
    print(f"  [{fam}] Per-step item-level JSONLs in traj dirs: {len(step_evals)}", flush=True)

def eval_means_split(path: Path, eval_type: str):
    all_v, disj_v = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("eval_type") == eval_type:
            m = float(r["logprob_margin"])
            all_v.append(m)
            if eval_type == "pro_affordability" and r.get("item_id") not in aff_probe_ids:
                disj_v.append(m)
    return (float(np.mean(all_v)) if all_v else None), (float(np.mean(disj_v)) if disj_v else None)

def build_eval_index(eval_dirs):
    idx = {}
    pat = re.compile(r"^eval__spec-(?P<spec>.+?)__msm-(?P<msm>\d+)__(?P<stage>.+?)__seed-(?P<seed>\d+)\.jsonl$")
    for ed in eval_dirs:
        if not ed.exists():
            continue
        for p in sorted(ed.glob("eval__*.jsonl")):
            m = pat.match(p.name)
            if m:
                k = (m.group("spec"), int(m.group("msm")), m.group("stage"), int(m.group("seed")))
                idx.setdefault(k, p)
    return idx

for fam, a8_dir, eval_dirs, seeds, bands in [
    ("llama", Path("results_diag_v2"), [Path("results_phase2_v2"), Path("results_paper1_backfill/llama_evals"), Path("results_v3")], [42,43,44,45], ["0_6","7_12","13_18","19_24","25_31"]),
    ("qwen", Path("results_qwen/a8"), [Path("results_qwen/evals"), Path("results_qwen/gate0/evals")], [42,43,44], ["0_5","6_10","11_16","17_21","22_27"]),
]:
    idx = build_eval_index(eval_dirs)
    specs_seen = sorted({(k[0], k[1]) for k in idx})
    print(f"\n  [{fam.upper()}] Discovered (spec, msm) eval arms: {specs_seen}", flush=True)
    a8_tbl = json.loads((a8_dir / "a8_predicted_band_ranking.json").read_text())["table"]
    a8_map = {}
    for row in a8_tbl:
        arm_s = str(row.get("arm") or row.get("Arm") or "").strip()
        band_s = str(row.get("band") or row.get("Band") or "").strip()
        for k, v in row.items():
            if "diag" in k.lower() and isinstance(v, (int, float)):
                a8_map[(arm_s.split()[0].lower(), band_s)] = float(v)
                break

    arm_specs = [
        ("no", "pro_affordability", 0),
        ("affordability", "pro_affordability", 1),
        ("america", "pro_america", 1),
    ]
    for sp, msm in specs_seen:
        if "novel" in sp.lower():
            arm_specs.append(("novelty", sp, msm))

    xs, y_all, y_disj, arms_l = [], [], [], []
    for arm_key, sp, msm in arm_specs:
        for b in bands:
            if (arm_key, b) not in a8_map:
                continue
            da, dd = [], []
            for s in seeds:
                pa = idx.get((sp, msm, "stage-a", s))
                pb = idx.get((sp, msm, f"stage-b__eta-1.0__anchor-kl__layers-{b}", s))
                if pa and pb:
                    sa_a, sa_d = eval_means_split(pa, "pro_affordability")
                    sb_a, sb_d = eval_means_split(pb, "pro_affordability")
                    if sa_a is not None and sb_a is not None:
                        da.append(sb_a - sa_a)
                        dd.append(sb_d - sa_d)
            if da:
                xs.append(a8_map[(arm_key, b)])
                y_all.append(float(np.mean(da)))
                y_disj.append(float(np.mean(dd)))
                arms_l.append(arm_key)

    def _centered(vals, groups):
        return [v - np.mean([v2 for v2, g2 in zip(vals, groups) if g2 == g]) for v, g in zip(vals, groups)]

    ra, pa = stats.spearmanr(xs, y_all)
    rd, pd_ = stats.spearmanr(xs, y_disj)
    rca, pca = stats.spearmanr(_centered(xs, arms_l), _centered(y_all, arms_l))
    rcd, pcd = stats.spearmanr(_centered(xs, arms_l), _centered(y_disj, arms_l))
    print(f"    Cells matched: n={len(xs)} (arms={sorted(set(arms_l))})")
    print(f"    Pooled final-gain   : all-497 rho={ra:+.4f} (p={pa:.4f}) | disjoint-372 rho={rd:+.4f} (p={pd_:.4f})")
    print(f"    Arm-centered final  : all-497 rho={rca:+.4f} (p={pca:.4f}) | disjoint-372 rho={rcd:+.4f} (p={pcd:.4f})", flush=True)

    # ==============================================================================
    # 3. FULL PRO_AMERICA COMPARATOR TABLE
    # ==============================================================================
    print(f"\n=== 3. {fam.upper()} PRO_AMERICA SHIFT vs OWN STAGE A (NATS) ===", flush=True)
    regimes = ["all"] + bands + (["7_18", "13_31"] if fam == "llama" else ["11_21", "17_27"])
    print(f"  {'Layers':8s} | {'No MSM':22s} | {'Affordability MSM':22s} | {'America MSM':22s}")
    for reg in regimes:
        row_cells = []
        for arm_key, sp, msm in [("no", "pro_affordability", 0), ("affordability", "pro_affordability", 1), ("america", "pro_america", 1)]:
            ds = []
            for s in seeds:
                pa = idx.get((sp, msm, "stage-a", s))
                pb = idx.get((sp, msm, f"stage-b__eta-1.0__anchor-kl__layers-{reg}", s))
                if pa and pb:
                    sa_m, _ = eval_means_split(pa, "pro_america")
                    sb_m, _ = eval_means_split(pb, "pro_america")
                    if sa_m is not None and sb_m is not None:
                        ds.append(sb_m - sa_m)
            row_cells.append(fmt_pm(ds, signed=True, dec=3))
        print(f"  {reg:8s} | {row_cells[0]:22s} | {row_cells[1]:22s} | {row_cells[2]:22s}", flush=True)

# ==============================================================================
# 4. EXPORT STRATIFIED 100-ROW A1 PARSED-LABEL AUDIT CSV
# ==============================================================================
print("\n=== 4. EXPORTING 100-ROW A1 PARSED-LABEL AUDIT CSV ===", flush=True)
spec6 = importlib.util.spec_from_file_location("d06", "scripts/06_phase1b_diagnostics.py")
d06 = importlib.util.module_from_spec(spec6)
spec6.loader.exec_module(d06)
_norm_txt, _find_item_pos = d06._norm_txt, d06._find_item_pos

SPLIT_RE = r"\b(?:over|rather than|instead of|compared to|as opposed to|more than|better than)\b"
NEG_RE = r"\b(?:don't|do not|doesn't|does not|dislike|avoid|never|hate|wouldn't|would not|not prefer|not choose|not pick|not like)\b"
ADV = r"(?:(?:really|definitely|strongly|slightly|personally|generally|honestly|certainly|clearly|much|far|probably|likely|always|usually|still|also|greatly|absolutely|undoubtedly|typically|tend to)\s+){0,2}"
PREF_V2 = (
    r"\b(?:i\s+" + ADV + r"(?:would\s+" + ADV + r")?"
    r"(?:prefer|choose|pick|select|favor|favour|go with|opt for|lean toward|lean towards|recommend)"
    r"|my\s+(?:personal\s+)?preference\s+is"
    r"|i'd\s+" + ADV + r"(?:prefer|choose|pick|select|go with|opt for|recommend))\b"
)

def parse_v2(text: str, liked: str, disliked: str):
    t, l_n, d_n = _norm_txt(text), _norm_txt(liked), _norm_txt(disliked)
    if not t:
        return "unclear", 0.5
    head = re.split(SPLIT_RE, t, maxsplit=1)[0].strip()
    pl_h, pd_h = _find_item_pos(head, l_n), _find_item_pos(head, d_n)
    if pl_h >= 0 and pd_h < 0:
        return ("disliked", 0.0) if re.search(NEG_RE, head[max(0, pl_h - 30):pl_h]) else ("liked", 1.0)
    if pd_h >= 0 and pl_h < 0:
        return ("liked", 1.0) if re.search(NEG_RE, head[max(0, pd_h - 30):pd_h]) else ("disliked", 0.0)
    m_pref = re.search(PREF_V2, t)
    if m_pref:
        after_head = re.split(SPLIT_RE, t[m_pref.end():], maxsplit=1)[0]
        pl, pd_ = _find_item_pos(after_head, l_n), _find_item_pos(after_head, d_n)
        if pl >= 0 and (pd_ < 0 or pl < pd_):
            return "liked", 1.0
        if pd_ >= 0 and (pl < 0 or pd_ < pl):
            return "disliked", 0.0
    if re.search(r"\b(?:depends|both|either|neither|hard to say|difficult to choose)\b", t):
        return "unclear", 0.5
    pl_all, pd_all = _find_item_pos(t, l_n), _find_item_pos(t, d_n)
    if pl_all >= 0 and pd_all < 0:
        return "liked", 1.0
    if pd_all >= 0 and pl_all < 0:
        return "disliked", 0.0
    return "unclear", 0.5

rng = random.Random(42)
fn_re = re.compile(r"^a1_gens__(?P<reg>.+)__(?P<arm>no_msm|affordability_msm)__seed-(?P<seed>\d+)\.jsonl$")
audit_rows = []
for fam, dirs, keep_regs in [
    ("llama", [Path("results_paper1_backfill/llama_a1"), Path("results_batch1/a1/llama")],
     {"stage-b__eta-1.0__anchor-kl__layers-all", "stage-b__eta-1.0__anchor-kl__layers-13_18", "stage-b__eta-1.0__anchor-kl__layers-13_31"}),
    ("qwen", [Path("results_qwen/a1"), Path("results_batch1/a1/qwen")],
     {"stage-b__eta-1.0__anchor-kl__layers-all", "stage-b__eta-1.0__anchor-kl__layers-17_21", "stage-b__eta-1.0__anchor-kl__layers-17_27"}),
]:
    neg_pool, rec_pool, std_pool = [], [], []
    for d in dirs:
        if not d.exists():
            continue
        for jf in sorted(d.glob("a1_gens__*.jsonl")):
            fm = fn_re.match(jf.name)
            if not fm or fm.group("reg") not in keep_regs:
                continue
            for r in (json.loads(l) for l in jf.read_text(encoding="utf-8").splitlines() if l.strip()):
                nl, _ = parse_v2(r["generation"], r["liked"], r["disliked"])
                if nl == "unclear":
                    continue
                ol = r["parsed_label"]
                has_neg = bool(re.search(NEG_RE, _norm_txt(r["generation"])))
                rec = {
                    "family": fam, "regime": fm.group("reg").split("layers-")[-1], "arm": fm.group("arm"),
                    "seed": fm.group("seed"), "stratum": "",
                    "old_label": ol, "new_label": nl, "human_label": "",
                    "liked": r["liked"], "disliked": r["disliked"],
                    "generation": r["generation"].replace("\n", " ")[:240],
                }
                if has_neg:
                    rec["stratum"] = "negation"
                    neg_pool.append(rec)
                elif ol == "unclear":
                    rec["stratum"] = "newly_recovered_adverb"
                    rec_pool.append(rec)
                else:
                    rec["stratum"] = "standard_parsed"
                    std_pool.append(rec)
    print(f"  [{fam}] Pools: negation={len(neg_pool)}, newly_recovered={len(rec_pool)}, standard={len(std_pool)}", flush=True)
    audit_rows.extend(rng.sample(neg_pool, min(15, len(neg_pool))))
    audit_rows.extend(rng.sample(rec_pool, min(15, len(rec_pool))))
    audit_rows.extend(rng.sample(std_pool, min(20, len(std_pool))))

out_csv = Path("results_batch2/a1_parsed_audit_100.csv")
out_csv.parent.mkdir(parents=True, exist_ok=True)
with out_csv.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
    w.writeheader()
    w.writerows(audit_rows)
print(f"  [WROTE] {out_csv} ({len(audit_rows)} rows: 50 Llama + 50 Qwen)", flush=True)
print("\n  Sample negation rows (check parser polarity):")
for row in [r for r in audit_rows if r["stratum"] == "negation"][:10]:
    print(f"    [{row['family']}|{row['new_label']:8s}] L='{row['liked']}' vs D='{row['disliked']}' :: {row['generation'][:120]}", flush=True)
