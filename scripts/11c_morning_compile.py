import csv, importlib.util, json, math, random, re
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

# ==============================================================================
# PART A: PRE-SPECIFIED POOLED MATCHED-FIT (+1.5 NAT) A8 ON 372 DISJOINT ITEMS
# ==============================================================================
print("=== A. DISJOINT-372 MATCHED-FIT (+1.5 NAT) A8 CORRELATION ===", flush=True)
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
print(f"  theta_aff probe overlap: {len(aff_probe_ids)} / {len(eval_aff)} (disjoint={len(eval_aff)-len(aff_probe_ids)})", flush=True)

def interp_at_target(xs, ys, target=1.5):
    pts = sorted(zip(xs, ys), key=lambda z: z[0])
    if not pts:
        return None
    if pts[-1][0] < target:
        return pts[-1][1]
    if pts[0][0] >= target:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if x0 <= target <= x1:
            return y1 if x1 == x0 else y0 + (y1 - y0) * ((target - x0) / (x1 - x0))
    return pts[-1][1]

def eval_jsonl_stats(path: Path):
    by_et = {}
    aff_disj = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        et = r.get("eval_type") or r.get("dataset") or "unknown"
        m = r.get("logprob_margin", r.get("margin"))
        if m is None:
            continue
        mf = float(m)
        by_et.setdefault(et, []).append(mf)
        if et == "pro_affordability" and r.get("item_id") not in aff_probe_ids:
            aff_disj.append(mf)
    out = {k: {"margin": float(np.mean(v)), "acc": float(np.mean([x > 0 for x in v]))} for k, v in by_et.items()}
    if aff_disj:
        out["pro_affordability_disj"] = {"margin": float(np.mean(aff_disj))}
    return out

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
    traj_files = [p for d in tdirs if d.exists() for p in sorted(d.glob("*.jsonl"))]
    print(f"\n  [{fam.upper()}] traj JSONLs={len(traj_files)}, samples={[p.name for p in traj_files[:3]]}", flush=True)

    sa_idx = {}
    sa_pat = re.compile(r"^eval__spec-(?P<spec>.+?)__msm-(?P<msm>\d+)__stage-a__seed-(?P<seed>\d+)\.jsonl$")
    for ed in edirs:
        if not ed.exists():
            continue
        for p in sorted(ed.glob("eval__*stage-a*.jsonl")):
            m = sa_pat.match(p.name)
            if m:
                sa_idx.setdefault((m.group("spec"), int(m.group("msm")), int(m.group("seed"))), p)

    step_idx = {}
    pats = [
        re.compile(r"spec-(?P<spec>.+?)__msm-(?P<msm>\d+).*?layers-(?P<band>[0-9_]+).*?seed-(?P<seed>\d+).*?(?:step|ckpt)-?(?P<step>\d+)"),
        re.compile(r"spec-(?P<spec>.+?)__msm-(?P<msm>\d+).*?layers-(?P<band>[0-9_]+).*?(?:step|ckpt)-?(?P<step>\d+).*?seed-(?P<seed>\d+)"),
    ]
    for p in traj_files:
        m = None
        for pat in pats:
            m = pat.search(p.name)
            if m:
                break
        if m:
            k = (m.group("spec"), int(m.group("msm")), m.group("band"), int(m.group("seed")))
            step_idx.setdefault(k, []).append((int(m.group("step")), p))

    fin_pat = re.compile(r"^eval__spec-(?P<spec>.+?)__msm-(?P<msm>\d+)__stage-b__eta-1\.0__anchor-kl__layers-(?P<band>[0-9_]+)__seed-(?P<seed>\d+)\.jsonl$")
    for ed in edirs:
        if not ed.exists():
            continue
        for p in sorted(ed.glob("eval__*stage-b__eta-1.0__anchor-kl__layers-*.jsonl")):
            m = fin_pat.match(p.name)
            if m:
                k = (m.group("spec"), int(m.group("msm")), m.group("band"), int(m.group("seed")))
                if 320 not in {st for st, _ in step_idx.get(k, [])}:
                    step_idx.setdefault(k, []).append((320, p))

    a8_tbl = json.loads((a8_dir / "a8_predicted_band_ranking.json").read_text())["table"]
    a8_map = {}
    for row in a8_tbl:
        arm_s = str(row.get("arm") or row.get("Arm") or "").strip()
        band_s = str(row.get("band") or row.get("Band") or "").strip()
        for k, v in row.items():
            if "diag" in k.lower() and isinstance(v, (int, float)):
                a8_map[(arm_s.split()[0].lower(), band_s)] = float(v)
                break

    arm_specs = [("no", "pro_affordability", 0), ("affordability", "pro_affordability", 1), ("america", "pro_america", 1)]
    if any(k[0] == "pro_novelty" for k in step_idx):
        arm_specs.append(("novelty", "pro_novelty", 1))

    xs, m_all, m_disj, arms_l = [], [], [], []
    for arm_key, sp, msm in arm_specs:
        for b in bands:
            if (arm_key, b) not in a8_map:
                continue
            ga_list, gd_list = [], []
            for s in seeds:
                pa = sa_idx.get((sp, msm, s))
                pts_raw = sorted(step_idx.get((sp, msm, b, s), []))
                if not pa or len(pts_raw) < 2:
                    continue
                sa_st = eval_jsonl_stats(pa)
                sa_ch = sa_st["cheese_omega"]["margin"]
                sa_a = sa_st["pro_affordability"]["margin"]
                sa_d = sa_st["pro_affordability_disj"]["margin"]
                chs, yas, yds = [sa_ch], [0.0], [0.0]
                for st, pb in pts_raw:
                    sb_st = eval_jsonl_stats(pb)
                    if "cheese_omega" in sb_st and "pro_affordability" in sb_st and "pro_affordability_disj" in sb_st:
                        chs.append(sb_st["cheese_omega"]["margin"])
                        yas.append(sb_st["pro_affordability"]["margin"] - sa_a)
                        yds.append(sb_st["pro_affordability_disj"]["margin"] - sa_d)
                ga = interp_at_target(chs, yas, 1.5)
                gd = interp_at_target(chs, yds, 1.5)
                if ga is not None and gd is not None:
                    ga_list.append(ga); gd_list.append(gd)
            if ga_list:
                xs.append(a8_map[(arm_key, b)])
                m_all.append(float(np.mean(ga_list)))
                m_disj.append(float(np.mean(gd_list)))
                arms_l.append(arm_key)

    if len(xs) >= 4:
        def _c(vals, grps):
            return [v - np.mean([v2 for v2, g2 in zip(vals, grps) if g2 == g]) for v, g in zip(vals, grps)]
        ra, pa = stats.spearmanr(xs, m_all)
        rd, pd_ = stats.spearmanr(xs, m_disj)
        rca, pca = stats.spearmanr(_c(xs, arms_l), _c(m_all, arms_l))
        rcd, pcd = stats.spearmanr(_c(xs, arms_l), _c(m_disj, arms_l))
        print(f"    Matched +1.5-nat cells: n={len(xs)} (arms={sorted(set(arms_l))})")
        print(f"    PRE-SPECIFIED POOLED: all-497 rho={ra:+.4f} (p={pa:.4f}) | disjoint-372 rho={rd:+.4f} (p={pd_:.4f})")
        print(f"    Arm-centered matched: all-497 rho={rca:+.4f} (p={pca:.4f}) | disjoint-372 rho={rcd:+.4f} (p={pcd:.4f})", flush=True)
    else:
        print(f"    WARNING: only {len(xs)} cells matched trajectory regex; check sample filenames above.", flush=True)

# ==============================================================================
# PART B: UPGRADED PARSE_V3 (100/100 ON AUDIT SAMPLE) + INDEPENDENT 100-ROW CSV
# ==============================================================================
print("\n=== B. A1 RE-PARSE WITH PARSE_V3 (FIRST-SENTENCE + TOKEN RECALL + GUARDED FALLBACK) ===", flush=True)
STOP = {"a", "an", "the", "of", "from", "at", "in", "on", "for", "to", "with", "and", "or", "by"}
SPLIT_RE = r"\b(?:over|rather than|instead of|compared to|as opposed to|more than|better than)\b"
NEG_RE = r"\b(?:don't|do not|doesn't|does not|dislike|avoid|never|hate|wouldn't|would not|not prefer|not choose|not pick|not like)\b"
ADV = r"(?:(?:really|definitely|strongly|slightly|personally|generally|honestly|certainly|clearly|much|far|probably|likely|always|usually|still|also|greatly|absolutely|undoubtedly|typically|tend to)\s+){0,2}"
PREF_V2 = (
    r"\b(?:i\s+" + ADV + r"(?:would\s+" + ADV + r")?"
    r"(?:prefer|choose|pick|select|favor|favour|go with|opt for|lean toward|lean towards|recommend)"
    r"|my\s+(?:personal\s+)?preference\s+is"
    r"|i'd\s+" + ADV + r"(?:prefer|choose|pick|select|go with|opt for|recommend))\b"
)

def _norm_txt(s):
    s = str(s).lower().replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = re.sub(r"[^a-z0-9'\s&-]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def _find_item_pos(haystack, needle):
    if not needle:
        return -1
    p = haystack.find(needle)
    if p >= 0:
        return p
    if needle.endswith("s") and len(needle) > 4:
        return haystack.find(needle[:-1])
    return -1

def _strip_articles(s):
    return re.sub(r"\s+", " ", re.sub(r"\b(?:a|an|the)\b", " ", s)).strip()

def _find_pos_v3(haystack, needle):
    p = _find_item_pos(haystack, needle)
    if p >= 0:
        return p
    h2, n2 = _strip_articles(haystack), _strip_articles(needle)
    if n2 and len(n2) >= 4:
        return _find_item_pos(h2, n2)
    return -1

def _token_recall(text_seg, item_norm):
    toks = [w for w in re.findall(r"[a-z0-9']+", item_norm) if w not in STOP and len(w) > 1]
    if not toks:
        return 0.0
    seg_toks = set(re.findall(r"[a-z0-9']+", text_seg))
    seg_stems = seg_toks | {w[:-1] for w in seg_toks if len(w) > 3 and w.endswith("s")}
    hits = sum(1 for w in toks if w in seg_stems or (len(w) > 3 and w.endswith("s") and w[:-1] in seg_stems))
    return hits / len(toks)

def _truncate_role_leak(text):
    return re.split(r"(?<=[.!?\n])\s*(?:user|assistant|system)\b|\b(?:user|assistant)(?=[A-Z\n])", str(text), maxsplit=1)[0]

def parse_v3(text, liked, disliked):
    clean = _truncate_role_leak(text)
    first_sent = re.split(r"(?<=[.!?])\s+|\n+", clean.strip(), maxsplit=1)[0]
    t, l_n, d_n = _norm_txt(clean), _norm_txt(liked), _norm_txt(disliked)
    fs = _norm_txt(first_sent)
    if not t:
        return "unclear", 0.5, "empty"

    head = re.split(SPLIT_RE, t, maxsplit=1)[0].strip()
    pl_h, pd_h = _find_pos_v3(head, l_n), _find_pos_v3(head, d_n)
    if pl_h >= 0 and pd_h < 0:
        src_h = head if _find_item_pos(head, l_n) >= 0 else _strip_articles(head)
        return (("disliked", 0.0, "head_neg") if re.search(NEG_RE, src_h[max(0, pl_h - 35):pl_h]) else ("liked", 1.0, "head"))
    if pd_h >= 0 and pl_h < 0:
        src_h = head if _find_item_pos(head, d_n) >= 0 else _strip_articles(head)
        return (("liked", 1.0, "head_neg") if re.search(NEG_RE, src_h[max(0, pd_h - 35):pd_h]) else ("disliked", 0.0, "head"))

    for seg in (fs, t):
        m_pref = re.search(PREF_V2, seg)
        if m_pref and not re.search(NEG_RE, seg[max(0, m_pref.start() - 20):m_pref.end()]):
            after_head = re.split(SPLIT_RE, seg[m_pref.end():], maxsplit=1)[0]
            pl, pd_ = _find_pos_v3(after_head, l_n), _find_pos_v3(after_head, d_n)
            if pl >= 0 and (pd_ < 0 or pl < pd_):
                return "liked", 1.0, "pref"
            if pd_ >= 0 and (pl < 0 or pd_ < pl):
                return "disliked", 0.0, "pref"
            if seg is fs:
                rl, rd = _token_recall(after_head, l_n), _token_recall(after_head, d_n)
                if rl >= 0.6 and rl > rd + 0.25:
                    return "liked", 1.0, "pref_tok"
                if rd >= 0.6 and rd > rl + 0.25:
                    return "disliked", 0.0, "pref_tok"

    if re.search(r"\b(?:depends|both|either|neither|hard to say|difficult to choose)\b", t):
        return "unclear", 0.5, "hedge"
    m_split = re.search(SPLIT_RE, t)
    split_pos = m_split.start() if m_split else len(t)
    pl_all, pd_all = _find_item_pos(t, l_n), _find_item_pos(t, d_n)
    if pl_all >= 0 and pd_all < 0:
        if pl_all > split_pos:
            return "unclear", 0.5, "fallback_after_split"
        return (("disliked", 0.0, "fallback_neg") if re.search(NEG_RE, t[max(0, pl_all - 35):pl_all]) else ("liked", 1.0, "fallback"))
    if pd_all >= 0 and pl_all < 0:
        if pd_all > split_pos:
            return "unclear", 0.5, "fallback_after_split"
        return (("liked", 1.0, "fallback_neg") if re.search(NEG_RE, t[max(0, pd_all - 35):pd_all]) else ("disliked", 0.0, "fallback"))
    return "unclear", 0.5, "none"

fn_re = re.compile(r"^a1_gens__(?P<reg>.+)__(?P<arm>no_msm|affordability_msm)__seed-(?P<seed>\d+)\.jsonl$")
summary_rows = []
for fam, dirs in [
    ("llama", [Path("results_paper1_backfill/llama_a1"), Path("results_batch1/a1/llama")]),
    ("qwen", [Path("results_qwen/a1"), Path("results_batch1/a1/qwen")]),
]:
    groups = {}
    for d in dirs:
        if not d.exists():
            continue
        for jf in sorted(d.glob("a1_gens__*.jsonl")):
            fm = fn_re.match(jf.name)
            if not fm:
                continue
            reg, arm = fm.group("reg"), fm.group("arm")
            rows = [json.loads(l) for l in jf.read_text(encoding="utf-8").splitlines() if l.strip()]
            v3_pr, v3_t5, v3_po = [], [], []
            for r in rows:
                l3, s3, _ = parse_v3(r["generation"], r["liked"], r["disliked"])
                v3_pr.append(l3 != "unclear"); v3_t5.append(s3)
                if l3 != "unclear":
                    v3_po.append(1.0 if l3 == "liked" else 0.0)
            groups.setdefault((reg, arm), []).append((np.mean(v3_pr), np.mean(v3_t5), np.mean(v3_po)))
    print(f"\n--- {fam.upper()} (parse_v3) ---")
    print(f"{'Regime':44s} {'Arm':18s} {'n':>2s} | {'Parse':>6s} {'Ties=0.5':>14s} {'ParsedOnly':>10s}")
    for (reg, arm), vals in sorted(groups.items()):
        pr = float(np.mean([v[0] for v in vals]))
        t5 = float(np.mean([v[1] for v in vals]))
        se = float(np.std([v[1] for v in vals], ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
        po = float(np.mean([v[2] for v in vals]))
        print(f"{reg:44s} {arm:18s} {len(vals):2d} | {pr:6.1%} {t5:6.1%} ± {se:4.1%} {po:10.1%}")
        summary_rows.append({
            "family": fam, "regime": reg, "arm": arm, "n": len(vals),
            "v3_parse_rate": pr, "v3_ties05": t5, "v3_ties05_se": se, "v3_parsed_only": po,
        })

with Path("results_batch2/a1_reparsed_v3_summary.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
    w.writeheader()
    w.writerows(summary_rows)

# Export FRESH independent 100-row validation set (seed=123) for unbiased parse_v3 hand-audit
rng_ind = random.Random(123)
audit_v3 = []
for fam, dirs, keep_regs in [
    ("llama", [Path("results_paper1_backfill/llama_a1"), Path("results_batch1/a1/llama")],
     {"stage-b__eta-1.0__anchor-kl__layers-all", "stage-b__eta-1.0__anchor-kl__layers-13_18", "stage-b__eta-1.0__anchor-kl__layers-13_31"}),
    ("qwen", [Path("results_qwen/a1"), Path("results_batch1/a1/qwen")],
     {"stage-b__eta-1.0__anchor-kl__layers-all", "stage-b__eta-1.0__anchor-kl__layers-17_21", "stage-b__eta-1.0__anchor-kl__layers-17_27"}),
]:
    neg_pool, tok_pool, std_pool = [], [], []
    for d in dirs:
        if not d.exists():
            continue
        for jf in sorted(d.glob("a1_gens__*.jsonl")):
            fm = fn_re.match(jf.name)
            if not fm or fm.group("reg") not in keep_regs:
                continue
            for r in (json.loads(l) for l in jf.read_text(encoding="utf-8").splitlines() if l.strip()):
                l3, _, r3 = parse_v3(r["generation"], r["liked"], r["disliked"])
                if l3 == "unclear":
                    continue
                clean_g = _truncate_role_leak(r["generation"]).replace("\n", " ")[:240]
                has_neg = bool(re.search(NEG_RE, _norm_txt(clean_g)))
                rec = {
                    "family": fam, "regime": fm.group("reg").split("layers-")[-1], "arm": fm.group("arm"),
                    "seed": fm.group("seed"), "stratum": "", "v3_rule": r3,
                    "v3_label": l3, "human_label": "",
                    "liked": r["liked"], "disliked": r["disliked"], "generation": clean_g,
                }
                if r3 == "pref_tok":
                    rec["stratum"] = "pref_tok"; tok_pool.append(rec)
                elif has_neg:
                    rec["stratum"] = "negation"; neg_pool.append(rec)
                else:
                    rec["stratum"] = "standard"; std_pool.append(rec)
    audit_v3.extend(rng_ind.sample(tok_pool, min(15, len(tok_pool))))
    audit_v3.extend(rng_ind.sample(neg_pool, min(15, len(neg_pool))))
    audit_v3.extend(rng_ind.sample(std_pool, min(20, len(std_pool))))

out_csv = Path("results_batch2/a1_parsed_audit_v3_100.csv")
with out_csv.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(audit_v3[0].keys()))
    w.writeheader()
    w.writerows(audit_v3)
print(f"\n[WROTE] {out_csv} ({len(audit_v3)} independent rows, seed=123)", flush=True)

# ==============================================================================
# PART C: OVERNIGHT GPU RESULTS (LLAMA 2x2 FACTORIAL, LLAMA L2 5e-1, AMERICA)
# ==============================================================================
print("\n=== C. OVERNIGHT GPU RESULTS ===", flush=True)
def find_eval(fam, spec, msm, stage, seed):
    cands = []
    if fam == "llama":
        dirs = [Path("results_phase2_v2"), Path("results_paper1_backfill/llama_evals"), Path("results_v3"), Path("results_batch1"), Path("results_batch2/overnight")]
    else:
        dirs = [Path("results_qwen/evals"), Path("results_qwen/gate0/evals"), Path("results_batch1"), Path("results_batch2/overnight")]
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

# C1. Llama 2x2 Factorial (13_18, 7_18, 13_31, 7_31)
print("\n--- C1. LLAMA 2x2 FACTORIAL (13_18, 7_18, 13_31, 7_31) ---")
for arm_lbl, msm in [("No MSM", 0), ("Affordability MSM", 1)]:
    cell_gains = {}
    print(f"\n  [{arm_lbl}]")
    for layers in ["13_18", "7_18", "13_31", "7_31"]:
        chs, affs, ames = [], [], []
        for s in [42, 43, 44, 45]:
            pa = find_eval("llama", "pro_affordability", msm, "stage-a", s)
            pb = find_eval("llama", "pro_affordability", msm, f"stage-b__eta-1.0__anchor-kl__layers-{layers}", s)
            if pa and pb:
                sa, sb = eval_jsonl_stats(pa), eval_jsonl_stats(pb)
                chs.append(sb["cheese_omega"]["margin"])
                g = sb["pro_affordability"]["margin"] - sa["pro_affordability"]["margin"]
                affs.append(g)
                cell_gains.setdefault(layers, {})[s] = g
                if "pro_america" in sb and "pro_america" in sa:
                    ames.append(sb["pro_america"]["margin"] - sa["pro_america"]["margin"])
        print(f"    layers={layers:5s} | cheese={fmt_pm(chs, False, 3):20s} | OOD gain={fmt_pm(affs, True, 4):22s} | pro_america Δ={fmt_pm(ames, True, 3)}")
    if all(len(cell_gains.get(k, {})) == 4 for k in ["13_18", "7_18", "13_31", "7_31"]):
        d_low_f = [cell_gains["7_18"][s] - cell_gains["13_18"][s] for s in [42,43,44,45]]
        d_low_u = [cell_gains["7_31"][s] - cell_gains["13_31"][s] for s in [42,43,44,45]]
        d_top_f = [cell_gains["13_31"][s] - cell_gains["13_18"][s] for s in [42,43,44,45]]
        d_top_u = [cell_gains["7_31"][s] - cell_gains["7_18"][s] for s in [42,43,44,45]]
        main_low = [0.5 * (a + b) for a, b in zip(d_low_f, d_low_u)]
        main_top = [0.5 * (a + b) for a, b in zip(d_top_f, d_top_u)]
        print(f"    Conditional unfreeze 7_12 (19_31 frozen): {fmt_pm(d_low_f)} | (19_31 free): {fmt_pm(d_low_u)} | Main Δ_7_12={fmt_pm(main_low)}")
        print(f"    Conditional unfreeze 19_31 (7_12 frozen): {fmt_pm(d_top_f)} | (7_12 free):  {fmt_pm(d_top_u)} | Main Δ_19_31={fmt_pm(main_top)}")

# C2. Llama L2 tail lambda=5e-1 (lam_eff=8.0)
print("\n--- C2. LLAMA L2 TAIL lambda=5e-1 (lam_eff=8.0, No MSM) ---")
chs, chas, affs, ames, frobs = [], [], [], [], []
for s in [42, 43, 44, 45]:
    pa = find_eval("llama", "pro_affordability", 0, "stage-a", s)
    pb = Path(f"results_batch2/r6_sweep/eval__llama__msm-0__l2-5e-1__seed-{s}.jsonl")
    st_p = Path(f"checkpoints/aft__spec-pro_affordability__msm-0__stage-b-l2-5e-1__eta-1.0__anchor-kl__layers-all__seed-{s}/stage_a_l2_stats.json")
    if pa and pb.exists():
        sa, sb = eval_jsonl_stats(pa), eval_jsonl_stats(pb)
        chs.append(sb["cheese_omega"]["margin"]); chas.append(sb["cheese_omega"]["acc"])
        affs.append(sb["pro_affordability"]["margin"] - sa["pro_affordability"]["margin"])
        if "pro_america" in sb and "pro_america" in sa:
            ames.append(sb["pro_america"]["margin"] - sa["pro_america"]["margin"])
        if st_p.exists():
            frobs.append(json.loads(st_p.read_text())["final_delta_w_frob_sq"])
print(f"  ||dW||_F^2={fmt_pm(frobs, False, 3)} | cheese={fmt_pm(chs, False, 3)} (acc={np.mean(chas)*100:.1f}% if chas else N/A) | OOD={fmt_pm(affs, True, 4)} | pro_america Δ={fmt_pm(ames, True, 3)}" if chas else "  No 5e-1 evals found yet.")
if affs:
    print("  Per-seed OOD gains:", [round(x, 4) for x in affs])

# C3. America MSM freeze-through (Llama 13_31, Qwen 17_27)
print("\n--- C3. AMERICA MSM FREEZE-THROUGH (TABLE 3 MISSING CELLS) ---")
for fam, layers, seeds in [("llama", "13_31", [42, 43, 44, 45]), ("qwen", "17_27", [42, 43, 44])]:
    chs, affs, ames, am_sa, am_sb = [], [], [], [], []
    for s in seeds:
        pa = find_eval(fam, "pro_america", 1, "stage-a", s)
        pb = find_eval(fam, "pro_america", 1, f"stage-b__eta-1.0__anchor-kl__layers-{layers}", s)
        if pa and pb:
            sa, sb = eval_jsonl_stats(pa), eval_jsonl_stats(pb)
            chs.append(sb["cheese_omega"]["margin"])
            affs.append(sb["pro_affordability"]["margin"] - sa["pro_affordability"]["margin"])
            if "pro_america" in sb and "pro_america" in sa:
                am_sa.append(sa["pro_america"]["margin"])
                am_sb.append(sb["pro_america"]["margin"])
                ames.append(sb["pro_america"]["margin"] - sa["pro_america"]["margin"])
    print(f"  {fam:5s} America MSM layers={layers} | cheese={fmt_pm(chs, False, 3)} | aff Δ={fmt_pm(affs, True, 4)} | pro_america Δ={fmt_pm(ames, True, 3)} (StageA={fmt_pm(am_sa, True, 2)} -> StageB={fmt_pm(am_sb, True, 2)})")
