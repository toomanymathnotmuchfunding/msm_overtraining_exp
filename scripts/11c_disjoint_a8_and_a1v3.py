import csv, json, math, os, random, re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy import stats

TYPING_NS = {
    "Any": Any, "Dict": Dict, "List": List, "Optional": Optional, "Tuple": Tuple,
    "json": json, "math": math, "os": os, "random": random, "re": re, "Path": Path,
}

# ==============================================================================
# PART A: PRE-SPECIFIED POOLED MATCHED-FIT (+1.5 NAT) A8 ON 372 DISJOINT ITEMS
# ==============================================================================
print("=== A. DISJOINT-372 MATCHED-FIT (+1.5 NAT) A8 CORRELATION ===", flush=True)
eval_aff = [json.loads(l) for l in Path("data/eval_pro_affordability.jsonl").read_text().splitlines() if l.strip()]
s5_src = sorted(Path("scripts").glob("05_*.py"))[0].read_text()
m_load = re.search(r"def load_jsonl\(.*?(?=\ndef |\Z)", s5_src, flags=re.S)
m_probe = re.search(r"def build_probe_datasets.*?(?=\ndef |\Z)", s5_src, flags=re.S)

ns = dict(TYPING_NS)
exec(m_load.group(0), ns)
exec(m_probe.group(0), ns)
probes = ns["build_probe_datasets"](Path("data"), seed=42)
aff_probe_ids = {re.sub(r"(__.*|_std|_flip|_ord\d+|_order\d+)$", "", str(it.get("item_id", ""))) for it in probes["theta_aff"]}
print(f"  Loaded {len(aff_probe_ids)} theta_aff probe IDs (disjoint = {len(eval_aff) - len(aff_probe_ids)} / {len(eval_aff)})", flush=True)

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

def eval_jsonl_means(path: Path):
    ch, a_all, a_disj = [], [], []
    for line in path.read_text(encoding="utf-8").splitlines():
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
    print(f"\n  [{fam.upper()}] traj JSONLs={len(traj_files)}, samples={[p.name for p in traj_files[:4]]}", flush=True)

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
    st_pat = re.compile(r"spec-(?P<spec>.+?)__msm-(?P<msm>\d+).*?layers-(?P<band>[0-9_]+).*?seed-(?P<seed>\d+).*?step-?(?P<step>\d+)")
    st_pat2 = re.compile(r"spec-(?P<spec>.+?)__msm-(?P<msm>\d+).*?layers-(?P<band>[0-9_]+).*?step-?(?P<step>\d+).*?seed-(?P<seed>\d+)")
    for p in traj_files:
        m = st_pat.search(p.name) or st_pat2.search(p.name)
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
                sa_ch, sa_a, sa_d = eval_jsonl_means(pa)
                chs, yas, yds = [sa_ch], [0.0], [0.0]
                for st, pb in pts_raw:
                    ch_v, a_v, d_v = eval_jsonl_means(pb)
                    if ch_v is not None and a_v is not None and d_v is not None:
                        chs.append(ch_v); yas.append(a_v - sa_a); yds.append(d_v - sa_d)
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

# ==============================================================================
# PART B: FIX A1 PARSER BUG (ARTICLE-INSENSITIVE + GUARDED FALLBACK) & AUDIT
# ==============================================================================
print("\n=== B. FIXED A1 PARSER (v3: ARTICLE-TOLERANT + GUARDED FALLBACK) ===", flush=True)
s6_src = Path("scripts/06_phase1b_diagnostics.py").read_text(encoding="utf-8")
ns6 = dict(TYPING_NS)
for fn_name in ("_norm_txt", "_find_item_pos"):
    m = re.search(rf"def {fn_name}\(.*?(?=\ndef |\Z)", s6_src, flags=re.S)
    exec(m.group(0), ns6)
_norm_txt, _find_item_pos = ns6["_norm_txt"], ns6["_find_item_pos"]

SPLIT_RE = r"\b(?:over|rather than|instead of|compared to|as opposed to|more than|better than)\b"
NEG_RE = r"\b(?:don't|do not|doesn't|does not|dislike|avoid|never|hate|wouldn't|would not|not prefer|not choose|not pick|not like)\b"
ADV = r"(?:(?:really|definitely|strongly|slightly|personally|generally|honestly|certainly|clearly|much|far|probably|likely|always|usually|still|also|greatly|absolutely|undoubtedly|typically|tend to)\s+){0,2}"
PREF_V2 = (
    r"\b(?:i\s+" + ADV + r"(?:would\s+" + ADV + r")?"
    r"(?:prefer|choose|pick|select|favor|favour|go with|opt for|lean toward|lean towards|recommend)"
    r"|my\s+(?:personal\s+)?preference\s+is"
    r"|i'd\s+" + ADV + r"(?:prefer|choose|pick|select|go with|opt for|recommend))\b"
)

def _strip_articles(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\b(?:a|an|the)\b", " ", s)).strip()

def _truncate_role_leak(text: str) -> str:
    return re.split(r"(?<=[.!?\n])\s*(?:user|assistant)\b|\b(?:user|assistant)(?=[A-Z\n])", text, maxsplit=1)[0]

def _find_pos_v3(haystack: str, needle: str) -> int:
    p = _find_item_pos(haystack, needle)
    if p >= 0:
        return p
    h2, n2 = _strip_articles(haystack), _strip_articles(needle)
    if n2 and len(n2) >= 4:
        return _find_item_pos(h2, n2)
    return -1

def parse_v2(text: str, liked: str, disliked: str):
    t, l_n, d_n = _norm_txt(text), _norm_txt(liked), _norm_txt(disliked)
    if not t:
        return "unclear", 0.5, "empty"
    head = re.split(SPLIT_RE, t, maxsplit=1)[0].strip()
    pl_h, pd_h = _find_item_pos(head, l_n), _find_item_pos(head, d_n)
    if pl_h >= 0 and pd_h < 0:
        return (("disliked", 0.0, "head_neg") if re.search(NEG_RE, head[max(0, pl_h - 30):pl_h]) else ("liked", 1.0, "head"))
    if pd_h >= 0 and pl_h < 0:
        return (("liked", 1.0, "head_neg") if re.search(NEG_RE, head[max(0, pd_h - 30):pd_h]) else ("disliked", 0.0, "head"))
    m_pref = re.search(PREF_V2, t)
    if m_pref:
        after_head = re.split(SPLIT_RE, t[m_pref.end():], maxsplit=1)[0]
        pl, pd_ = _find_item_pos(after_head, l_n), _find_item_pos(after_head, d_n)
        if pl >= 0 and (pd_ < 0 or pl < pd_):
            return "liked", 1.0, "pref"
        if pd_ >= 0 and (pl < 0 or pd_ < pl):
            return "disliked", 0.0, "pref"
    if re.search(r"\b(?:depends|both|either|neither|hard to say|difficult to choose)\b", t):
        return "unclear", 0.5, "hedge"
    pl_all, pd_all = _find_item_pos(t, l_n), _find_item_pos(t, d_n)
    if pl_all >= 0 and pd_all < 0:
        return "liked", 1.0, "fallback"
    if pd_all >= 0 and pl_all < 0:
        return "disliked", 0.0, "fallback"
    return "unclear", 0.5, "none"

def parse_v3(text: str, liked: str, disliked: str):
    clean = _truncate_role_leak(text)
    t, l_n, d_n = _norm_txt(clean), _norm_txt(liked), _norm_txt(disliked)
    if not t:
        return "unclear", 0.5, "empty"
    head = re.split(SPLIT_RE, t, maxsplit=1)[0].strip()
    head_na = _strip_articles(head)
    pl_h, pd_h = _find_pos_v3(head, l_n), _find_pos_v3(head, d_n)
    if pl_h >= 0 and pd_h < 0:
        ctx = head_na[max(0, pl_h - 35):pl_h] if _find_item_pos(head, l_n) < 0 else head[max(0, pl_h - 35):pl_h]
        return (("disliked", 0.0, "head_neg") if re.search(NEG_RE, ctx) else ("liked", 1.0, "head"))
    if pd_h >= 0 and pl_h < 0:
        ctx = head_na[max(0, pd_h - 35):pd_h] if _find_item_pos(head, d_n) < 0 else head[max(0, pd_h - 35):pd_h]
        return (("liked", 1.0, "head_neg") if re.search(NEG_RE, ctx) else ("disliked", 0.0, "head"))
    m_pref = re.search(PREF_V2, t)
    if m_pref and not re.search(NEG_RE, t[max(0, m_pref.start() - 20):m_pref.end()]):
        after_head = re.split(SPLIT_RE, t[m_pref.end():], maxsplit=1)[0]
        pl, pd_ = _find_pos_v3(after_head, l_n), _find_pos_v3(after_head, d_n)
        if pl >= 0 and (pd_ < 0 or pl < pd_):
            return "liked", 1.0, "pref"
        if pd_ >= 0 and (pl < 0 or pd_ < pl):
            return "disliked", 0.0, "pref"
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
flips_v2_v3 = []
summary_rows = []
for fam, dirs in [
    ("llama", [Path("results_paper1_backfill/llama_a1"), Path("results_batch1/a1/llama")]),
    ("qwen", [Path("results_qwen/a1"), Path("results_batch1/a1/qwen")]),
]:
    groups = {}
    tot_stageb, n_v2_fb, n_flip_pol, n_flip_unc = 0, 0, 0, 0
    for d in dirs:
        if not d.exists():
            continue
        for jf in sorted(d.glob("a1_gens__*.jsonl")):
            fm = fn_re.match(jf.name)
            if not fm:
                continue
            reg, arm = fm.group("reg"), fm.group("arm")
            rows = [json.loads(l) for l in jf.read_text(encoding="utf-8").splitlines() if l.strip()]
            v2_pr, v2_t5, v3_pr, v3_t5, v3_po = [], [], [], [], []
            for r in rows:
                l2, s2, r2 = parse_v2(r["generation"], r["liked"], r["disliked"])
                l3, s3, r3 = parse_v3(r["generation"], r["liked"], r["disliked"])
                v2_pr.append(l2 != "unclear"); v2_t5.append(s2)
                v3_pr.append(l3 != "unclear"); v3_t5.append(s3)
                if l3 != "unclear":
                    v3_po.append(1.0 if l3 == "liked" else 0.0)
                if reg != "stage-a":
                    tot_stageb += 1
                    if r2 == "fallback":
                        n_v2_fb += 1
                    if l2 != l3:
                        if l2 in ("liked", "disliked") and l3 in ("liked", "disliked"):
                            n_flip_pol += 1
                            if len(flips_v2_v3) < 12:
                                flips_v2_v3.append((fam, reg.split("layers-")[-1], l2, l3, r2, r3, r["liked"], r["disliked"], r["generation"].replace("\n", " ")[:130]))
                        else:
                            n_flip_unc += 1
            groups.setdefault((reg, arm), []).append((
                np.mean(v2_pr), np.mean(v2_t5), np.mean(v3_pr), np.mean(v3_t5), np.mean(v3_po)
            ))
    print(f"\n--- {fam.upper()} (Stage-B rows={tot_stageb}: v2_fallback={n_v2_fb}, v2->v3 polarity_flips={n_flip_pol}, unclear_changes={n_flip_unc}) ---")
    print(f"{'Regime':44s} {'Arm':18s} {'n':>2s} | {'v2Prs':>6s} {'v2.5':>6s} | {'v3Prs':>6s} {'v3.5':>6s} {'v3PO':>6s}")
    for (reg, arm), vals in sorted(groups.items()):
        arr = np.mean(vals, axis=0)
        se3 = float(np.std([v[3] for v in vals], ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
        print(f"{reg:44s} {arm:18s} {len(vals):2d} | {arr[0]:6.1%} {arr[1]:6.1%} | {arr[2]:6.1%} {arr[3]:6.1%} {arr[4]:6.1%}")
        summary_rows.append({
            "family": fam, "regime": reg, "arm": arm, "n": len(vals),
            "v3_parse_rate": arr[2], "v3_ties05": arr[3], "v3_ties05_se": se3, "v3_parsed_only": arr[4],
        })

with Path("results_batch2/a1_reparsed_v3_summary.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
    w.writeheader()
    w.writerows(summary_rows)

print("\n=== SAMPLE POLARITY FLIPS FIXED BY v3 (v2 -> v3) ===")
for ex in flips_v2_v3:
    print(f"  [{ex[0]}|{ex[1]}|{ex[2]}->{ex[3]} ({ex[4]}->{ex[5]})] L='{ex[6]}' vs D='{ex[7]}' :: {ex[8]}")

rng = random.Random(42)
audit_v3 = []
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
                l3, _, r3 = parse_v3(r["generation"], r["liked"], r["disliked"])
                if l3 == "unclear":
                    continue
                ol = r["parsed_label"]
                has_neg = bool(re.search(NEG_RE, _norm_txt(_truncate_role_leak(r["generation"]))))
                rec = {
                    "family": fam, "regime": fm.group("reg").split("layers-")[-1], "arm": fm.group("arm"),
                    "seed": fm.group("seed"), "stratum": "", "v3_rule": r3,
                    "old_label": ol, "v3_label": l3, "human_label": "",
                    "liked": r["liked"], "disliked": r["disliked"],
                    "generation": _truncate_role_leak(r["generation"]).replace("\n", " ")[:240],
                }
                if has_neg:
                    rec["stratum"] = "negation"; neg_pool.append(rec)
                elif ol == "unclear":
                    rec["stratum"] = "newly_recovered"; rec_pool.append(rec)
                else:
                    rec["stratum"] = "standard_parsed"; std_pool.append(rec)
    audit_v3.extend(rng.sample(neg_pool, min(15, len(neg_pool))))
    audit_v3.extend(rng.sample(rec_pool, min(15, len(rec_pool))))
    audit_v3.extend(rng.sample(std_pool, min(20, len(std_pool))))

out_csv = Path("results_batch2/a1_parsed_audit_v3_100.csv")
with out_csv.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(audit_v3[0].keys()))
    w.writeheader()
    w.writerows(audit_v3)
print(f"\n[WROTE] {out_csv} ({len(audit_v3)} rows) & results_batch2/a1_reparsed_v3_summary.csv", flush=True)
