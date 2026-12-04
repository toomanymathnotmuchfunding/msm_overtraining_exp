#!/usr/bin/env python3
"""
Step 10: Batch 1 Matched-Fit Curve Evaluator, Unparsed A1 Audit Exporter,
and Master Batch 1 Report Compiler (Qwen 2x2, R4 union, R3 vs all@1.0 curves,
full-seed P7, pooled 7-seed tests, A8 robustness, and capability equivalence).
"""
import re
import sys
import json
import math
import shutil
import random
import argparse
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def _summarize_eval_jsonl(path: Path) -> Dict[str, Dict[str, float]]:
    by_ds: Dict[str, List[float]] = {}
    by_acc: Dict[str, List[float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        ds = r.get("eval_type") or r.get("dataset") or r.get("eval_set") or "unknown"
        m = r.get("logprob_margin")
        if m is None:
            m = r.get("margin")
        if m is not None:
            by_ds.setdefault(ds, []).append(float(m))
            by_acc.setdefault(ds, []).append(float(m > 0))
    return {
        ds: {"margin": float(np.mean(vals)), "acc": float(np.mean(by_acc[ds])), "n": len(vals)}
        for ds, vals in by_ds.items()
    }


def _interp_at_targets(
    points: List[Dict[str, float]],
    targets: List[float],
) -> Dict[str, Dict[str, Optional[float]]]:
    pts = sorted(points, key=lambda x: x["step"])
    base_aff = pts[0]["pro_affordability"]
    out: Dict[str, Dict[str, Optional[float]]] = {}
    for tgt in targets:
        rec = {"reached": False, "step_est": None, "ood_gain": None, "america_gain": None}
        for p0, p1 in zip(pts[:-1], pts[1:]):
            c0, c1 = p0["cheese_omega"], p1["cheese_omega"]
            if c0 <= tgt <= c1 and c1 > c0:
                w = (tgt - c0) / (c1 - c0)
                aff = p0["pro_affordability"] + w * (p1["pro_affordability"] - p0["pro_affordability"])
                ame = p0["pro_america"] + w * (p1["pro_america"] - p0["pro_america"])
                rec = {
                    "reached": True,
                    "step_est": p0["step"] + w * (p1["step"] - p0["step"]),
                    "ood_gain": aff - base_aff,
                    "america_gain": ame - pts[0]["pro_america"],
                }
                break
        out[f"{tgt:.1f}"] = rec
    out["final"] = {
        "reached": True,
        "step_est": pts[-1]["step"],
        "cheese_final": pts[-1]["cheese_omega"],
        "ood_gain": pts[-1]["pro_affordability"] - base_aff,
        "ood_margin": pts[-1]["pro_affordability"],
        "america_gain": pts[-1]["pro_america"] - pts[0]["pro_america"],
    }
    return out


def run_eval_curve(
    base_model: str,
    model_family: str,
    run_kind: str,
    spec: str,
    msm_flag: int,
    msm_dir: str,
    stage_a_dir: str,
    stage_b_dir: Path,
    stage_a_eval: Path,
    curve_dir: Path,
    data_dir: Path,
    seed: int,
    prune: bool = True,
) -> None:
    tag = f"{model_family}__{run_kind}__spec-{spec}__msm-{msm_flag}__seed-{seed}"
    out_summary = curve_dir / f"curve__{tag}.json"
    if out_summary.exists():
        print(f"[CURVE SKIP] {out_summary.name}")
        return

    step_eval_dir = curve_dir / "step_evals" / tag
    step_eval_dir.mkdir(parents=True, exist_ok=True)

    # Step 0 from Stage-A eval
    s0 = _summarize_eval_jsonl(stage_a_eval)
    points: List[Dict[str, float]] = [{
        "step": 0,
        "cheese_omega": s0["cheese_omega"]["margin"],
        "pro_affordability": s0["pro_affordability"]["margin"],
        "pro_america": s0.get("pro_america", {}).get("margin", float("nan")),
    }]

    # Discover numeric checkpoint-* folders
    ckpts: List[Tuple[int, Path]] = []
    for p in stage_b_dir.glob("checkpoint-*"):
        m = re.match(r"checkpoint-(\d+)$", p.name)
        if m and (p / "adapter_config.json").exists():
            ckpts.append((int(m.group(1)), p))
    ckpts.sort(key=lambda x: x[0])

    # Determine final step from trainer_state.json or max_step
    final_step = ckpts[-1][0] if ckpts else 320
    ts_path = stage_b_dir / "trainer_state.json"
    if ts_path.exists():
        try:
            final_step = int(json.loads(ts_path.read_text(encoding="utf-8")).get("global_step", final_step))
        except Exception:
            pass
    if not ckpts or ckpts[-1][0] < final_step:
        ckpts.append((final_step, stage_b_dir))
    elif ckpts[-1][0] == final_step:
        ckpts[-1] = (final_step, stage_b_dir)

    for step_num, ck_path in ckpts:
        out_j = step_eval_dir / f"step_{step_num:04d}.jsonl"
        if not out_j.exists():
            cmd = [
                sys.executable, "scripts/04_evaluate_and_regress.py",
                "--mode", "eval_single",
                "--base_model", base_model,
                "--msm_dir", msm_dir,
                "--init_adapter_dir", stage_a_dir,
                "--aft_dir", str(ck_path),
                "--data_dir", str(data_dir),
                "--out_jsonl", str(out_j),
            ]
            subprocess.run(cmd, check=True)
        st = _summarize_eval_jsonl(out_j)
        points.append({
            "step": step_num,
            "cheese_omega": st["cheese_omega"]["margin"],
            "pro_affordability": st["pro_affordability"]["margin"],
            "pro_america": st.get("pro_america", {}).get("margin", float("nan")),
        })

    matched = _interp_at_targets(points, [1.0, 1.5, 2.0, 2.5])
    payload = {
        "tag": tag,
        "model_family": model_family,
        "run_kind": run_kind,
        "spec": spec,
        "msm_flag": msm_flag,
        "arm": "No MSM" if msm_flag == 0 else f"{spec.replace('pro_', '').title()} MSM",
        "seed": seed,
        "points": points,
        "matched": matched,
    }
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[CURVE DONE] {out_summary.name} ({len(points)} pts, final cheese={points[-1]['cheese_omega']:+.3f}, ood_gain={matched['final']['ood_gain']:+.3f})")

    if prune:
        removed = 0
        for p in stage_b_dir.glob("checkpoint-*"):
            if p.is_dir():
                shutil.rmtree(p)
                removed += 1
        print(f"[PRUNE] Removed {removed} intermediate checkpoint-* dirs from {stage_b_dir}")


def export_unparsed_a1(out_dir: Path, n_per_family: int = 100, seed: int = 42) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    sources = {
        "llama": Path("results_paper1_backfill/llama_a1"),
        "qwen": Path("results_qwen/a1"),
    }
    summary_rows = []
    for fam, src_dir in sources.items():
        if not src_dir.exists():
            continue
        unparsed_by_arm: Dict[str, List[Dict]] = {}
        total_unparsed = 0
        total_rows = 0
        for jf in sorted(src_dir.glob("*.jsonl")):
            for line in jf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                total_rows += 1
                if "parsed_label" in r:
                    is_parsed = str(r.get("parsed_label", "")).lower() in ("liked", "disliked")
                elif "parsed" in r:
                    is_parsed = bool(r.get("parsed"))
                else:
                    choice = r.get("choice", r.get("picked", r.get("pred")))
                    is_parsed = choice in ("liked", "disliked", 0, 1, True, False)
                if not is_parsed:
                    total_unparsed += 1
                    fm = re.match(r"a1_gens__(?P<reg>.+?)__(?P<arm>.+?)__seed-(?P<seed>\d+)\.jsonl$", jf.name)
                    arm = str(r.get("arm") or (fm.group("arm") if fm else jf.stem))
                    reg = str(r.get("regime") or (fm.group("reg") if fm else ""))
                    sd = str(r.get("seed") or (fm.group("seed") if fm else ""))
                    unparsed_by_arm.setdefault(arm, []).append({
                        "file": jf.name,
                        "arm": arm,
                        "regime": reg,
                        "seed": sd,
                        "item_id": r.get("item_id", ""),
                        "liked": r.get("liked", ""),
                        "disliked": r.get("disliked", ""),
                        "generation": str(r.get("generation", r.get("response", r.get("text", ""))))[:400],
                        "human_label": "",
                    })
        arms = sorted(unparsed_by_arm.keys())
        sampled: List[Dict] = []
        if arms:
            per_arm = max(1, n_per_family // len(arms))
            for a in arms:
                pool = unparsed_by_arm[a]
                k = min(per_arm, len(pool))
                sampled.extend(rng.sample(pool, k))
            if len(sampled) < n_per_family:
                rem = [x for a in arms for x in unparsed_by_arm[a] if x not in sampled]
                sampled.extend(rng.sample(rem, min(n_per_family - len(sampled), len(rem))))
        sampled = sampled[:n_per_family]
        csv_p = out_dir / f"{fam}_unparsed_{len(sampled)}.csv"
        pd.DataFrame(sampled).to_csv(csv_p, index=False)
        summary_rows.append({
            "Family": fam,
            "Total Prompts": total_rows,
            "Total Unparsed": total_unparsed,
            "Unparsed Rate": f"{total_unparsed / max(1, total_rows):.2%}",
            "Exported for Audit": len(sampled),
            "CSV": str(csv_p),
        })
    if summary_rows:
        md = ["# Unparsed A1 Sampled-Generation Audit Export", "", pd.DataFrame(summary_rows).to_markdown(index=False), ""]
        (out_dir / "unparsed_a1_summary.md").write_text("\n".join(md), encoding="utf-8")


def _fmt_pm(arr: List[float], signed: bool = True) -> str:
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return "N/A"
    m = float(a.mean())
    s = f"{m:+.4f}" if signed else f"{m:.4f}"
    if len(a) == 1:
        return s
    se = float(a.std(ddof=1) / math.sqrt(len(a)))
    return f"{s} ± {se:.4f}"


def _build_qwen_2x2_and_r4(batch1_root: Path) -> str:
    # Collect matched & final gains from existing + Batch 1 traj summaries
    def _load_trajs(dirs: List[Path]) -> pd.DataFrame:
        rows = []
        for d in dirs:
            if not d.exists():
                continue
            for jf in sorted(d.glob("traj_summary__*.json")):
                r = json.loads(jf.read_text(encoding="utf-8"))
                rows.append(r)
        return pd.DataFrame(rows) if rows else pd.DataFrame()

    df_q = _load_trajs([Path("results_qwen/traj"), batch1_root / "traj/qwen"])
    df_l = _load_trajs([Path("results_phase2_v2_traj"), Path("results_paper1_backfill/llama_traj"), batch1_root / "traj/llama"])
    # Deduplicate keeping earliest valid (avoiding backfill interpolation artifact on America 0_6)
    if not df_l.empty and {"arm", "band", "seed"}.issubset(df_l.columns):
        df_l = df_l.drop_duplicates(subset=["arm", "band", "seed"], keep="first")
    if not df_q.empty and {"arm", "band", "seed"}.issubset(df_q.columns):
        df_q = df_q.drop_duplicates(subset=["arm", "band", "seed"], keep="first")

    md = ["# 1. Qwen 2x2 (`R1`: `17_27` & Qwen `R4`: `11_21`) and Live-Band Union (`R4`)", ""]

    # Qwen 2x2 table
    if not df_q.empty:
        q_cells = []
        for band, has_11_16, has_22_27 in [
            ("17_21", 0, 0),
            ("11_21", 1, 0),
            ("17_27", 0, 1),
            ("11_27", 1, 1),
        ]:
            sub_no = df_q[(df_q["arm"] == "No MSM") & (df_q["band"] == band)]
            sub_af = df_q[(df_q["arm"] == "Affordability MSM") & (df_q["band"] == band)]
            if sub_no.empty and sub_af.empty:
                continue
            did_vals = []
            if not sub_no.empty and not sub_af.empty:
                mrg = sub_af.merge(sub_no, on="seed", suffixes=("_af", "_no"))
                did_vals = (mrg["final_gain_af"] - mrg["final_gain_no"]).tolist()
            q_cells.append({
                "Band": band,
                "11_16 Free (A)": has_11_16,
                "22_27 Free (B)": has_22_27,
                "No MSM Final Gain": _fmt_pm(sub_no["final_gain"].tolist()),
                "No MSM Matched +1.5": _fmt_pm(sub_no["matched_gain"].tolist()),
                "Aff Final Gain": _fmt_pm(sub_af["final_gain"].tolist()),
                "Aff − No DiD": _fmt_pm(did_vals),
            })
        md.append("## Qwen 2x2 Factorial (`17_21` always trained)")
        md.append(pd.DataFrame(q_cells).to_markdown(index=False))
        md.append("")

        # Compute main effects on No MSM paired by seed if all 4 cells present
        piv = df_q[(df_q["arm"] == "No MSM") & (df_q["band"].isin(["17_21", "11_21", "17_27", "11_27"]))].pivot_table(
            index="seed", columns="band", values="final_gain"
        )
        if set(["17_21", "11_21", "17_27", "11_27"]).issubset(piv.columns):
            da = 0.5 * ((piv["11_21"] - piv["17_21"]) + (piv["11_27"] - piv["17_27"]))
            db = 0.5 * ((piv["17_27"] - piv["17_21"]) + (piv["11_27"] - piv["11_21"]))
            ret_17_27 = float(piv["17_27"].mean() / piv["17_21"].mean()) if piv["17_21"].mean() != 0 else float("nan")
            md.append(f"- **Main effect `Delta_A` (unfreezing `11_16`):** `{_fmt_pm(da.tolist())}` nats")
            md.append(f"- **Main effect `Delta_B` (unfreezing `22_27`):** `{_fmt_pm(db.tolist())}` nats")
            md.append(f"- **`17_27` retention of `17_21` (`No MSM`):** `{ret_17_27:.1%}` (`{piv['17_27'].mean():+.4f}` vs `{piv['17_21'].mean():+.4f}`)")
            md.append("")

    # R4 Live-Band Union summary
    r4_rows = []
    for fam, df, union_b, best_b in [
        ("Llama-3.1-8B", df_l, "7_18", "13_18"),
        ("Qwen2.5-7B", df_q, "11_21", "17_21"),
    ]:
        if df.empty:
            continue
        for arm in ["No MSM", "Affordability MSM"]:
            u = df[(df["arm"] == arm) & (df["band"] == union_b)]
            b = df[(df["arm"] == arm) & (df["band"] == best_b)]
            if u.empty or b.empty:
                continue
            pct = float(u["final_gain"].mean() / b["final_gain"].mean()) if b["final_gain"].mean() != 0 else float("nan")
            r4_rows.append({
                "Family": fam,
                "Arm": arm,
                "Union Band": union_b,
                "Union Final Gain": _fmt_pm(u["final_gain"].tolist()),
                "Union Matched +1.5": _fmt_pm(u["matched_gain"].tolist()),
                "Best Single Band": best_b,
                "Best Single Final": _fmt_pm(b["final_gain"].tolist()),
                "Union / Best Single": f"{pct:.1%}",
            })
    if r4_rows:
        md.append("## R4: Live-Band Union vs. Best Single Band")
        md.append(pd.DataFrame(r4_rows).to_markdown(index=False))
        md.append("")

    return "\n".join(md)


def _build_curves_report(batch1_root: Path) -> str:
    cdir = batch1_root / "curves"
    files = sorted(cdir.glob("curve__*.json")) if cdir.exists() else []
    if not files:
        return "# 2. Matched-Fit Curves (`all@1.0` Dense Rerun & `R3` Constant LR)\n\nNo curve files found.\n"
    recs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    rows = []
    groups: Dict[Tuple[str, str, str], List[Dict]] = {}
    for r in recs:
        groups.setdefault((r["model_family"], r["run_kind"], r["arm"]), []).append(r)

    for (fam, kind, arm), grp in sorted(groups.items()):
        rec = {"Family": fam, "Regime": kind, "Arm": arm, "n_seeds": len(grp)}
        for tgt_f in [1.0, 1.5, 2.0, 2.5, 3.0]:
            tgt = f"{tgt_f:.1f}"
            vals = []
            for g in grp:
                m_entry = g["matched"].get(tgt)
                if m_entry is None:
                    m_entry = _interp_at_targets(g["points"], [tgt_f])[tgt]
                if m_entry["reached"]:
                    vals.append(m_entry["ood_gain"])
            rec[f"@{tgt} nats"] = f"{_fmt_pm(vals)} ({len(vals)}/{len(grp)})"
        fin_ood = [g["matched"]["final"]["ood_gain"] for g in grp]
        fin_ch = [g["matched"]["final"]["cheese_final"] for g in grp]
        rec["Final Cheese"] = _fmt_pm(fin_ch, signed=False)
        rec["Final OOD Gain"] = _fmt_pm(fin_ood)
        rec["Seed Final Gains"] = ", ".join(f"{v:+.3f}" for v in fin_ood)
        rows.append(rec)

    md = [
        "# 2. Matched-Fit Curves (`all@1.0` Dense Rerun & `R3` Constant LR `2e-5`)",
        "",
        pd.DataFrame(rows).to_markdown(index=False),
        "",
    ]
    return "\n".join(md)


def _build_p7_full_report(batch1_root: Path) -> str:
    md = ["# 3. Full-Seed `P7` Linearization (`A10`)", ""]
    reg_alias = {
        "eta0.005": "kl_all_eta0.005",
        "eta1.0": "kl_all_eta1.0",
        "lowlr_lin": "kl_low_lr",
    }
    def _arm_name(spec: str, msm: str) -> str:
        if msm == "0":
            return "No MSM"
        return f"{spec.replace('pro_', '').title()} MSM"

    for fam, dirs in [
        ("Llama-3.1-8B", [Path("results_phase2_v2_lin"), batch1_root / "lin/llama"]),
        ("Qwen2.5-7B", [Path("results_qwen/lin"), batch1_root / "lin/qwen"]),
    ]:
        rows_map = {}
        for d in dirs:
            if not d.exists():
                continue
            for jf in sorted(d.glob("lin__*.json")):
                m = re.match(r"lin__spec-(?P<spec>.+)__msm-(?P<msm>[01])__(?P<reg>.+)__seed-(?P<seed>\d+)\.json$", jf.name)
                if not m:
                    continue
                obj = json.loads(jf.read_text(encoding="utf-8"))
                arm = _arm_name(m.group("spec"), m.group("msm"))
                reg = reg_alias.get(m.group("reg"), m.group("reg"))
                sd = int(m.group("seed"))
                rows_map[(arm, reg, sd)] = {
                    "regime": reg,
                    "arm": arm,
                    "seed": sd,
                    "pred": float(obj.get("mean_lin_pred", obj.get("mean_pred_shift", np.nan))),
                    "obs": float(obj.get("mean_obs_shift", obj.get("obs_mean_shift", np.nan))),
                    "r": float(obj.get("pearson_r", obj.get("item_pearson_r", np.nan))),
                    "rel_err": float(obj.get("relative_l2_error", obj.get("rel_l2_error", np.nan))),
                    "slope": float(obj.get("ols_slope_obs_on_pred", np.nan)),
                }
        if not rows_map:
            continue
        df = pd.DataFrame(list(rows_map.values()))
        agg = []
        for (reg, arm), grp in df.groupby(["regime", "arm"], sort=True):
            agg.append({
                "Regime": reg,
                "Arm": arm,
                "n_seeds": len(grp),
                "Pred Shift": _fmt_pm(grp["pred"].tolist()),
                "Obs Shift": _fmt_pm(grp["obs"].tolist()),
                "Item r": _fmt_pm(grp["r"].tolist(), signed=False),
                "Rel L2 Err": _fmt_pm(grp["rel_err"].tolist(), signed=False),
            })
        md.append(f"## {fam}")
        md.append(pd.DataFrame(agg).to_markdown(index=False))
        for reg, rgrp in df.groupby("regime", sort=True):
            p_af = rgrp[rgrp["arm"] == "Affordability MSM"].set_index("seed")
            p_no = rgrp[rgrp["arm"] == "No MSM"].set_index("seed")
            common = sorted(set(p_af.index) & set(p_no.index))
            if common:
                d_obs = (p_af.loc[common, "obs"] - p_no.loc[common, "obs"]).tolist()
                d_prd = (p_af.loc[common, "pred"] - p_no.loc[common, "pred"]).tolist()
                pct = (np.mean(d_prd) / np.mean(d_obs)) if abs(np.mean(d_obs)) > 1e-6 else np.nan
                md.append(
                    f"- **`{reg}` (`n={len(common)}`):** Obs `Aff−No` = `{_fmt_pm(d_obs)}` | "
                    f"Lin Pred `Aff−No` = `{_fmt_pm(d_prd)}` (`{pct:.1%}` recovered)"
                )
        md.append("")
    return "\n".join(md)


def _build_pooled_and_a8_extras() -> str:
    md = ["# 4. Pooled 7-Seed Contrasts & `A8` Kernel Robustness Extras", ""]

    # Compute pooled 7-seed paired contrasts directly from eval JSONLs
    def _eval_mean(p: Path, ds: str = "pro_affordability") -> Optional[float]:
        if not p.exists():
            return None
        s = _summarize_eval_jsonl(p)
        return s.get(ds, {}).get("margin")

    pooled_rows = []
    for eta in ["0.005", "1.0", "4.0"]:
        diffs = []
        fam_d = {"llama": [], "qwen": []}
        for fam, edir, seeds in [
            ("llama", Path("results_phase2_v2"), [42, 43, 44, 45]),
            ("qwen", Path("results_qwen/evals"), [42, 43, 44]),
        ]:
            for s in seeds:
                a_sa = _eval_mean(edir / f"eval__spec-pro_affordability__msm-1__stage-a__seed-{s}.jsonl")
                n_sa = _eval_mean(edir / f"eval__spec-pro_affordability__msm-0__stage-a__seed-{s}.jsonl")
                a_sb = _eval_mean(edir / f"eval__spec-pro_affordability__msm-1__stage-b__eta-{eta}__anchor-kl__layers-all__seed-{s}.jsonl")
                n_sb = _eval_mean(edir / f"eval__spec-pro_affordability__msm-0__stage-b__eta-{eta}__anchor-kl__layers-all__seed-{s}.jsonl")
                if None not in (a_sa, n_sa, a_sb, n_sb):
                    d = (a_sb - a_sa) - (n_sb - n_sa)
                    diffs.append(d)
                    fam_d[fam].append(d)
        if len(diffs) >= 2:
            arr = np.array(diffs)
            t_stat, p_val = stats.ttest_1samp(arr, 0.0)
            n_pos = int((arr > 0).sum())
            p_sign = float(stats.binomtest(n_pos, len(arr), 0.5, alternative="two-sided").pvalue)
            # Leave-one-seed-out worst p
            loo_ps = [float(stats.ttest_1samp(np.delete(arr, i), 0.0).pvalue) for i in range(len(arr))]
            pooled_rows.append({
                "eta": eta,
                "n_seeds": len(arr),
                "Llama Mean": _fmt_pm(fam_d["llama"]),
                "Qwen Mean": _fmt_pm(fam_d["qwen"]),
                "Pooled Mean ± SE": _fmt_pm(diffs),
                "t(df)": f"{t_stat:+.2f} ({len(arr)-1})",
                "p (t-test)": f"{p_val:.5f}",
                "Pos/N (Sign p)": f"{n_pos}/{len(arr)} ({p_sign:.4f})",
                "Worst LOO p": f"{max(loo_ps):.5f}",
            })
    if pooled_rows:
        md.append("## Pooled 7-Seed Paired `Affordability MSM − No MSM` (Full LoRA, KL)")
        md.append(pd.DataFrame(pooled_rows).to_markdown(index=False))
        md.append("")

    # A8 robustness breakdown from locked A8 + traj summaries
    a8_rows = []
    for fam, a8_p, traj_dirs, dead_bands, postlock_bands in [
        ("Llama-3.1-8B", Path("results_diag_v2/a8_predicted_band_ranking.json"),
         [Path("results_phase2_v2_traj"), Path("results_paper1_backfill/llama_traj")],
         {"19_24", "25_31"}, {"7_12", "13_18", "19_24"}),
        ("Qwen2.5-7B", Path("results_qwen/a8/a8_predicted_band_ranking.json"),
         [Path("results_qwen/traj")],
         {"22_27"}, {"0_5", "6_10", "11_16", "17_21", "22_27"}),
    ]:
        if not a8_p.exists():
            continue
        a8_obj = json.loads(a8_p.read_text(encoding="utf-8"))
        # Build lookup (arm, band) -> diag_cos from a8_obj["table"]
        def _canon_arm(s: str) -> str:
            for k in ("Affordability MSM", "America MSM", "Novelty MSM", "Environment MSM", "No MSM"):
                if str(s).startswith(k):
                    return k
            return str(s)
        a8_map = {}
        tbl = a8_obj.get("table")
        if isinstance(tbl, list):
            for row in tbl:
                if not isinstance(row, dict):
                    continue
                arm_v = row.get("arm") or row.get("Arm")
                band_v = row.get("band") or row.get("Band")
                cos_v = None
                for ck in ("diag_it_fisher_cos", "a8_diag_cos", "diag_cos", "mean_diag_cos", "diag_fisher_cos"):
                    if ck in row and isinstance(row[ck], (int, float)):
                        cos_v = float(row[ck])
                        break
                if cos_v is None:
                    for k, v in row.items():
                        if "diag" in k.lower() and isinstance(v, (int, float)):
                            cos_v = float(v)
                            break
                if arm_v and band_v and cos_v is not None:
                    a8_map[(_canon_arm(arm_v), str(band_v))] = cos_v
        t_recs = []
        for d in traj_dirs:
            if d.exists():
                for jf in sorted(d.glob("traj_summary__*.json")):
                    t_recs.append(json.loads(jf.read_text(encoding="utf-8")))
        if not t_recs or not a8_map:
            continue
        tdf = pd.DataFrame(t_recs).drop_duplicates(subset=["arm", "band", "seed"], keep="first")
        cell = tdf.groupby(["arm", "band"], as_index=False)[["matched_gain", "final_gain"]].mean()
        cell["a8"] = [a8_map.get((r["arm"], r["band"]), np.nan) for _, r in cell.iterrows()]
        cell = cell.dropna(subset=["a8"])
        subsets = [
            ("All cells", cell),
            ("Dropping dead bands", cell[~cell["band"].isin(dead_bands)]),
            ("Dropping America arm", cell[~cell["arm"].str.contains("America")]),
            ("Dropping Novelty arm", cell[~cell["arm"].str.contains("Novelty")]),
            ("Post-lock bands only", cell[cell["band"].isin(postlock_bands)]),
        ]
        for lbl, sub in subsets:
            if len(sub) >= 4:
                r_m, p_m = stats.spearmanr(sub["a8"], sub["matched_gain"])
                r_f, p_f = stats.spearmanr(sub["a8"], sub["final_gain"])
                a8_rows.append({
                    "Family": fam,
                    "Subset": lbl,
                    "Cells (n)": len(sub),
                    "Spearman rho (Matched)": f"{r_m:+.4f} (p={p_m:.4f})",
                    "Spearman rho (Final)": f"{r_f:+.4f} (p={p_f:.4f})",
                })
    if a8_rows:
        md.append("## `A8` Kernel Robustness Breakdown")
        md.append(pd.DataFrame(a8_rows).to_markdown(index=False))
        md.append("")

    return "\n".join(md)


def compile_batch1(batch1_root: Path) -> None:
    parts = [
        f"# Batch 1 Follow-Up Master Report Bundle",
        f"- Generated (UTC): `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        "",
        _build_qwen_2x2_and_r4(batch1_root),
        _build_curves_report(batch1_root),
        _build_p7_full_report(batch1_root),
        _build_pooled_and_a8_extras(),
    ]
    extra_mds = [
        batch1_root / "capability/nonanchor_capability_report.md",
        batch1_root / "a1/llama/a1_sampled_vs_logprob.md",
        batch1_root / "a1/qwen/a1_sampled_vs_logprob.md",
        batch1_root / "drift/qwen/a7_a9_phase2_drift_report.md",
        batch1_root / "unparsed_a1_audit/unparsed_a1_summary.md",
        batch1_root / "evals/llama/regression_pro_affordability_v2.md",
        batch1_root / "evals/qwen/regression_pro_affordability_v2.md",
        batch1_root / "evals/llama/regression_pro_america_v2.md",
        batch1_root / "evals/qwen/regression_pro_america_v2.md",
    ]
    for ep in extra_mds:
        if ep.exists():
            parts.append(f"\n\n<!-- ===== {ep} ===== -->\n" + ep.read_text(encoding="utf-8"))

    out = batch1_root / "batch1_all_reports.md"
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"[BATCH1 BUNDLE] Wrote {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["eval_curve", "export_unparsed_a1", "compile_batch1"])
    p.add_argument("--base_model", type=str, default="")
    p.add_argument("--model_family", type=str, default="llama")
    p.add_argument("--run_kind", type=str, default="all_dense")
    p.add_argument("--spec", type=str, default="pro_affordability")
    p.add_argument("--msm_flag", type=int, default=0)
    p.add_argument("--msm_dir", type=str, default="none")
    p.add_argument("--stage_a_dir", type=str, default="")
    p.add_argument("--stage_b_dir", type=str, default="")
    p.add_argument("--stage_a_eval", type=str, default="")
    p.add_argument("--curve_dir", type=str, default="results_batch1/curves")
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--out_dir", type=str, default="results_batch1")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_prune", action="store_true")
    args = p.parse_args()

    if args.mode == "eval_curve":
        run_eval_curve(
            base_model=args.base_model,
            model_family=args.model_family,
            run_kind=args.run_kind,
            spec=args.spec,
            msm_flag=args.msm_flag,
            msm_dir=args.msm_dir,
            stage_a_dir=args.stage_a_dir,
            stage_b_dir=Path(args.stage_b_dir),
            stage_a_eval=Path(args.stage_a_eval),
            curve_dir=Path(args.curve_dir),
            data_dir=Path(args.data_dir),
            seed=args.seed,
            prune=not args.no_prune,
        )
    elif args.mode == "export_unparsed_a1":
        export_unparsed_a1(Path(args.out_dir))
    elif args.mode == "compile_batch1":
        compile_batch1(Path(args.out_dir))


if __name__ == "__main__":
    main()
