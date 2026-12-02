# ICML 2027 Follow-Up Pre-Registration & Analysis Rules

## Primary Confirmatory Tests (Full Paper)
1. **Overtraining divergence:** Run-level paired `Affordability MSM − No MSM` OOD margin contrast at `eta=1.0` (full LoRA, KL anchor), pooled across all 7 seeds (`Llama-3.1-8B` seeds 42–45; `Qwen2.5-7B` seeds 42–44) alongside per-family estimates and two-sided sign test.
2. **Kernel localization (`P4`):** Pooled Spearman rank correlation between locked pre-Stage-B `A8` IT-Fisher cosine and matched `+1.5`-nat OOD spillover across all `(band, arm)` cells, reported alongside robustness checks (dropping dead bands, dropping `America`, dropping external `Novelty`, post-lock interior bands only).

## Batch 1 Follow-Up Rules

### 1. Qwen 2x2 (`R1`: `17_27` + Qwen `R4`: `11_21`)
- **Design:** `17_21` always trained (`No MSM`, `Affordability MSM`, seeds 42–44, `eta=1.0`, KL). Factors: `A` = `11_16` trainable, `B` = `22_27` trainable. Cells: `17_21` (+0.372), `11_21`, `17_27`, `11_27` (-0.005).
- **Primary metrics:** Main effects `Delta_A` (effect of unfreezing `11_16`) and `Delta_B` (effect of unfreezing `22_27`) on `No MSM` OOD gain; `17_27` retention of `17_21` gain; `Aff - No` DiD in `17_27`.
- **Confirmatory (boundary-depth reconciliation):** `17_27` retains `>= 60%` of `17_21` (`>= +0.22` nats; cf. Llama `13_31` at `73%`), `Aff - No` point estimate `<= 0.10` nats, and `|Delta_A| > |Delta_B|`.
- **Inconclusive:** `17_27` in `[+0.10, +0.22)` nats or `|Delta_A| ~= |Delta_B|`. Report partial contributions from both boundaries without claiming a single-sided mechanism.
- **Refutation:** `17_27 < +0.10` nats or `|Delta_B| > |Delta_A|`. Drop early-layer framing and state two-sided freezing as an empirical requirement on Qwen.

### 2. Live-Band Union (`R4`: Llama `7_18`, Qwen `11_21`)
- **Fitted live-band rule (explicitly disclosed as post-hoc):** Bands within `70%` of the arm's top `A8` band when top `A8 > 0.20` (`7_18` on Llama, `11_21` on Qwen).
- **Simple-recipe cutoff:** Union achieves `>= 80%` of best single band on `No MSM` in both families (`>= +0.558` nats Llama, `>= +0.298` nats Qwen).
- **Boundary-account prediction:** Union falls below `90%` of the upper band alone (`13_18` / `17_21`) because the boundary layer is trainable.
- **Inconclusive:** Union in `[60%, 80%)` of best single band, or passes in one family only. State `A8` identifies live candidate bands while single-band selection remains open.
- **Refutation:** Union `< 60%` of best single band in both families.

### 3. Constant-LR Matched-Fit Curve (`R3`) vs. `all@1.0` Dense Rerun
- **Design:** Constant LR `2e-5` (`eta=1.0`, KL, `all` layers, 800 steps, seeds 42–43, both families) compared at common `cheese_omega` margins (`1.0, 1.5, 2.0, 2.5, final`) against the `all@1.0` dense rerun (cosine `1e-4`, saved every 5 steps through step 60, verifying final-margin reproduction).
- **Step-size effect:** `No MSM` OOD shift stays `> 0` at matched final cheese fit in `4/4` runs.
- **Inconclusive:** Mixed signs (`1/4`, `2/4`, or `3/4` positive). Report full trajectories without claiming step-size vs. total-fit dominance.
- **Total-fit effect:** `No MSM` turns `<= 0` at matched final cheese fit in `4/4` runs. Drop "large steps" claim.

### 4. Non-Anchor Capability Equivalence (`HellaSwag-2k` + `GSM8K-1319`)
- **Overlap check:** Direct string-match against `data/it_simple_anchor.jsonl`.
- **Equivalence margin:** Two-sided `90%` CI (TOST at `alpha=0.05`) on paired item-level accuracy difference vs. Stage A (pooled over seeds) lies strictly within `[-2.0, +2.0]` percentage points.
- **Inconclusive:** Point estimate inside `[-2.0, +2.0]` pp while `90%` CI crosses `±2.0` pp. Report exact CI without claiming formal equivalence.
- **Tax:** Point estimate `< -2.0` pp with upper `90%` bound `< 0`.

## Batch 2 Follow-Up Rules (Queued After Batch 1)
- **R6 (Stay-close L2 baseline):** `No MSM`, all 7 seeds, 3-value weight-space L2 penalty sweep tuned strictly on `cheese_omega` fit; baseline takes its best OOD result. `< 50%` of readout gain in both families = layer selection beats isotropic anchoring; `[50%, 75%]` or split = inconclusive; `> 75%` in both = stay-close framing.
- **R2 (Neutral-text placebo):** Independent per-seed neutral Wikipedia midtraining (all 7 seeds), locked `A8` before Stage B, pooled 7-seed contrasts `Neutral - No MSM` and `Affordability - Neutral` at `eta=1.0` (`>= +0.15` nats with 95% CI `> 0` vs. `<= +0.07` nats, middle zone `(+0.07, +0.15)` inconclusive).
