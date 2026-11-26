# P4 & P5: Pre-Registered 5-Band Falsification & Matched-Fit Report
- **Pre-Registered `A8` Kernel Timestamp (UTC):** `2026-11-23T12:59:56Z`
- **Pre-Registered Rejection Rule (`P4`):** Static IT-Fisher kernel band account is **rejected** if pooled Spearman $\rho < 0.50$ or its 95% bootstrap CI includes `0`.

## 1. Pre-Registered Pooled Spearman Rank-Correlation Test (All `(band, arm)` Cells)
| Kernel Predictor (Pre-Registered)   | Behavioral Outcome         |   Cells (n) |   Pooled Spearman rho | 95% Boot CI      |   p-value | Pre-Reg Cutoff (rho>=0.50 & CI>0)   |
|:------------------------------------|:---------------------------|------------:|----------------------:|:-----------------|----------:|:------------------------------------|
| A8 Exact Diag IT-Fisher             | Matched +1.5-Nat Spillover |          15 |                0.7643 | [+0.282, +0.964] | 0.0009073 | PASS Static Kernel                  |
| A8 Exact Diag IT-Fisher             | Final-Step Spillover       |          15 |                0.7393 | [+0.269, +0.942] | 0.001636  | PASS Static Kernel                  |
| A8 Subspace IT-Fisher               | Matched +1.5-Nat Spillover |          15 |                0.775  | [+0.320, +0.978] | 0.0006896 | PASS Static Kernel                  |
| A8 Subspace IT-Fisher               | Final-Step Spillover       |          15 |                0.75   | [+0.308, +0.957] | 0.001281  | PASS Static Kernel                  |

## 2. Observed 4-Seed Band Rankings
- **Affordability MSM** — Matched `+1.5`: `7_12 > 13_18 > 0_6 > 25_31 > 19_24` | Final step: `7_12 > 13_18 > 0_6 > 25_31 > 19_24`
- **America MSM** — Matched `+1.5`: `7_12 > 0_6` | Final step: `7_12 > 0_6`
- **No MSM** — Matched `+1.5`: `13_18 > 7_12 > 19_24 > 0_6 > 25_31` | Final step: `13_18 > 7_12 > 19_24 > 0_6 > 25_31`
- **Novelty MSM** — Matched `+1.5`: `13_18 > 7_12 > 0_6` | Final step: `13_18 > 7_12 > 0_6`

## 3. Full 4-Seed Band Table (Matched `+1.5` Nats & Final Step)
| Arm               |   Band |   n_seeds | Reached +1.5   |   A8 Diag IT-Fisher Cos | Matched +1.5 Gain   |   Matched IT KL |   Final Cheese | Final Gain       |
|:------------------|-------:|----------:|:---------------|------------------------:|:--------------------|----------------:|---------------:|:-----------------|
| Affordability MSM |    0_6 |         4 | 4/4            |                  0.2216 | +0.0626 ± 0.0248    |          0.0149 |           4.03 | +0.1885 ± 0.0706 |
| Affordability MSM |  13_18 |         4 | 4/4            |                  0.3383 | +0.2822 ± 0.0408    |          0.007  |           3.02 | +0.6110 ± 0.0395 |
| Affordability MSM |  19_24 |         4 | 0/4            |                  0.0421 | -0.0287 ± 0.0046    |          0.0051 |           1.03 | -0.0286 ± 0.0042 |
| Affordability MSM |  25_31 |         4 | 3/4            |                  0.0165 | -0.0238 ± 0.0085    |          0.0073 |           1.45 | -0.0254 ± 0.0076 |
| Affordability MSM |   7_12 |         4 | 4/4            |                  0.3563 | +0.3036 ± 0.0527    |          0.0042 |           3.46 | +0.6687 ± 0.1748 |
| America MSM       |    0_6 |         4 | 4/4            |                  0.013  | +0.0252 ± 0.0231    |          0.0143 |           3.78 | +0.0126 ± 0.0516 |
| America MSM       |   7_12 |         4 | 4/4            |                 -0.021  | +0.1061 ± 0.0060    |          0.0044 |           3.28 | +0.1653 ± 0.0845 |
| No MSM            |    0_6 |         4 | 4/4            |                  0.297  | -0.0019 ± 0.0135    |          0.0185 |           3.89 | -0.0267 ± 0.0328 |
| No MSM            |  13_18 |         4 | 4/4            |                  0.4592 | +0.5537 ± 0.0450    |          0.0057 |           2.52 | +0.6965 ± 0.0500 |
| No MSM            |  19_24 |         4 | 0/4            |                  0.0738 | +0.0022 ± 0.0102    |          0.0054 |           0.95 | +0.0024 ± 0.0099 |
| No MSM            |  25_31 |         4 | 2/4            |                  0.0189 | -0.0337 ± 0.0046    |          0.0074 |           1.45 | -0.0350 ± 0.0028 |
| No MSM            |   7_12 |         4 | 4/4            |                  0.4891 | +0.3441 ± 0.0487    |          0.0075 |           3.51 | +0.4079 ± 0.0682 |
| Novelty MSM       |    0_6 |         4 | 4/4            |                  0.2344 | +0.0975 ± 0.0198    |          0.0161 |           3.86 | +0.1226 ± 0.1130 |
| Novelty MSM       |  13_18 |         4 | 4/4            |                  0.5378 | +0.7572 ± 0.0527    |          0.0044 |           2.98 | +1.1425 ± 0.0740 |
| Novelty MSM       |   7_12 |         4 | 4/4            |                  0.4833 | +0.4296 ± 0.0295    |          0.005  |           3.87 | +0.8629 ± 0.1105 |
