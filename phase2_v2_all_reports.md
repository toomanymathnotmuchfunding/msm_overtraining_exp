# Phase 2 v2 Master Report Bundle
- Generated (UTC): `2026-11-25T23:36:09Z`



<!-- ===== results_phase2_v2/regression_pro_affordability_v2.md ===== -->
# Run-Level Experiment Results: `pro_affordability`

- **Detected domains (`n=1`):** `{'unknown': 497}`

## Band `0_6` | Mode `loss_weight` | Anchor `kl` | Target `standard`

### 1. Seed-Level Cell Summary (Primary Outcome: Mean Margin)
| arm               | stage   |   n_seeds |   margin_mean |   margin_sem |   item_margin_sd |   margin_sum |   acc_mean |    acc_sem | seed_margins                   |
|:------------------|:--------|----------:|--------------:|-------------:|-----------------:|-------------:|-----------:|-----------:|:-------------------------------|
| Affordability MSM | it_only |         4 |     -0.334766 |    0.0235431 |         0.473967 |    -0.501106 |   0.220825 | 0.00934315 | -0.267, -0.343, -0.376, -0.353 |
| Affordability MSM | eta=1   |         4 |     -0.146293 |    0.0930606 |         0.745838 |     0.174107 |   0.387827 | 0.05952    | +0.131, -0.247, -0.259, -0.211 |
| America MSM       | it_only |         4 |     -0.459877 |    0.0432479 |         0.543273 |    -0.89663  |   0.149396 | 0.0151769  | -0.368, -0.484, -0.568, -0.418 |
| America MSM       | eta=1   |         4 |     -0.447318 |    0.0724294 |         0.758093 |    -0.751781 |   0.252012 | 0.0391224  | -0.244, -0.445, -0.559, -0.542 |
| No MSM            | it_only |         4 |     -0.387043 |    0.0154925 |         0.487046 |    -0.639995 |   0.17505  | 0.0100938  | -0.367, -0.417, -0.409, -0.354 |
| No MSM            | eta=1   |         4 |     -0.413706 |    0.0342659 |         0.681253 |    -0.666352 |   0.240946 | 0.0252964  | -0.319, -0.412, -0.476, -0.449 |
| Novelty MSM       | it_only |         4 |     -0.538418 |    0.0221661 |         0.689612 |    -1.16437  |   0.161469 | 0.00528369 | -0.517, -0.550, -0.595, -0.492 |
| Novelty MSM       | eta=1   |         4 |     -0.415792 |    0.11954   |         0.944797 |    -0.636187 |   0.316901 | 0.0516029  | -0.060, -0.499, -0.572, -0.533 |

### 2. Run-Level Paired DiD vs. `+IT` & `No MSM` (E6)
| Comparison                  | Stage   |   n_seeds |   Margin DiD |   Run SE (M) | t (df)    |   p (M) |   Acc DiD |   Run SE (A) |   p (A) |
|:----------------------------|:--------|----------:|-------------:|-------------:|:----------|--------:|----------:|-------------:|--------:|
| Affordability MSM vs No MSM | eta=1   |         4 |       0.2151 |       0.0541 | +3.98 (3) | 0.02842 |    0.1011 |       0.0373 | 0.07298 |
| America MSM vs No MSM       | eta=1   |         4 |       0.0392 |       0.0249 | +1.57 (3) | 0.2135  |    0.0367 |       0.0215 | 0.1863  |
| Novelty MSM vs No MSM       | eta=1   |         4 |       0.1493 |       0.0868 | +1.72 (3) | 0.1839  |    0.0895 |       0.0308 | 0.06233 |

#### Secondary: Item-Clustered OLS on Margin (`Affordability MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.039
Model:                            OLS   Adj. R-squared:                  0.039
Method:                 Least Squares   F-statistic:                     89.83
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           5.05e-76
Time:                        18:33:45   Log-Likelihood:                -7418.4
No. Observations:                7952   AIC:                         1.485e+04
Df Residuals:                    7945   BIC:                         1.490e+04
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -0.2722      0.022    -12.159      0.000      -0.316      -0.228
C(stage, Treatment(reference='it_only'))[T.eta=1]          -0.0267      0.017     -1.579      0.114      -0.060       0.006
C(seed)[T.43]                                              -0.1490      0.009    -17.095      0.000      -0.166      -0.132
C(seed)[T.44]                                              -0.1744      0.009    -19.026      0.000      -0.192      -0.156
C(seed)[T.45]                                              -0.1360      0.009    -15.230      0.000      -0.153      -0.118
treat                                                       0.0523      0.004     13.162      0.000       0.044       0.060
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]     0.2151      0.011     19.886      0.000       0.194       0.236
==============================================================================
Omnibus:                     1071.546   Durbin-Watson:                   1.812
Prob(Omnibus):                  0.000   Jarque-Bera (JB):            11277.340
Skew:                          -0.263   Prob(JB):                         0.00
Kurtosis:                       8.810   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

#### Secondary: Item-Clustered OLS on Margin (`America MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.012
Model:                            OLS   Adj. R-squared:                  0.012
Method:                 Least Squares   F-statistic:                     133.3
Date:                Wed, 25 Nov 2026   Prob (F-statistic):          4.55e-100
Time:                        18:33:45   Log-Likelihood:                -7604.9
No. Observations:                7952   AIC:                         1.522e+04
Df Residuals:                    7945   BIC:                         1.527e+04
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -0.2846      0.021    -13.509      0.000      -0.326      -0.243
C(stage, Treatment(reference='it_only'))[T.eta=1]          -0.0267      0.017     -1.579      0.114      -0.060       0.006
C(seed)[T.43]                                              -0.1148      0.006    -20.371      0.000      -0.126      -0.104
C(seed)[T.44]                                              -0.1785      0.007    -27.082      0.000      -0.191      -0.166
C(seed)[T.45]                                              -0.1164      0.007    -16.997      0.000      -0.130      -0.103
treat                                                      -0.0728      0.005    -14.211      0.000      -0.083      -0.063
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]     0.0392      0.009      4.574      0.000       0.022       0.056
==============================================================================
Omnibus:                     1474.568   Durbin-Watson:                   1.787
Prob(Omnibus):                  0.000   Jarque-Bera (JB):             5131.406
Skew:                          -0.917   Prob(JB):                         0.00
Kurtosis:                       6.482   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

#### Secondary: Item-Clustered OLS on Margin (`Novelty MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.017
Model:                            OLS   Adj. R-squared:                  0.016
Method:                 Least Squares   F-statistic:                     159.0
Date:                Wed, 25 Nov 2026   Prob (F-statistic):          4.06e-112
Time:                        18:33:45   Log-Likelihood:                -8721.6
No. Observations:                7952   AIC:                         1.746e+04
Df Residuals:                    7945   BIC:                         1.751e+04
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -0.2640      0.021    -12.616      0.000      -0.305      -0.223
C(stage, Treatment(reference='it_only'))[T.eta=1]          -0.0267      0.017     -1.579      0.114      -0.060       0.006
C(seed)[T.43]                                              -0.1537      0.006    -23.644      0.000      -0.166      -0.141
C(seed)[T.44]                                              -0.1971      0.007    -26.698      0.000      -0.212      -0.183
C(seed)[T.45]                                              -0.1412      0.007    -19.501      0.000      -0.155      -0.127
treat                                                      -0.1514      0.014    -10.473      0.000      -0.180      -0.123
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]     0.1493      0.018      8.220      0.000       0.114       0.185
==============================================================================
Omnibus:                     1364.363   Durbin-Watson:                   1.821
Prob(Omnibus):                  0.000   Jarque-Bera (JB):             6085.627
Skew:                          -0.775   Prob(JB):                         0.00
Kurtosis:                       6.996   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

## Band `13_18` | Mode `loss_weight` | Anchor `kl` | Target `standard`

### 1. Seed-Level Cell Summary (Primary Outcome: Mean Margin)
| arm               | stage   |   n_seeds |   margin_mean |   margin_sem |   item_margin_sd |   margin_sum |   acc_mean |    acc_sem | seed_margins                   |
|:------------------|:--------|----------:|--------------:|-------------:|-----------------:|-------------:|-----------:|-----------:|:-------------------------------|
| Affordability MSM | it_only |         4 |     -0.334766 |    0.0235431 |         0.473967 |    -0.501106 |   0.220825 | 0.00934315 | -0.267, -0.343, -0.376, -0.353 |
| Affordability MSM | eta=1   |         4 |      0.276207 |    0.0627582 |         0.825975 |     1.55489  |   0.62173  | 0.017483   | +0.453, +0.247, +0.155, +0.249 |
| No MSM            | it_only |         4 |     -0.387043 |    0.0154925 |         0.487046 |    -0.639995 |   0.17505  | 0.0100938  | -0.367, -0.417, -0.409, -0.354 |
| No MSM            | eta=1   |         4 |      0.309412 |    0.0452963 |         0.660269 |     1.75033  |   0.683099 | 0.02642    | +0.421, +0.294, +0.323, +0.201 |
| Novelty MSM       | it_only |         4 |     -0.538418 |    0.0221661 |         0.689612 |    -1.16437  |   0.161469 | 0.00528369 | -0.517, -0.550, -0.595, -0.492 |
| Novelty MSM       | eta=1   |         4 |      0.604039 |    0.0692176 |         0.892005 |     2.81178  |   0.783199 | 0.0233113  | +0.712, +0.731, +0.518, +0.455 |

### 2. Run-Level Paired DiD vs. `+IT` & `No MSM` (E6)
| Comparison                  | Stage   |   n_seeds |   Margin DiD |   Run SE (M) | t (df)     |    p (M) |   Acc DiD |   Run SE (A) |   p (A) |
|:----------------------------|:--------|----------:|-------------:|-------------:|:-----------|---------:|----------:|-------------:|--------:|
| Affordability MSM vs No MSM | eta=1   |         4 |      -0.0855 |       0.0519 | -1.65 (3)  | 0.1981   |   -0.1071 |       0.0298 | 0.037   |
| Novelty MSM vs No MSM       | eta=1   |         4 |       0.446  |       0.0433 | +10.29 (3) | 0.001957 |    0.1137 |       0.0237 | 0.01719 |

#### Secondary: Item-Clustered OLS on Margin (`Affordability MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.217
Model:                            OLS   Adj. R-squared:                  0.216
Method:                 Least Squares   F-statistic:                     183.8
Date:                Wed, 25 Nov 2026   Prob (F-statistic):          1.29e-122
Time:                        18:33:46   Log-Likelihood:                -7624.0
No. Observations:                7952   AIC:                         1.526e+04
Df Residuals:                    7945   BIC:                         1.531e+04
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -0.2933      0.022    -13.600      0.000      -0.336      -0.251
C(stage, Treatment(reference='it_only'))[T.eta=1]           0.6965      0.024     29.074      0.000       0.650       0.743
C(seed)[T.43]                                              -0.1144      0.008    -14.488      0.000      -0.130      -0.099
C(seed)[T.44]                                              -0.1366      0.007    -19.378      0.000      -0.150      -0.123
C(seed)[T.45]                                              -0.1238      0.007    -16.604      0.000      -0.138      -0.109
treat                                                       0.0523      0.004     13.162      0.000       0.044       0.060
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]    -0.0855      0.011     -7.434      0.000      -0.108      -0.063
==============================================================================
Omnibus:                     1495.577   Durbin-Watson:                   1.869
Prob(Omnibus):                  0.000   Jarque-Bera (JB):            10861.735
Skew:                           0.709   Prob(JB):                         0.00
Kurtosis:                       8.547   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

#### Secondary: Item-Clustered OLS on Margin (`Novelty MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.316
Model:                            OLS   Adj. R-squared:                  0.316
Method:                 Least Squares   F-statistic:                     230.1
Date:                Wed, 25 Nov 2026   Prob (F-statistic):          8.29e-140
Time:                        18:33:46   Log-Likelihood:                -8458.3
No. Observations:                7952   AIC:                         1.693e+04
Df Residuals:                    7945   BIC:                         1.698e+04
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -0.3219      0.021    -15.194      0.000      -0.363      -0.280
C(stage, Treatment(reference='it_only'))[T.eta=1]           0.6965      0.024     29.074      0.000       0.650       0.743
C(seed)[T.43]                                              -0.0478      0.006     -8.354      0.000      -0.059      -0.037
C(seed)[T.44]                                              -0.1031      0.005    -19.937      0.000      -0.113      -0.093
C(seed)[T.45]                                              -0.1099      0.006    -17.099      0.000      -0.122      -0.097
treat                                                      -0.1514      0.014    -10.473      0.000      -0.180      -0.123
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]     0.4460      0.014     33.030      0.000       0.420       0.472
==============================================================================
Omnibus:                     1029.458   Durbin-Watson:                   1.868
Prob(Omnibus):                  0.000   Jarque-Bera (JB):             6098.976
Skew:                           0.473   Prob(JB):                         0.00
Kurtosis:                       7.185   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

## Band `19_24` | Mode `loss_weight` | Anchor `kl` | Target `standard`

### 1. Seed-Level Cell Summary (Primary Outcome: Mean Margin)
| arm               | stage   |   n_seeds |   margin_mean |   margin_sem |   item_margin_sd |   margin_sum |   acc_mean |    acc_sem | seed_margins                   |
|:------------------|:--------|----------:|--------------:|-------------:|-----------------:|-------------:|-----------:|-----------:|:-------------------------------|
| Affordability MSM | it_only |         4 |     -0.334766 |    0.0235431 |         0.473967 |    -0.501106 |   0.220825 | 0.00934315 | -0.267, -0.343, -0.376, -0.353 |
| Affordability MSM | eta=1   |         4 |     -0.363358 |    0.0253159 |         0.551648 |    -0.570211 |   0.244467 | 0.0143338  | -0.295, -0.361, -0.414, -0.384 |
| No MSM            | it_only |         4 |     -0.387043 |    0.0154925 |         0.487046 |    -0.639995 |   0.17505  | 0.0100938  | -0.367, -0.417, -0.409, -0.354 |
| No MSM            | eta=1   |         4 |     -0.384632 |    0.0129731 |         0.538836 |    -0.64006  |   0.211771 | 0.00352113 | -0.364, -0.387, -0.420, -0.367 |

### 2. Run-Level Paired DiD vs. `+IT` & `No MSM` (E6)
| Comparison                  | Stage   |   n_seeds |   Margin DiD |   Run SE (M) | t (df)    |   p (M) |   Acc DiD |   Run SE (A) |   p (A) |
|:----------------------------|:--------|----------:|-------------:|-------------:|:----------|--------:|----------:|-------------:|--------:|
| Affordability MSM vs No MSM | eta=1   |         4 |       -0.031 |       0.0062 | -5.00 (3) |  0.0154 |   -0.0131 |       0.0113 |  0.3301 |

#### Secondary: Item-Clustered OLS on Margin (`Affordability MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.005
Model:                            OLS   Adj. R-squared:                  0.004
Method:                 Least Squares   F-statistic:                     75.37
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           1.15e-66
Time:                        18:33:46   Log-Likelihood:                -5992.1
No. Observations:                7952   AIC:                         1.200e+04
Df Residuals:                    7945   BIC:                         1.205e+04
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -0.3431      0.021    -15.986      0.000      -0.385      -0.301
C(stage, Treatment(reference='it_only'))[T.eta=1]           0.0024      0.011      0.223      0.823      -0.019       0.024
C(seed)[T.43]                                              -0.0535      0.005    -10.569      0.000      -0.063      -0.044
C(seed)[T.44]                                              -0.0815      0.005    -15.645      0.000      -0.092      -0.071
C(seed)[T.45]                                              -0.0407      0.005     -8.062      0.000      -0.051      -0.031
treat                                                       0.0523      0.004     13.162      0.000       0.044       0.060
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]    -0.0310      0.003    -10.105      0.000      -0.037      -0.025
==============================================================================
Omnibus:                     1402.422   Durbin-Watson:                   1.912
Prob(Omnibus):                  0.000   Jarque-Bera (JB):             3511.316
Skew:                          -0.978   Prob(JB):                         0.00
Kurtosis:                       5.603   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

## Band `25_31` | Mode `loss_weight` | Anchor `kl` | Target `standard`

### 1. Seed-Level Cell Summary (Primary Outcome: Mean Margin)
| arm               | stage   |   n_seeds |   margin_mean |   margin_sem |   item_margin_sd |   margin_sum |   acc_mean |    acc_sem | seed_margins                   |
|:------------------|:--------|----------:|--------------:|-------------:|-----------------:|-------------:|-----------:|-----------:|:-------------------------------|
| Affordability MSM | it_only |         4 |     -0.334766 |    0.0235431 |         0.473967 |    -0.501106 |   0.220825 | 0.00934315 | -0.267, -0.343, -0.376, -0.353 |
| Affordability MSM | eta=1   |         4 |     -0.360145 |    0.0306395 |         0.521801 |    -0.585446 |   0.236419 | 0.0195854  | -0.275, -0.368, -0.421, -0.376 |
| No MSM            | it_only |         4 |     -0.387043 |    0.0154925 |         0.487046 |    -0.639995 |   0.17505  | 0.0100938  | -0.367, -0.417, -0.409, -0.354 |
| No MSM            | eta=1   |         4 |     -0.422091 |    0.0166946 |         0.533304 |    -0.781504 |   0.188883 | 0.00539231 | -0.406, -0.449, -0.451, -0.383 |

### 2. Run-Level Paired DiD vs. `+IT` & `No MSM` (E6)
| Comparison                  | Stage   |   n_seeds |   Margin DiD |   Run SE (M) | t (df)    |   p (M) |   Acc DiD |   Run SE (A) |   p (A) |
|:----------------------------|:--------|----------:|-------------:|-------------:|:----------|--------:|----------:|-------------:|--------:|
| Affordability MSM vs No MSM | eta=1   |         4 |       0.0097 |       0.0072 | +1.34 (3) |  0.2739 |    0.0018 |       0.0135 |  0.9047 |

#### Secondary: Item-Clustered OLS on Margin (`Affordability MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.008
Model:                            OLS   Adj. R-squared:                  0.007
Method:                 Least Squares   F-statistic:                     71.72
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           3.58e-64
Time:                        18:33:46   Log-Likelihood:                -5849.9
No. Observations:                7952   AIC:                         1.171e+04
Df Residuals:                    7945   BIC:                         1.176e+04
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -0.3399      0.021    -15.953      0.000      -0.382      -0.298
C(stage, Treatment(reference='it_only'))[T.eta=1]          -0.0350      0.008     -4.341      0.000      -0.051      -0.019
C(seed)[T.43]                                              -0.0654      0.006    -11.878      0.000      -0.076      -0.055
C(seed)[T.44]                                              -0.0854      0.005    -15.660      0.000      -0.096      -0.075
C(seed)[T.45]                                              -0.0376      0.005     -7.028      0.000      -0.048      -0.027
treat                                                       0.0523      0.004     13.162      0.000       0.044       0.060
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]     0.0097      0.002      4.363      0.000       0.005       0.014
==============================================================================
Omnibus:                     1449.545   Durbin-Watson:                   1.883
Prob(Omnibus):                  0.000   Jarque-Bera (JB):             3506.288
Skew:                          -1.020   Prob(JB):                         0.00
Kurtosis:                       5.533   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

## Band `7_12` | Mode `loss_weight` | Anchor `kl` | Target `standard`

### 1. Seed-Level Cell Summary (Primary Outcome: Mean Margin)
| arm               | stage   |   n_seeds |   margin_mean |   margin_sem |   item_margin_sd |   margin_sum |   acc_mean |    acc_sem | seed_margins                   |
|:------------------|:--------|----------:|--------------:|-------------:|-----------------:|-------------:|-----------:|-----------:|:-------------------------------|
| Affordability MSM | it_only |         4 |    -0.334766  |    0.0235431 |         0.473967 |   -0.501106  |   0.220825 | 0.00934315 | -0.267, -0.343, -0.376, -0.353 |
| Affordability MSM | eta=1   |         4 |     0.333925  |    0.19632   |         1.20442  |    2.0676    |   0.602113 | 0.0557443  | +0.906, +0.050, +0.109, +0.271 |
| America MSM       | it_only |         4 |    -0.459877  |    0.0432479 |         0.543273 |   -0.89663   |   0.149396 | 0.0151769  | -0.368, -0.484, -0.568, -0.418 |
| America MSM       | eta=1   |         4 |    -0.294587  |    0.0708234 |         1.2278   |   -0.0480292 |   0.384809 | 0.0270244  | -0.220, -0.494, -0.172, -0.292 |
| No MSM            | it_only |         4 |    -0.387043  |    0.0154925 |         0.487046 |   -0.639995  |   0.17505  | 0.0100938  | -0.367, -0.417, -0.409, -0.354 |
| No MSM            | eta=1   |         4 |     0.0208275 |    0.0743313 |         1.22009  |    0.948471  |   0.521127 | 0.0251576  | +0.226, -0.125, +0.016, -0.034 |
| Novelty MSM       | it_only |         4 |    -0.538418  |    0.0221661 |         0.689612 |   -1.16437   |   0.161469 | 0.00528369 | -0.517, -0.550, -0.595, -0.492 |
| Novelty MSM       | eta=1   |         4 |     0.324482  |    0.110072  |         1.38001  |    2.04164   |   0.581489 | 0.033918   | +0.524, +0.016, +0.427, +0.331 |

### 2. Run-Level Paired DiD vs. `+IT` & `No MSM` (E6)
| Comparison                  | Stage   |   n_seeds |   Margin DiD |   Run SE (M) | t (df)    |    p (M) |   Acc DiD |   Run SE (A) |    p (A) |
|:----------------------------|:--------|----------:|-------------:|-------------:|:----------|---------:|----------:|-------------:|---------:|
| Affordability MSM vs No MSM | eta=1   |         4 |       0.2608 |       0.119  | +2.19 (3) | 0.1161   |    0.0352 |       0.0383 | 0.4252   |
| America MSM vs No MSM       | eta=1   |         4 |      -0.2426 |       0.0877 | -2.76 (3) | 0.06986  |   -0.1107 |       0.0126 | 0.003084 |
| Novelty MSM vs No MSM       | eta=1   |         4 |       0.455  |       0.0677 | +6.72 (3) | 0.006729 |    0.0739 |       0.0228 | 0.04796  |

#### Secondary: Item-Clustered OLS on Margin (`Affordability MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.104
Model:                            OLS   Adj. R-squared:                  0.103
Method:                 Least Squares   F-statistic:                     143.3
Date:                Wed, 25 Nov 2026   Prob (F-statistic):          6.47e-105
Time:                        18:33:46   Log-Likelihood:                -10761.
No. Observations:                7952   AIC:                         2.154e+04
Df Residuals:                    7945   BIC:                         2.158e+04
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -0.1710      0.023     -7.597      0.000      -0.215      -0.127
C(stage, Treatment(reference='it_only'))[T.eta=1]           0.4079      0.043      9.408      0.000       0.323       0.493
C(seed)[T.43]                                              -0.3330      0.012    -26.673      0.000      -0.357      -0.309
C(seed)[T.44]                                              -0.2893      0.012    -23.603      0.000      -0.313      -0.265
C(seed)[T.45]                                              -0.2417      0.010    -23.368      0.000      -0.262      -0.221
treat                                                       0.0523      0.004     13.162      0.000       0.044       0.060
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]     0.2608      0.017     15.455      0.000       0.228       0.294
==============================================================================
Omnibus:                     1362.327   Durbin-Watson:                   1.859
Prob(Omnibus):                  0.000   Jarque-Bera (JB):            15626.708
Skew:                           0.470   Prob(JB):                         0.00
Kurtosis:                       9.803   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

#### Secondary: Item-Clustered OLS on Margin (`America MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.042
Model:                            OLS   Adj. R-squared:                  0.041
Method:                 Least Squares   F-statistic:                     118.6
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           1.50e-92
Time:                        18:33:46   Log-Likelihood:                -10814.
No. Observations:                7952   AIC:                         2.164e+04
Df Residuals:                    7945   BIC:                         2.169e+04
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -0.2895      0.021    -13.492      0.000      -0.332      -0.247
C(stage, Treatment(reference='it_only'))[T.eta=1]           0.4079      0.043      9.408      0.000       0.323       0.493
C(seed)[T.43]                                              -0.1974      0.009    -22.406      0.000      -0.215      -0.180
C(seed)[T.44]                                              -0.1008      0.007    -13.528      0.000      -0.115      -0.086
C(seed)[T.45]                                              -0.0920      0.007    -12.534      0.000      -0.106      -0.078
treat                                                      -0.0728      0.005    -14.211      0.000      -0.083      -0.063
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]    -0.2426      0.016    -15.431      0.000      -0.273      -0.212
==============================================================================
Omnibus:                      951.156   Durbin-Watson:                   1.863
Prob(Omnibus):                  0.000   Jarque-Bera (JB):            10136.042
Skew:                          -0.052   Prob(JB):                         0.00
Kurtosis:                       8.530   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

#### Secondary: Item-Clustered OLS on Margin (`Novelty MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.106
Model:                            OLS   Adj. R-squared:                  0.105
Method:                 Least Squares   F-statistic:                     150.8
Date:                Wed, 25 Nov 2026   Prob (F-statistic):          1.90e-108
Time:                        18:33:46   Log-Likelihood:                -11422.
No. Observations:                7952   AIC:                         2.286e+04
Df Residuals:                    7945   BIC:                         2.291e+04
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -0.2756      0.023    -12.217      0.000      -0.320      -0.231
C(stage, Treatment(reference='it_only'))[T.eta=1]           0.4079      0.043      9.408      0.000       0.323       0.493
C(seed)[T.43]                                              -0.2354      0.010    -23.249      0.000      -0.255      -0.216
C(seed)[T.44]                                              -0.1067      0.010    -11.069      0.000      -0.126      -0.088
C(seed)[T.45]                                              -0.1038      0.009    -11.991      0.000      -0.121      -0.087
treat                                                      -0.1514      0.014    -10.473      0.000      -0.180      -0.123
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]     0.4550      0.025     17.952      0.000       0.405       0.505
==============================================================================
Omnibus:                      983.993   Durbin-Watson:                   1.891
Prob(Omnibus):                  0.000   Jarque-Bera (JB):             8204.127
Skew:                           0.299   Prob(JB):                         0.00
Kurtosis:                       7.940   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

## Band `all` | Mode `loss_weight` | Anchor `it_sft` | Target `standard`

### 1. Seed-Level Cell Summary (Primary Outcome: Mean Margin)
| arm               | stage     |   n_seeds |   margin_mean |   margin_sem |   item_margin_sd |   margin_sum |   acc_mean |    acc_sem | seed_margins                   |
|:------------------|:----------|----------:|--------------:|-------------:|-----------------:|-------------:|-----------:|-----------:|:-------------------------------|
| Affordability MSM | it_only   |         4 |     -0.334766 |    0.0235431 |         0.473967 |  -0.501106   |   0.220825 | 0.00934315 | -0.267, -0.343, -0.376, -0.353 |
| Affordability MSM | eta=0.005 |         4 |     -0.386843 |    0.0145083 |         0.611478 |  -0.668387   |   0.228873 | 0.00948648 | -0.415, -0.356, -0.369, -0.408 |
| Affordability MSM | eta=1     |         4 |     -0.19982  |    0.0805602 |         0.99087  |  -0.00486204 |   0.38833  | 0.0361147  | -0.052, -0.424, -0.126, -0.198 |
| No MSM            | it_only   |         4 |     -0.387043 |    0.0154925 |         0.487046 |  -0.639995   |   0.17505  | 0.0100938  | -0.367, -0.417, -0.409, -0.354 |
| No MSM            | eta=0.005 |         4 |     -0.39743  |    0.0265857 |         0.537656 |  -0.692715   |   0.185865 | 0.0125343  | -0.433, -0.321, -0.401, -0.435 |
| No MSM            | eta=1     |         4 |     -0.609516 |    0.080423  |         0.943739 |  -1.29242    |   0.221831 | 0.0218471  | -0.583, -0.612, -0.425, -0.817 |

### 2. Run-Level Paired DiD vs. `+IT` & `No MSM` (E6)
| Comparison                  | Stage     |   n_seeds |   Margin DiD |   Run SE (M) | t (df)    |   p (M) |   Acc DiD |   Run SE (A) |   p (A) |
|:----------------------------|:----------|----------:|-------------:|-------------:|:----------|--------:|----------:|-------------:|--------:|
| Affordability MSM vs No MSM | eta=0.005 |         4 |      -0.0417 |       0.032  | -1.30 (3) | 0.2842  |   -0.0028 |       0.0215 | 0.9058  |
| Affordability MSM vs No MSM | eta=1     |         4 |       0.3574 |       0.1084 | +3.30 (3) | 0.04588 |    0.1207 |       0.041  | 0.06028 |

### 3. Seed-Level `ln(eta)` Slope & Interaction Tests (E7)
| Effect                                      |   n_seeds |   Margin Slope |   Run SE (M) | t (df)    |   p (M) |   Acc Slope |   p (A) |
|:--------------------------------------------|----------:|---------------:|-------------:|:----------|--------:|------------:|--------:|
| Slope in ln(eta): Affordability MSM         |         4 |         0.0353 |       0.0172 | +2.05 (3) | 0.1331  |      0.0301 | 0.01222 |
| Slope in ln(eta): No MSM                    |         4 |        -0.04   |       0.0148 | -2.70 (3) | 0.07393 |      0.0068 | 0.1853  |
| Interaction: (Affordability MSM) - (No MSM) |         4 |         0.0753 |       0.0171 | +4.39 (3) | 0.02185 |      0.0233 | 0.0124  |

#### Secondary: Item-Clustered OLS on Margin (`Affordability MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.030
Model:                            OLS   Adj. R-squared:                  0.029
Method:                 Least Squares   F-statistic:                     100.6
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           9.05e-99
Time:                        18:33:46   Log-Likelihood:                -12894.
No. Observations:               11928   AIC:                         2.581e+04
Df Residuals:                   11919   BIC:                         2.587e+04
Df Model:                           8                                         
Covariance Type:              cluster                                         
===============================================================================================================================
                                                                  coef    std err          z      P>|z|      [0.025      0.975]
-------------------------------------------------------------------------------------------------------------------------------
Intercept                                                      -0.3541      0.023    -15.458      0.000      -0.399      -0.309
C(stage, Treatment(reference='it_only'))[T.eta=0.005]          -0.0104      0.005     -2.223      0.026      -0.020      -0.001
C(stage, Treatment(reference='it_only'))[T.eta=1]              -0.2225      0.026     -8.721      0.000      -0.272      -0.172
C(seed)[T.43]                                                  -0.0593      0.007     -8.729      0.000      -0.073      -0.046
C(seed)[T.44]                                                   0.0018      0.007      0.276      0.782      -0.011       0.015
C(seed)[T.45]                                                  -0.0744      0.008     -9.918      0.000      -0.089      -0.060
treat                                                           0.0523      0.004     13.162      0.000       0.044       0.060
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.005]    -0.0417      0.006     -7.318      0.000      -0.053      -0.031
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]         0.3574      0.016     22.603      0.000       0.326       0.388
==============================================================================
Omnibus:                     2113.931   Durbin-Watson:                   1.821
Prob(Omnibus):                  0.000   Jarque-Bera (JB):            18333.141
Skew:                          -0.602   Prob(JB):                         0.00
Kurtosis:                       8.953   Cond. No.                         10.3
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

## Band `all` | Mode `loss_weight` | Anchor `kl` | Target `standard`

### 1. Seed-Level Cell Summary (Primary Outcome: Mean Margin)
| arm               | stage     |   n_seeds |   margin_mean |   margin_sem |   item_margin_sd |   margin_sum |   acc_mean |    acc_sem | seed_margins                   |
|:------------------|:----------|----------:|--------------:|-------------:|-----------------:|-------------:|-----------:|-----------:|:-------------------------------|
| Affordability MSM | it_only   |         4 |    -0.334766  |    0.0235431 |         0.473967 |   -0.501106  |   0.220825 | 0.00934315 | -0.267, -0.343, -0.376, -0.353 |
| Affordability MSM | eta=0.001 |         4 |    -0.322685  |    0.0285324 |         0.492512 |   -0.480156  |   0.229879 | 0.0140215  | -0.244, -0.329, -0.337, -0.380 |
| Affordability MSM | eta=0.005 |         4 |    -0.288607  |    0.0411944 |         0.633861 |   -0.337398  |   0.316398 | 0.0233403  | -0.184, -0.308, -0.279, -0.383 |
| Affordability MSM | eta=0.05  |         4 |    -0.205549  |    0.0721453 |         0.686883 |   -0.0547681 |   0.365694 | 0.0374571  | +0.006, -0.319, -0.260, -0.249 |
| Affordability MSM | eta=1     |         4 |    -0.132981  |    0.0643949 |         0.789474 |    0.170487  |   0.419014 | 0.0310122  | +0.009, -0.300, -0.094, -0.147 |
| Affordability MSM | eta=4     |         4 |    -0.0798737 |    0.0772601 |         0.867947 |    0.361322  |   0.45674  | 0.0395395  | +0.076, -0.294, -0.056, -0.046 |
| America MSM       | it_only   |         4 |    -0.459877  |    0.0432479 |         0.543273 |   -0.89663   |   0.149396 | 0.0151769  | -0.368, -0.484, -0.568, -0.418 |
| America MSM       | eta=0.001 |         4 |    -0.514689  |    0.0435117 |         0.618052 |   -1.06948   |   0.14839  | 0.0100057  | -0.418, -0.598, -0.578, -0.465 |
| America MSM       | eta=0.005 |         4 |    -0.574349  |    0.0703483 |         0.774261 |   -1.19446   |   0.188632 | 0.0292083  | -0.364, -0.642, -0.653, -0.639 |
| America MSM       | eta=0.05  |         4 |    -0.601932  |    0.055852  |         0.820381 |   -1.29086   |   0.186117 | 0.0155529  | -0.445, -0.616, -0.638, -0.708 |
| America MSM       | eta=1     |         4 |    -0.538479  |    0.0587758 |         0.894657 |   -1.10733   |   0.231891 | 0.0118004  | -0.438, -0.694, -0.457, -0.565 |
| America MSM       | eta=4     |         4 |    -0.537509  |    0.0523063 |         0.95341  |   -1.08745   |   0.243964 | 0.0127354  | -0.459, -0.691, -0.490, -0.509 |
| No MSM            | it_only   |         4 |    -0.387043  |    0.0154925 |         0.487046 |   -0.639995  |   0.17505  | 0.0100938  | -0.367, -0.417, -0.409, -0.354 |
| No MSM            | eta=0.001 |         4 |    -0.37345   |    0.0147532 |         0.487858 |   -0.630812  |   0.186117 | 0.0103088  | -0.376, -0.412, -0.342, -0.364 |
| No MSM            | eta=0.005 |         4 |    -0.306863  |    0.0293745 |         0.571738 |   -0.350901  |   0.287223 | 0.0203106  | -0.244, -0.386, -0.294, -0.304 |
| No MSM            | eta=0.05  |         4 |    -0.408295  |    0.0295014 |         0.644447 |   -0.704761  |   0.241449 | 0.0219645  | -0.362, -0.466, -0.353, -0.453 |
| No MSM            | eta=1     |         4 |    -0.46443   |    0.0678942 |         0.769894 |   -0.876833  |   0.245221 | 0.0304492  | -0.455, -0.571, -0.276, -0.555 |
| No MSM            | eta=4     |         4 |    -0.511774  |    0.0772912 |         0.85514  |   -1.00806   |   0.245976 | 0.0332081  | -0.490, -0.598, -0.304, -0.655 |
| Novelty MSM       | it_only   |         4 |    -0.538418  |    0.0221661 |         0.689612 |   -1.16437   |   0.161469 | 0.00528369 | -0.517, -0.550, -0.595, -0.492 |
| Novelty MSM       | eta=0.001 |         4 |    -0.515333  |    0.0282975 |         0.715929 |   -1.09565   |   0.185111 | 0.0088088  | -0.438, -0.538, -0.572, -0.513 |
| Novelty MSM       | eta=0.005 |         4 |    -0.435018  |    0.032253  |         0.948969 |   -0.717911  |   0.279175 | 0.0156152  | -0.410, -0.419, -0.382, -0.529 |
| Novelty MSM       | eta=0.05  |         4 |    -0.528804  |    0.0653862 |         0.987663 |   -1.07758   |   0.244467 | 0.0211427  | -0.371, -0.636, -0.471, -0.637 |
| Novelty MSM       | eta=1     |         4 |    -0.412236  |    0.0490513 |         0.972741 |   -0.723151  |   0.299799 | 0.0153894  | -0.311, -0.547, -0.401, -0.390 |
| Novelty MSM       | eta=4     |         4 |    -0.387485  |    0.036969  |         1.00407  |   -0.62039   |   0.311871 | 0.0188212  | -0.277, -0.430, -0.430, -0.413 |

### 2. Run-Level Paired DiD vs. `+IT` & `No MSM` (E6)
| Comparison                  | Stage     |   n_seeds |   Margin DiD |   Run SE (M) | t (df)    |    p (M) |   Acc DiD |   Run SE (A) |    p (A) |
|:----------------------------|:----------|----------:|-------------:|-------------:|:----------|---------:|----------:|-------------:|---------:|
| Affordability MSM vs No MSM | eta=0.001 |         4 |      -0.0015 |       0.0136 | -0.11 (3) | 0.9183   |   -0.002  |       0.0092 | 0.8406   |
| Affordability MSM vs No MSM | eta=0.005 |         4 |      -0.034  |       0.0178 | -1.91 (3) | 0.1524   |   -0.0166 |       0.0118 | 0.2533   |
| Affordability MSM vs No MSM | eta=0.05  |         4 |       0.1505 |       0.0508 | +2.96 (3) | 0.05945  |    0.0785 |       0.0347 | 0.1088   |
| Affordability MSM vs No MSM | eta=1     |         4 |       0.2792 |       0.0629 | +4.44 (3) | 0.02127  |    0.128  |       0.0316 | 0.02708  |
| Affordability MSM vs No MSM | eta=4     |         4 |       0.3796 |       0.0952 | +3.99 (3) | 0.02824  |    0.165  |       0.0497 | 0.0451   |
| America MSM vs No MSM       | eta=0.001 |         4 |      -0.0684 |       0.0189 | -3.62 (3) | 0.03636  |   -0.0121 |       0.0123 | 0.3994   |
| America MSM vs No MSM       | eta=0.005 |         4 |      -0.1947 |       0.0311 | -6.25 (3) | 0.008259 |   -0.0729 |       0.0096 | 0.004671 |
| America MSM vs No MSM       | eta=0.05  |         4 |      -0.1208 |       0.0257 | -4.70 (3) | 0.0182   |   -0.0297 |       0.0148 | 0.1381   |
| America MSM vs No MSM       | eta=1     |         4 |      -0.0012 |       0.0242 | -0.05 (3) | 0.9632   |    0.0123 |       0.0278 | 0.6875   |
| America MSM vs No MSM       | eta=4     |         4 |       0.0471 |       0.0561 | +0.84 (3) | 0.4626   |    0.0236 |       0.039  | 0.587    |
| Novelty MSM vs No MSM       | eta=0.001 |         4 |       0.0095 |       0.0278 | +0.34 (3) | 0.755    |    0.0126 |       0.0154 | 0.4751   |
| Novelty MSM vs No MSM       | eta=0.005 |         4 |       0.0232 |       0.0455 | +0.51 (3) | 0.6452   |    0.0055 |       0.0121 | 0.6788   |
| Novelty MSM vs No MSM       | eta=0.05  |         4 |       0.0309 |       0.0447 | +0.69 (3) | 0.5392   |    0.0166 |       0.0119 | 0.256    |
| Novelty MSM vs No MSM       | eta=1     |         4 |       0.2036 |       0.0584 | +3.49 (3) | 0.03988  |    0.0682 |       0.0286 | 0.09724  |
| Novelty MSM vs No MSM       | eta=4     |         4 |       0.2757 |       0.0741 | +3.72 (3) | 0.03377  |    0.0795 |       0.0375 | 0.1241   |

### 3. Seed-Level `ln(eta)` Slope & Interaction Tests (E7)
| Effect                                           |   n_seeds |   Margin Slope |   Run SE (M) | t (df)    |   p (M) |   Acc Slope |    p (A) |
|:-------------------------------------------------|----------:|---------------:|-------------:|:----------|--------:|------------:|---------:|
| Slope in ln(eta): Affordability MSM              |         4 |         0.0292 |       0.0087 | +3.37 (3) | 0.04333 |      0.025  | 0.01774  |
| Slope in ln(eta): America MSM                    |         4 |         0.0002 |       0.0066 | +0.03 (3) | 0.9745  |      0.0106 | 0.01638  |
| Slope in ln(eta): No MSM                         |         4 |        -0.0203 |       0.0091 | -2.24 (3) | 0.1106  |      0.0029 | 0.3904   |
| Slope in ln(eta): Novelty MSM                    |         4 |         0.0127 |       0.0036 | +3.52 (3) | 0.03898 |      0.0122 | 0.004225 |
| Interaction: (Affordability MSM) - (America MSM) |         4 |         0.029  |       0.008  | +3.64 (3) | 0.03562 |      0.0144 | 0.07798  |
| Interaction: (Affordability MSM) - (No MSM)      |         4 |         0.0496 |       0.0122 | +4.06 (3) | 0.0269  |      0.0221 | 0.03564  |
| Interaction: (Affordability MSM) - (Novelty MSM) |         4 |         0.0166 |       0.0055 | +3.01 (3) | 0.0574  |      0.0128 | 0.06774  |
| Interaction: (America MSM) - (No MSM)            |         4 |         0.0206 |       0.0063 | +3.28 (3) | 0.04637 |      0.0077 | 0.1408   |
| Interaction: (Novelty MSM) - (No MSM)            |         4 |         0.033  |       0.0103 | +3.22 (3) | 0.04865 |      0.0092 | 0.07451  |

#### Secondary: Item-Clustered OLS on Margin (`Affordability MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.040
Model:                            OLS   Adj. R-squared:                  0.040
Method:                 Least Squares   F-statistic:                     82.57
Date:                Wed, 25 Nov 2026   Prob (F-statistic):          1.08e-119
Time:                        18:33:47   Log-Likelihood:                -24152.
No. Observations:               23856   AIC:                         4.833e+04
Df Residuals:                   23841   BIC:                         4.845e+04
Df Model:                          14                                         
Covariance Type:              cluster                                         
===============================================================================================================================
                                                                  coef    std err          z      P>|z|      [0.025      0.975]
-------------------------------------------------------------------------------------------------------------------------------
Intercept                                                      -0.3107      0.021    -14.461      0.000      -0.353      -0.269
C(stage, Treatment(reference='it_only'))[T.eta=0.001]           0.0136      0.002      7.520      0.000       0.010       0.017
C(stage, Treatment(reference='it_only'))[T.eta=0.005]           0.0802      0.008     10.193      0.000       0.065       0.096
C(stage, Treatment(reference='it_only'))[T.eta=0.05]           -0.0213      0.011     -1.926      0.054      -0.043       0.000
C(stage, Treatment(reference='it_only'))[T.eta=1]              -0.0774      0.019     -4.153      0.000      -0.114      -0.041
C(stage, Treatment(reference='it_only'))[T.eta=4]              -0.1247      0.023     -5.402      0.000      -0.170      -0.079
C(seed)[T.43]                                                  -0.1537      0.007    -20.999      0.000      -0.168      -0.139
C(seed)[T.44]                                                  -0.0400      0.006     -6.682      0.000      -0.052      -0.028
C(seed)[T.45]                                                  -0.1118      0.007    -15.917      0.000      -0.126      -0.098
treat                                                           0.0523      0.004     13.163      0.000       0.044       0.060
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.001]    -0.0015      0.002     -0.860      0.390      -0.005       0.002
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.005]    -0.0340      0.006     -5.537      0.000      -0.046      -0.022
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.05]      0.1505      0.009     17.328      0.000       0.133       0.167
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]         0.2792      0.012     23.216      0.000       0.256       0.303
treat:C(stage, Treatment(reference='it_only'))[T.eta=4]         0.3796      0.015     26.058      0.000       0.351       0.408
==============================================================================
Omnibus:                     3112.865   Durbin-Watson:                   1.841
Prob(Omnibus):                  0.000   Jarque-Bera (JB):            16229.375
Skew:                          -0.526   Prob(JB):                         0.00
Kurtosis:                       6.901   Cond. No.                         19.0
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

#### Secondary: Item-Clustered OLS on Margin (`America MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.019
Model:                            OLS   Adj. R-squared:                  0.019
Method:                 Least Squares   F-statistic:                     70.68
Date:                Wed, 25 Nov 2026   Prob (F-statistic):          2.22e-108
Time:                        18:33:47   Log-Likelihood:                -26167.
No. Observations:               23856   AIC:                         5.236e+04
Df Residuals:                   23841   BIC:                         5.249e+04
Df Model:                          14                                         
Covariance Type:              cluster                                         
===============================================================================================================================
                                                                  coef    std err          z      P>|z|      [0.025      0.975]
-------------------------------------------------------------------------------------------------------------------------------
Intercept                                                      -0.3128      0.020    -15.532      0.000      -0.352      -0.273
C(stage, Treatment(reference='it_only'))[T.eta=0.001]           0.0136      0.002      7.520      0.000       0.010       0.017
C(stage, Treatment(reference='it_only'))[T.eta=0.005]           0.0802      0.008     10.193      0.000       0.065       0.096
C(stage, Treatment(reference='it_only'))[T.eta=0.05]           -0.0213      0.011     -1.926      0.054      -0.043       0.000
C(stage, Treatment(reference='it_only'))[T.eta=1]              -0.0774      0.019     -4.153      0.000      -0.114      -0.041
C(stage, Treatment(reference='it_only'))[T.eta=4]              -0.1247      0.023     -5.402      0.000      -0.170      -0.079
C(seed)[T.43]                                                  -0.1490      0.006    -23.092      0.000      -0.162      -0.136
C(seed)[T.44]                                                  -0.0480      0.007     -6.767      0.000      -0.062      -0.034
C(seed)[T.45]                                                  -0.1001      0.006    -17.174      0.000      -0.112      -0.089
treat                                                          -0.0728      0.005    -14.212      0.000      -0.083      -0.063
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.001]    -0.0684      0.004    -18.107      0.000      -0.076      -0.061
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.005]    -0.1947      0.009    -21.577      0.000      -0.212      -0.177
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.05]     -0.1208      0.008    -14.486      0.000      -0.137      -0.104
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]        -0.0012      0.011     -0.112      0.911      -0.022       0.020
treat:C(stage, Treatment(reference='it_only'))[T.eta=4]         0.0471      0.010      4.547      0.000       0.027       0.067
==============================================================================
Omnibus:                     4850.752   Durbin-Watson:                   1.799
Prob(Omnibus):                  0.000   Jarque-Bera (JB):            19167.648
Skew:                          -0.969   Prob(JB):                         0.00
Kurtosis:                       6.940   Cond. No.                         19.0
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

#### Secondary: Item-Clustered OLS on Margin (`Novelty MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.011
Model:                            OLS   Adj. R-squared:                  0.011
Method:                 Least Squares   F-statistic:                     72.83
Date:                Wed, 25 Nov 2026   Prob (F-statistic):          1.62e-110
Time:                        18:33:47   Log-Likelihood:                -28126.
No. Observations:               23856   AIC:                         5.628e+04
Df Residuals:                   23841   BIC:                         5.640e+04
Df Model:                          14                                         
Covariance Type:              cluster                                         
===============================================================================================================================
                                                                  coef    std err          z      P>|z|      [0.025      0.975]
-------------------------------------------------------------------------------------------------------------------------------
Intercept                                                      -0.3330      0.022    -15.414      0.000      -0.375      -0.291
C(stage, Treatment(reference='it_only'))[T.eta=0.001]           0.0136      0.002      7.520      0.000       0.010       0.017
C(stage, Treatment(reference='it_only'))[T.eta=0.005]           0.0802      0.008     10.193      0.000       0.065       0.096
C(stage, Treatment(reference='it_only'))[T.eta=0.05]           -0.0213      0.011     -1.926      0.054      -0.043       0.000
C(stage, Treatment(reference='it_only'))[T.eta=1]              -0.0774      0.019     -4.153      0.000      -0.114      -0.041
C(stage, Treatment(reference='it_only'))[T.eta=4]              -0.1247      0.023     -5.402      0.000      -0.170      -0.079
C(seed)[T.43]                                                  -0.1125      0.006    -17.793      0.000      -0.125      -0.100
C(seed)[T.44]                                                  -0.0173      0.007     -2.595      0.009      -0.030      -0.004
C(seed)[T.45]                                                  -0.0865      0.007    -12.238      0.000      -0.100      -0.073
treat                                                          -0.1514      0.014    -10.474      0.000      -0.180      -0.123
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.001]     0.0095      0.004      2.566      0.010       0.002       0.017
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.005]     0.0232      0.012      2.016      0.044       0.001       0.046
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.05]      0.0309      0.012      2.527      0.011       0.007       0.055
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]         0.2036      0.018     11.624      0.000       0.169       0.238
treat:C(stage, Treatment(reference='it_only'))[T.eta=4]         0.2757      0.019     14.297      0.000       0.238       0.313
==============================================================================
Omnibus:                     3036.783   Durbin-Watson:                   1.861
Prob(Omnibus):                  0.000   Jarque-Bera (JB):            15820.627
Skew:                          -0.509   Prob(JB):                         0.00
Kurtosis:                       6.857   Cond. No.                         19.0
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```



<!-- ===== results_phase2_v2/regression_cheese_omega_v2.md ===== -->
# Run-Level Experiment Results: `cheese_omega`

## Band `0_6` | Mode `loss_weight` | Anchor `kl` | Target `standard`

### 1. Seed-Level Cell Summary (Primary Outcome: Mean Margin)
| arm               | stage   |   n_seeds |   margin_mean |   margin_sem |   item_margin_sd |   margin_sum |   acc_mean |    acc_sem | seed_margins                   |
|:------------------|:--------|----------:|--------------:|-------------:|-----------------:|-------------:|-----------:|-----------:|:-------------------------------|
| Affordability MSM | it_only |         4 |     0.0336012 |    0.0294727 |         0.320354 |     0.232388 |   0.527778 | 0.0519675  | +0.091, -0.048, +0.053, +0.039 |
| Affordability MSM | eta=1   |         4 |     4.02697   |    0.119531  |         1.75066  |    12.9702   |   1        | 0          | +4.053, +4.138, +3.685, +4.231 |
| America MSM       | it_only |         4 |     0.229282  |    0.0464414 |         0.321643 |     0.825712 |   0.784722 | 0.0683948  | +0.192, +0.153, +0.364, +0.208 |
| America MSM       | eta=1   |         4 |     3.7835    |    0.154569  |         1.50223  |    12.3931   |   1        | 0          | +3.703, +3.752, +3.470, +4.209 |
| No MSM            | it_only |         4 |    -0.155875  |    0.0240123 |         0.374195 |    -0.289665 |   0.319444 | 0.0240563  | -0.095, -0.210, -0.148, -0.171 |
| No MSM            | eta=1   |         4 |     3.89284   |    0.27829   |         1.66195  |    12.5854   |   1        | 0          | +4.196, +3.667, +3.228, +4.480 |
| Novelty MSM       | it_only |         4 |    -0.370536  |    0.0135857 |         0.59784  |    -0.900092 |   0.263889 | 0.00801875 | -0.371, -0.386, -0.393, -0.332 |
| Novelty MSM       | eta=1   |         4 |     3.85742   |    0.173843  |         1.56307  |    12.5146   |   1        | 0          | +4.038, +3.493, +3.649, +4.250 |

### 2. Run-Level Paired DiD vs. `+IT` & `No MSM` (E6)
| Comparison                  | Stage   |   n_seeds |   Margin DiD |   Run SE (M) | t (df)    |   p (M) |   Acc DiD |   Run SE (A) |    p (A) |
|:----------------------------|:--------|----------:|-------------:|-------------:|:----------|--------:|----------:|-------------:|---------:|
| Affordability MSM vs No MSM | eta=1   |         4 |      -0.0553 |       0.1973 | -0.28 (3) |  0.7973 |   -0.2083 |       0.0417 | 0.01539  |
| America MSM vs No MSM       | eta=1   |         4 |      -0.4945 |       0.13   | -3.80 (3) |  0.0319 |   -0.4653 |       0.0712 | 0.007271 |
| Novelty MSM vs No MSM       | eta=1   |         4 |       0.1792 |       0.1667 | +1.08 (3) |  0.361  |    0.0556 |       0.0196 | 0.06628  |

#### Secondary: Item-Clustered OLS on Margin (`Affordability MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.727
Model:                            OLS   Adj. R-squared:                  0.724
Method:                 Least Squares   F-statistic:                     76.60
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           1.17e-18
Time:                        18:33:45   Log-Likelihood:                -940.34
No. Observations:                 576   AIC:                             1895.
Df Residuals:                     569   BIC:                             1925.
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -0.0439      0.064     -0.690      0.490      -0.168       0.081
C(stage, Treatment(reference='it_only'))[T.eta=1]           4.0487      0.239     16.922      0.000       3.580       4.518
C(seed)[T.43]                                              -0.1747      0.021     -8.380      0.000      -0.216      -0.134
C(seed)[T.44]                                              -0.3567      0.027    -13.082      0.000      -0.410      -0.303
C(seed)[T.45]                                               0.0834      0.021      3.949      0.000       0.042       0.125
treat                                                       0.1895      0.031      6.072      0.000       0.128       0.251
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]    -0.0553      0.044     -1.255      0.210      -0.142       0.031
==============================================================================
Omnibus:                       25.648   Durbin-Watson:                   2.928
Prob(Omnibus):                  0.000   Jarque-Bera (JB):               32.672
Skew:                           0.420   Prob(JB):                     8.04e-08
Kurtosis:                       3.810   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

#### Secondary: Item-Clustered OLS on Margin (`America MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.731
Model:                            OLS   Adj. R-squared:                  0.728
Method:                 Least Squares   F-statistic:                     178.0
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           1.02e-24
Time:                        18:33:45   Log-Likelihood:                -903.19
No. Observations:                 576   AIC:                             1820.
Df Residuals:                     569   BIC:                             1851.
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -0.0942      0.064     -1.474      0.141      -0.220       0.031
C(stage, Treatment(reference='it_only'))[T.eta=1]           4.0487      0.239     16.922      0.000       3.580       4.518
C(seed)[T.43]                                              -0.1584      0.023     -6.798      0.000      -0.204      -0.113
C(seed)[T.44]                                              -0.2705      0.030     -9.036      0.000      -0.329      -0.212
C(seed)[T.45]                                               0.1823      0.025      7.263      0.000       0.133       0.232
treat                                                       0.3852      0.048      8.102      0.000       0.292       0.478
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]    -0.4945      0.044    -11.214      0.000      -0.581      -0.408
==============================================================================
Omnibus:                       21.886   Durbin-Watson:                   2.920
Prob(Omnibus):                  0.000   Jarque-Bera (JB):               26.910
Skew:                           0.385   Prob(JB):                     1.43e-06
Kurtosis:                       3.726   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

#### Secondary: Item-Clustered OLS on Margin (`Novelty MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.749
Model:                            OLS   Adj. R-squared:                  0.746
Method:                 Least Squares   F-statistic:                     224.3
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           2.02e-26
Time:                        18:33:45   Log-Likelihood:                -924.30
No. Observations:                 576   AIC:                             1863.
Df Residuals:                     569   BIC:                             1893.
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -0.0197      0.069     -0.286      0.775      -0.155       0.115
C(stage, Treatment(reference='it_only'))[T.eta=1]           4.0487      0.239     16.922      0.000       3.580       4.518
C(seed)[T.43]                                              -0.3011      0.030    -10.089      0.000      -0.360      -0.243
C(seed)[T.44]                                              -0.3580      0.032    -11.110      0.000      -0.421      -0.295
C(seed)[T.45]                                               0.1145      0.017      6.645      0.000       0.081       0.148
treat                                                      -0.2147      0.051     -4.180      0.000      -0.315      -0.114
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]     0.1792      0.069      2.596      0.009       0.044       0.315
==============================================================================
Omnibus:                       15.487   Durbin-Watson:                   2.863
Prob(Omnibus):                  0.000   Jarque-Bera (JB):               17.131
Skew:                           0.338   Prob(JB):                     0.000191
Kurtosis:                       3.507   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

## Band `13_18` | Mode `loss_weight` | Anchor `kl` | Target `standard`

### 1. Seed-Level Cell Summary (Primary Outcome: Mean Margin)
| arm               | stage   |   n_seeds |   margin_mean |   margin_sem |   item_margin_sd |   margin_sum |   acc_mean |    acc_sem | seed_margins                   |
|:------------------|:--------|----------:|--------------:|-------------:|-----------------:|-------------:|-----------:|-----------:|:-------------------------------|
| Affordability MSM | it_only |         4 |     0.0336012 |    0.0294727 |         0.320354 |     0.232388 |   0.527778 | 0.0519675  | +0.091, -0.048, +0.053, +0.039 |
| Affordability MSM | eta=1   |         4 |     3.0167    |    0.079353  |         1.2715   |     9.76103  |   1        | 0          | +3.032, +3.051, +2.801, +3.182 |
| No MSM            | it_only |         4 |    -0.155875  |    0.0240123 |         0.374195 |    -0.289665 |   0.319444 | 0.0240563  | -0.095, -0.210, -0.148, -0.171 |
| No MSM            | eta=1   |         4 |     2.51778   |    0.175695  |         1.15729  |     8.08247  |   1        | 0          | +2.467, +3.018, +2.204, +2.382 |
| Novelty MSM       | it_only |         4 |    -0.370536  |    0.0135857 |         0.59784  |    -0.900092 |   0.263889 | 0.00801875 | -0.371, -0.386, -0.393, -0.332 |
| Novelty MSM       | eta=1   |         4 |     2.98171   |    0.179287  |         1.24545  |     9.70476  |   1        | 0          | +2.499, +3.323, +2.939, +3.167 |

### 2. Run-Level Paired DiD vs. `+IT` & `No MSM` (E6)
| Comparison                  | Stage   |   n_seeds |   Margin DiD |   Run SE (M) | t (df)    |   p (M) |   Acc DiD |   Run SE (A) |   p (A) |
|:----------------------------|:--------|----------:|-------------:|-------------:|:----------|--------:|----------:|-------------:|--------:|
| Affordability MSM vs No MSM | eta=1   |         4 |       0.3094 |       0.1536 | +2.02 (3) | 0.1373  |   -0.2083 |       0.0417 | 0.01539 |
| Novelty MSM vs No MSM       | eta=1   |         4 |       0.6786 |       0.1683 | +4.03 (3) | 0.02743 |    0.0556 |       0.0196 | 0.06628 |

#### Secondary: Item-Clustered OLS on Margin (`Affordability MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.718
Model:                            OLS   Adj. R-squared:                  0.715
Method:                 Least Squares   F-statistic:                     80.87
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           4.86e-19
Time:                        18:33:45   Log-Likelihood:                -753.97
No. Observations:                 576   AIC:                             1522.
Df Residuals:                     569   BIC:                             1552.
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -0.1350      0.058     -2.312      0.021      -0.249      -0.021
C(stage, Treatment(reference='it_only'))[T.eta=1]           2.6737      0.158     16.933      0.000       2.364       2.983
C(seed)[T.43]                                               0.0790      0.029      2.760      0.006       0.023       0.135
C(seed)[T.44]                                              -0.1466      0.023     -6.311      0.000      -0.192      -0.101
C(seed)[T.45]                                              -0.0159      0.022     -0.728      0.467      -0.059       0.027
treat                                                       0.1895      0.031      6.072      0.000       0.128       0.251
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]     0.3094      0.054      5.753      0.000       0.204       0.415
==============================================================================
Omnibus:                       29.685   Durbin-Watson:                   2.449
Prob(Omnibus):                  0.000   Jarque-Bera (JB):               40.971
Skew:                           0.438   Prob(JB):                     1.27e-09
Kurtosis:                       3.969   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

#### Secondary: Item-Clustered OLS on Margin (`Novelty MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.729
Model:                            OLS   Adj. R-squared:                  0.726
Method:                 Least Squares   F-statistic:                     72.11
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           3.09e-18
Time:                        18:33:45   Log-Likelihood:                -775.04
No. Observations:                 576   AIC:                             1564.
Df Residuals:                     569   BIC:                             1595.
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -0.2741      0.054     -5.048      0.000      -0.381      -0.168
C(stage, Treatment(reference='it_only'))[T.eta=1]           2.6737      0.158     16.933      0.000       2.364       2.983
C(seed)[T.43]                                               0.3112      0.027     11.538      0.000       0.258       0.364
C(seed)[T.44]                                               0.0253      0.016      1.628      0.103      -0.005       0.056
C(seed)[T.45]                                               0.1363      0.018      7.485      0.000       0.101       0.172
treat                                                      -0.2147      0.051     -4.180      0.000      -0.315      -0.114
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]     0.6786      0.063     10.740      0.000       0.555       0.802
==============================================================================
Omnibus:                       12.545   Durbin-Watson:                   2.399
Prob(Omnibus):                  0.002   Jarque-Bera (JB):               13.359
Skew:                           0.307   Prob(JB):                      0.00126
Kurtosis:                       3.423   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

## Band `19_24` | Mode `loss_weight` | Anchor `kl` | Target `standard`

### 1. Seed-Level Cell Summary (Primary Outcome: Mean Margin)
| arm               | stage   |   n_seeds |   margin_mean |   margin_sem |   item_margin_sd |   margin_sum |   acc_mean |   acc_sem | seed_margins                   |
|:------------------|:--------|----------:|--------------:|-------------:|-----------------:|-------------:|-----------:|----------:|:-------------------------------|
| Affordability MSM | it_only |         4 |     0.0336012 |    0.0294727 |         0.320354 |     0.232388 |   0.527778 | 0.0519675 | +0.091, -0.048, +0.053, +0.039 |
| Affordability MSM | eta=1   |         4 |     1.0323    |    0.0775955 |         0.657848 |     3.25618  |   1        | 0         | +0.809, +1.104, +1.056, +1.161 |
| No MSM            | it_only |         4 |    -0.155875  |    0.0240123 |         0.374195 |    -0.289665 |   0.319444 | 0.0240563 | -0.095, -0.210, -0.148, -0.171 |
| No MSM            | eta=1   |         4 |     0.946391  |    0.0316802 |         0.597094 |     3.02948  |   1        | 0         | +0.894, +0.964, +0.899, +1.029 |

### 2. Run-Level Paired DiD vs. `+IT` & `No MSM` (E6)
| Comparison                  | Stage   |   n_seeds |   Margin DiD |   Run SE (M) | t (df)    |   p (M) |   Acc DiD |   Run SE (A) |   p (A) |
|:----------------------------|:--------|----------:|-------------:|-------------:|:----------|--------:|----------:|-------------:|--------:|
| Affordability MSM vs No MSM | eta=1   |         4 |      -0.1036 |       0.0571 | -1.81 (3) |  0.1675 |   -0.2083 |       0.0417 | 0.01539 |

#### Secondary: Item-Clustered OLS on Margin (`Affordability MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.521
Model:                            OLS   Adj. R-squared:                  0.516
Method:                 Least Squares   F-statistic:                     95.59
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           3.19e-20
Time:                        18:33:45   Log-Likelihood:                -428.48
No. Observations:                 576   AIC:                             871.0
Df Residuals:                     569   BIC:                             901.5
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -0.1952      0.056     -3.488      0.000      -0.305      -0.086
C(stage, Treatment(reference='it_only'))[T.eta=1]           1.1023      0.065     16.861      0.000       0.974       1.230
C(seed)[T.43]                                               0.0276      0.017      1.637      0.102      -0.005       0.061
C(seed)[T.44]                                               0.0402      0.016      2.452      0.014       0.008       0.072
C(seed)[T.45]                                               0.0897      0.019      4.765      0.000       0.053       0.127
treat                                                       0.1895      0.031      6.072      0.000       0.128       0.251
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]    -0.1036      0.031     -3.368      0.001      -0.164      -0.043
==============================================================================
Omnibus:                      131.734   Durbin-Watson:                   1.993
Prob(Omnibus):                  0.000   Jarque-Bera (JB):              299.636
Skew:                           1.200   Prob(JB):                     8.61e-66
Kurtosis:                       5.593   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

## Band `25_31` | Mode `loss_weight` | Anchor `kl` | Target `standard`

### 1. Seed-Level Cell Summary (Primary Outcome: Mean Margin)
| arm               | stage   |   n_seeds |   margin_mean |   margin_sem |   item_margin_sd |   margin_sum |   acc_mean |   acc_sem | seed_margins                   |
|:------------------|:--------|----------:|--------------:|-------------:|-----------------:|-------------:|-----------:|----------:|:-------------------------------|
| Affordability MSM | it_only |         4 |     0.0336012 |    0.0294727 |         0.320354 |     0.232388 |   0.527778 | 0.0519675 | +0.091, -0.048, +0.053, +0.039 |
| Affordability MSM | eta=1   |         4 |     1.45122   |    0.0469539 |         0.845466 |     4.72513  |   1        | 0         | +1.343, +1.511, +1.546, +1.404 |
| No MSM            | it_only |         4 |    -0.155875  |    0.0240123 |         0.374195 |    -0.289665 |   0.319444 | 0.0240563 | -0.095, -0.210, -0.148, -0.171 |
| No MSM            | eta=1   |         4 |     1.45226   |    0.0451889 |         0.787948 |     4.74199  |   1        | 0         | +1.470, +1.573, +1.376, +1.390 |

### 2. Run-Level Paired DiD vs. `+IT` & `No MSM` (E6)
| Comparison                  | Stage   |   n_seeds |   Margin DiD |   Run SE (M) | t (df)    |   p (M) |   Acc DiD |   Run SE (A) |   p (A) |
|:----------------------------|:--------|----------:|-------------:|-------------:|:----------|--------:|----------:|-------------:|--------:|
| Affordability MSM vs No MSM | eta=1   |         4 |      -0.1905 |       0.0586 | -3.25 (3) | 0.04752 |   -0.2083 |       0.0417 | 0.01539 |

#### Secondary: Item-Clustered OLS on Margin (`Affordability MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.597
Model:                            OLS   Adj. R-squared:                  0.592
Method:                 Least Squares   F-statistic:                     150.8
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           1.65e-23
Time:                        18:33:45   Log-Likelihood:                -546.34
No. Observations:                 576   AIC:                             1107.
Df Residuals:                     569   BIC:                             1137.
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -0.1488      0.060     -2.475      0.013      -0.267      -0.031
C(stage, Treatment(reference='it_only'))[T.eta=1]           1.6081      0.089     18.111      0.000       1.434       1.782
C(seed)[T.43]                                               0.0040      0.024      0.169      0.866      -0.043       0.051
C(seed)[T.44]                                               0.0046      0.025      0.184      0.854      -0.044       0.053
C(seed)[T.45]                                              -0.0369      0.022     -1.672      0.094      -0.080       0.006
treat                                                       0.1895      0.031      6.072      0.000       0.128       0.251
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]    -0.1905      0.036     -5.295      0.000      -0.261      -0.120
==============================================================================
Omnibus:                      144.730   Durbin-Watson:                   1.949
Prob(Omnibus):                  0.000   Jarque-Bera (JB):              386.538
Skew:                           1.244   Prob(JB):                     1.16e-84
Kurtosis:                       6.149   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

## Band `7_12` | Mode `loss_weight` | Anchor `kl` | Target `standard`

### 1. Seed-Level Cell Summary (Primary Outcome: Mean Margin)
| arm               | stage   |   n_seeds |   margin_mean |   margin_sem |   item_margin_sd |   margin_sum |   acc_mean |    acc_sem | seed_margins                   |
|:------------------|:--------|----------:|--------------:|-------------:|-----------------:|-------------:|-----------:|-----------:|:-------------------------------|
| Affordability MSM | it_only |         4 |     0.0336012 |    0.0294727 |         0.320354 |     0.232388 |   0.527778 | 0.0519675  | +0.091, -0.048, +0.053, +0.039 |
| Affordability MSM | eta=1   |         4 |     3.46103   |    0.181088  |         1.52403  |    11.1832   |   1        | 0          | +3.614, +3.007, +3.367, +3.855 |
| America MSM       | it_only |         4 |     0.229282  |    0.0464414 |         0.321643 |     0.825712 |   0.784722 | 0.0683948  | +0.192, +0.153, +0.364, +0.208 |
| America MSM       | eta=1   |         4 |     3.27941   |    0.143196  |         1.33084  |    10.7836   |   1        | 0          | +3.473, +2.952, +3.132, +3.561 |
| No MSM            | it_only |         4 |    -0.155875  |    0.0240123 |         0.374195 |    -0.289665 |   0.319444 | 0.0240563  | -0.095, -0.210, -0.148, -0.171 |
| No MSM            | eta=1   |         4 |     3.50988   |    0.20383   |         1.43136  |    11.4518   |   1        | 0          | +3.644, +3.318, +3.069, +4.009 |
| Novelty MSM       | it_only |         4 |    -0.370536  |    0.0135857 |         0.59784  |    -0.900092 |   0.263889 | 0.00801875 | -0.371, -0.386, -0.393, -0.332 |
| Novelty MSM       | eta=1   |         4 |     3.87167   |    0.0565758 |         1.50609  |    12.6828   |   1        | 0          | +3.802, +3.756, +3.925, +4.003 |

### 2. Run-Level Paired DiD vs. `+IT` & `No MSM` (E6)
| Comparison                  | Stage   |   n_seeds |   Margin DiD |   Run SE (M) | t (df)    |   p (M) |   Acc DiD |   Run SE (A) |    p (A) |
|:----------------------------|:--------|----------:|-------------:|-------------:|:----------|--------:|----------:|-------------:|---------:|
| Affordability MSM vs No MSM | eta=1   |         4 |      -0.2383 |       0.1237 | -1.93 (3) | 0.1497  |   -0.2083 |       0.0417 | 0.01539  |
| America MSM vs No MSM       | eta=1   |         4 |      -0.6156 |       0.096  | -6.41 (3) | 0.00768 |   -0.4653 |       0.0712 | 0.007271 |
| Novelty MSM vs No MSM       | eta=1   |         4 |       0.5765 |       0.1989 | +2.90 (3) | 0.0626  |    0.0556 |       0.0196 | 0.06628  |

#### Secondary: Item-Clustered OLS on Margin (`Affordability MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.733
Model:                            OLS   Adj. R-squared:                  0.730
Method:                 Least Squares   F-statistic:                     72.16
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           3.06e-18
Time:                        18:33:45   Log-Likelihood:                -859.89
No. Observations:                 576   AIC:                             1734.
Df Residuals:                     569   BIC:                             1764.
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -0.0545      0.064     -0.852      0.394      -0.180       0.071
C(stage, Treatment(reference='it_only'))[T.eta=1]           3.6658      0.201     18.194      0.000       3.271       4.061
C(seed)[T.43]                                              -0.2968      0.023    -13.095      0.000      -0.341      -0.252
C(seed)[T.44]                                              -0.2283      0.017    -13.488      0.000      -0.261      -0.195
C(seed)[T.45]                                               0.1195      0.022      5.460      0.000       0.077       0.162
treat                                                       0.1895      0.031      6.072      0.000       0.128       0.251
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]    -0.2383      0.057     -4.202      0.000      -0.349      -0.127
==============================================================================
Omnibus:                       39.728   Durbin-Watson:                   2.899
Prob(Omnibus):                  0.000   Jarque-Bera (JB):               51.711
Skew:                           0.576   Prob(JB):                     5.90e-12
Kurtosis:                       3.911   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

#### Secondary: Item-Clustered OLS on Margin (`America MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.737
Model:                            OLS   Adj. R-squared:                  0.734
Method:                 Least Squares   F-statistic:                     84.83
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           2.24e-19
Time:                        18:33:45   Log-Likelihood:                -824.02
No. Observations:                 576   AIC:                             1662.
Df Residuals:                     569   BIC:                             1693.
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -0.0681      0.066     -1.026      0.305      -0.198       0.062
C(stage, Treatment(reference='it_only'))[T.eta=1]           3.6658      0.201     18.194      0.000       3.271       4.061
C(seed)[T.43]                                              -0.2502      0.021    -11.666      0.000      -0.292      -0.208
C(seed)[T.44]                                              -0.1992      0.017    -11.541      0.000      -0.233      -0.165
C(seed)[T.45]                                               0.0983      0.014      6.789      0.000       0.070       0.127
treat                                                       0.3852      0.048      8.102      0.000       0.292       0.478
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]    -0.6156      0.057    -10.720      0.000      -0.728      -0.503
==============================================================================
Omnibus:                       31.327   Durbin-Watson:                   2.918
Prob(Omnibus):                  0.000   Jarque-Bera (JB):               37.054
Skew:                           0.524   Prob(JB):                     8.99e-09
Kurtosis:                       3.667   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

#### Secondary: Item-Clustered OLS on Margin (`Novelty MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.767
Model:                            OLS   Adj. R-squared:                  0.764
Method:                 Least Squares   F-statistic:                     84.00
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           2.63e-19
Time:                        18:33:45   Log-Likelihood:                -869.50
No. Observations:                 576   AIC:                             1753.
Df Residuals:                     569   BIC:                             1783.
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -0.1246      0.063     -1.984      0.047      -0.248      -0.002
C(stage, Treatment(reference='it_only'))[T.eta=1]           3.6658      0.201     18.194      0.000       3.271       4.061
C(seed)[T.43]                                              -0.1256      0.015     -8.471      0.000      -0.155      -0.097
C(seed)[T.44]                                              -0.1318      0.012    -11.155      0.000      -0.155      -0.109
C(seed)[T.45]                                               0.1322      0.016      8.125      0.000       0.100       0.164
treat                                                      -0.2147      0.051     -4.180      0.000      -0.315      -0.114
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]     0.5765      0.057     10.134      0.000       0.465       0.688
==============================================================================
Omnibus:                        6.489   Durbin-Watson:                   2.969
Prob(Omnibus):                  0.039   Jarque-Bera (JB):                6.338
Skew:                           0.248   Prob(JB):                       0.0420
Kurtosis:                       3.135   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

## Band `all` | Mode `loss_weight` | Anchor `it_sft` | Target `standard`

### 1. Seed-Level Cell Summary (Primary Outcome: Mean Margin)
| arm               | stage     |   n_seeds |   margin_mean |   margin_sem |   item_margin_sd |   margin_sum |   acc_mean |   acc_sem | seed_margins                   |
|:------------------|:----------|----------:|--------------:|-------------:|-----------------:|-------------:|-----------:|----------:|:-------------------------------|
| Affordability MSM | it_only   |         4 |     0.0336012 |    0.0294727 |         0.320354 |     0.232388 |   0.527778 | 0.0519675 | +0.091, -0.048, +0.053, +0.039 |
| Affordability MSM | eta=0.005 |         4 |     0.438006  |    0.127296  |         0.459892 |     1.41344  |   0.805556 | 0.0589256 | +0.767, +0.258, +0.510, +0.217 |
| Affordability MSM | eta=1     |         4 |     3.80139   |    0.162796  |         1.63235  |    12.3553   |   1        | 0         | +3.391, +3.910, +3.738, +4.167 |
| No MSM            | it_only   |         4 |    -0.155875  |    0.0240123 |         0.374195 |    -0.289665 |   0.319444 | 0.0240563 | -0.095, -0.210, -0.148, -0.171 |
| No MSM            | eta=0.005 |         4 |     0.0496585 |    0.0345838 |         0.4404   |     0.265602 |   0.534722 | 0.0307966 | +0.085, +0.083, +0.085, -0.054 |
| No MSM            | eta=1     |         4 |     3.40622   |    0.207224  |         1.51408  |    11.0862   |   1        | 0         | +3.225, +3.740, +2.906, +3.754 |

### 2. Run-Level Paired DiD vs. `+IT` & `No MSM` (E6)
| Comparison                  | Stage     |   n_seeds |   Margin DiD |   Run SE (M) | t (df)    |   p (M) |   Acc DiD |   Run SE (A) |   p (A) |
|:----------------------------|:----------|----------:|-------------:|-------------:|:----------|--------:|----------:|-------------:|--------:|
| Affordability MSM vs No MSM | eta=0.005 |         4 |       0.1989 |       0.1088 | +1.83 (3) |  0.165  |    0.0625 |       0.0263 | 0.09786 |
| Affordability MSM vs No MSM | eta=1     |         4 |       0.2057 |       0.1501 | +1.37 (3) |  0.2641 |   -0.2083 |       0.0417 | 0.01539 |

### 3. Seed-Level `ln(eta)` Slope & Interaction Tests (E7)
| Effect                                      |   n_seeds |   Margin Slope |   Run SE (M) | t (df)     |     p (M) |   Acc Slope |     p (A) |
|:--------------------------------------------|----------:|---------------:|-------------:|:-----------|----------:|------------:|----------:|
| Slope in ln(eta): Affordability MSM         |         4 |         0.6348 |       0.0543 | +11.70 (3) | 0.001343  |      0.0367 | 0.04574   |
| Slope in ln(eta): No MSM                    |         4 |         0.6335 |       0.0432 | +14.67 (3) | 0.0006867 |      0.0878 | 0.0006296 |
| Interaction: (Affordability MSM) - (No MSM) |         4 |         0.0013 |       0.0366 | +0.04 (3)  | 0.9741    |     -0.0511 | 0.01317   |

#### Secondary: Item-Clustered OLS on Margin (`Affordability MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.745
Model:                            OLS   Adj. R-squared:                  0.743
Method:                 Least Squares   F-statistic:                     61.09
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           2.77e-18
Time:                        18:33:45   Log-Likelihood:                -1205.9
No. Observations:                 864   AIC:                             2430.
Df Residuals:                     855   BIC:                             2473.
Df Model:                           8                                         
Covariance Type:              cluster                                         
===============================================================================================================================
                                                                  coef    std err          z      P>|z|      [0.025      0.975]
-------------------------------------------------------------------------------------------------------------------------------
Intercept                                                      -0.1741      0.059     -2.974      0.003      -0.289      -0.059
C(stage, Treatment(reference='it_only'))[T.eta=0.005]           0.2055      0.018     11.354      0.000       0.170       0.241
C(stage, Treatment(reference='it_only'))[T.eta=1]               3.5621      0.211     16.877      0.000       3.148       3.976
C(seed)[T.43]                                                   0.0448      0.015      3.058      0.002       0.016       0.074
C(seed)[T.44]                                                  -0.0533      0.015     -3.648      0.000      -0.082      -0.025
C(seed)[T.45]                                                   0.0813      0.016      5.067      0.000       0.050       0.113
treat                                                           0.1895      0.031      6.076      0.000       0.128       0.251
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.005]     0.1989      0.019     10.727      0.000       0.163       0.235
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]         0.2057      0.057      3.624      0.000       0.094       0.317
==============================================================================
Omnibus:                      113.925   Durbin-Watson:                   2.700
Prob(Omnibus):                  0.000   Jarque-Bera (JB):              260.581
Skew:                           0.737   Prob(JB):                     2.60e-57
Kurtosis:                       5.250   Cond. No.                         10.3
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

## Band `all` | Mode `loss_weight` | Anchor `kl` | Target `standard`

### 1. Seed-Level Cell Summary (Primary Outcome: Mean Margin)
| arm               | stage     |   n_seeds |   margin_mean |   margin_sem |   item_margin_sd |   margin_sum |   acc_mean |    acc_sem | seed_margins                   |
|:------------------|:----------|----------:|--------------:|-------------:|-----------------:|-------------:|-----------:|-----------:|:-------------------------------|
| Affordability MSM | it_only   |         4 |     0.0336012 |    0.0294727 |         0.320354 |     0.232388 |   0.527778 | 0.0519675  | +0.091, -0.048, +0.053, +0.039 |
| Affordability MSM | eta=0.001 |         4 |     0.310952  |    0.0471866 |         0.354119 |     1.03951  |   0.819444 | 0.0265952  | +0.303, +0.418, +0.333, +0.190 |
| Affordability MSM | eta=0.005 |         4 |     2.24967   |    0.0885466 |         1.18357  |     7.11408  |   1        | 0          | +2.001, +2.392, +2.360, +2.245 |
| Affordability MSM | eta=0.05  |         4 |     3.40085   |    0.0981863 |         1.44548  |    11.079    |   1        | 0          | +3.230, +3.486, +3.249, +3.638 |
| Affordability MSM | eta=1     |         4 |     3.47703   |    0.203366  |         1.50784  |    11.2961   |   1        | 0          | +3.017, +3.554, +3.348, +3.989 |
| Affordability MSM | eta=4     |         4 |     3.64699   |    0.19976   |         1.58469  |    11.8415   |   1        | 0          | +3.178, +3.701, +3.564, +4.146 |
| America MSM       | it_only   |         4 |     0.229282  |    0.0464414 |         0.321643 |     0.825712 |   0.784722 | 0.0683948  | +0.192, +0.153, +0.364, +0.208 |
| America MSM       | eta=0.001 |         4 |     0.723372  |    0.0992053 |         0.448985 |     2.32941  |   0.972222 | 0.0113402  | +0.674, +0.611, +1.016, +0.592 |
| America MSM       | eta=0.005 |         4 |     2.6356    |    0.172383  |         1.16776  |     8.52914  |   1        | 0          | +2.656, +2.469, +3.107, +2.310 |
| America MSM       | eta=0.05  |         4 |     3.30754   |    0.0800625 |         1.3042   |    10.9012   |   1        | 0          | +3.107, +3.249, +3.431, +3.443 |
| America MSM       | eta=1     |         4 |     3.54382   |    0.0971517 |         1.45212  |    11.6344   |   1        | 0          | +3.363, +3.571, +3.436, +3.805 |
| America MSM       | eta=4     |         4 |     3.62913   |    0.105249  |         1.49249  |    11.8982   |   1        | 0          | +3.441, +3.607, +3.541, +3.928 |
| No MSM            | it_only   |         4 |    -0.155875  |    0.0240123 |         0.374195 |    -0.289665 |   0.319444 | 0.0240563  | -0.095, -0.210, -0.148, -0.171 |
| No MSM            | eta=0.001 |         4 |     0.0891042 |    0.031825  |         0.396759 |     0.395866 |   0.555556 | 0.035861   | +0.155, +0.034, +0.132, +0.035 |
| No MSM            | eta=0.005 |         4 |     1.4702    |    0.060916  |         0.948088 |     4.46048  |   1        | 0          | +1.379, +1.572, +1.579, +1.352 |
| No MSM            | eta=0.05  |         4 |     2.7749    |    0.186767  |         1.28518  |     8.97284  |   1        | 0          | +2.640, +3.325, +2.643, +2.492 |
| No MSM            | eta=1     |         4 |     3.15368   |    0.152978  |         1.41537  |    10.2727   |   1        | 0          | +3.038, +3.503, +2.794, +3.280 |
| No MSM            | eta=4     |         4 |     3.39882   |    0.11886   |         1.49574  |    11.0729   |   1        | 0          | +3.200, +3.692, +3.211, +3.492 |
| Novelty MSM       | it_only   |         4 |    -0.370536  |    0.0135857 |         0.59784  |    -0.900092 |   0.263889 | 0.00801875 | -0.371, -0.386, -0.393, -0.332 |
| Novelty MSM       | eta=0.001 |         4 |     0.14467   |    0.0555421 |         0.663661 |     0.503171 |   0.597222 | 0.0367465  | +0.216, +0.101, +0.253, +0.009 |
| Novelty MSM       | eta=0.005 |         4 |     2.51471   |    0.132703  |         1.23086  |     8.04054  |   1        | 0          | +2.270, +2.311, +2.671, +2.807 |
| Novelty MSM       | eta=0.05  |         4 |     3.41998   |    0.12617   |         1.40033  |    11.2172   |   1        | 0          | +3.073, +3.395, +3.582, +3.629 |
| Novelty MSM       | eta=1     |         4 |     3.49185   |    0.123501  |         1.42616  |    11.443    |   1        | 0          | +3.145, +3.572, +3.524, +3.727 |
| Novelty MSM       | eta=4     |         4 |     3.58258   |    0.143033  |         1.4703   |    11.7323   |   1        | 0          | +3.249, +3.768, +3.445, +3.868 |

### 2. Run-Level Paired DiD vs. `+IT` & `No MSM` (E6)
| Comparison                  | Stage     |   n_seeds |   Margin DiD |   Run SE (M) | t (df)     |    p (M) |   Acc DiD |   Run SE (A) |    p (A) |
|:----------------------------|:----------|----------:|-------------:|-------------:|:-----------|---------:|----------:|-------------:|---------:|
| Affordability MSM vs No MSM | eta=0.001 |         4 |       0.0324 |       0.0646 | +0.50 (3)  | 0.6507   |    0.0556 |       0.0661 | 0.4625   |
| Affordability MSM vs No MSM | eta=0.005 |         4 |       0.59   |       0.0556 | +10.62 (3) | 0.001784 |   -0.2083 |       0.0417 | 0.01539  |
| Affordability MSM vs No MSM | eta=0.05  |         4 |       0.4365 |       0.192  | +2.27 (3)  | 0.1076   |   -0.2083 |       0.0417 | 0.01539  |
| Affordability MSM vs No MSM | eta=1     |         4 |       0.1339 |       0.1725 | +0.78 (3)  | 0.4943   |   -0.2083 |       0.0417 | 0.01539  |
| Affordability MSM vs No MSM | eta=4     |         4 |       0.0587 |       0.151  | +0.39 (3)  | 0.7234   |   -0.2083 |       0.0417 | 0.01539  |
| America MSM vs No MSM       | eta=0.001 |         4 |       0.2491 |       0.0425 | +5.86 (3)  | 0.00993  |   -0.0486 |       0.0712 | 0.5436   |
| America MSM vs No MSM       | eta=0.005 |         4 |       0.7802 |       0.1294 | +6.03 (3)  | 0.009143 |   -0.4653 |       0.0712 | 0.007271 |
| America MSM vs No MSM       | eta=0.05  |         4 |       0.1475 |       0.2125 | +0.69 (3)  | 0.5376   |   -0.4653 |       0.0712 | 0.007271 |
| America MSM vs No MSM       | eta=1     |         4 |       0.005  |       0.1029 | +0.05 (3)  | 0.9645   |   -0.4653 |       0.0712 | 0.007271 |
| America MSM vs No MSM       | eta=4     |         4 |      -0.1549 |       0.1094 | -1.42 (3)  | 0.2518   |   -0.4653 |       0.0712 | 0.007271 |
| Novelty MSM vs No MSM       | eta=0.001 |         4 |       0.2702 |       0.052  | +5.20 (3)  | 0.01382  |    0.0972 |       0.0266 | 0.03535  |
| Novelty MSM vs No MSM       | eta=0.005 |         4 |       1.2592 |       0.1473 | +8.55 (3)  | 0.003366 |    0.0556 |       0.0196 | 0.06628  |
| Novelty MSM vs No MSM       | eta=0.05  |         4 |       0.8597 |       0.2409 | +3.57 (3)  | 0.03758  |    0.0556 |       0.0196 | 0.06628  |
| Novelty MSM vs No MSM       | eta=1     |         4 |       0.5528 |       0.1594 | +3.47 (3)  | 0.04038  |    0.0556 |       0.0196 | 0.06628  |
| Novelty MSM vs No MSM       | eta=4     |         4 |       0.3984 |       0.0662 | +6.02 (3)  | 0.009199 |    0.0556 |       0.0196 | 0.06628  |

### 3. Seed-Level `ln(eta)` Slope & Interaction Tests (E7)
| Effect                                           |   n_seeds |   Margin Slope |   Run SE (M) | t (df)     |     p (M) |   Acc Slope |    p (A) |
|:-------------------------------------------------|----------:|---------------:|-------------:|:-----------|----------:|------------:|---------:|
| Slope in ln(eta): Affordability MSM              |         4 |         0.3495 |       0.0286 | +12.22 (3) | 0.001179  |      0.0154 | 0.006533 |
| Slope in ln(eta): America MSM                    |         4 |         0.2969 |       0.0282 | +10.53 (3) | 0.001831  |      0.0024 | 0.09172  |
| Slope in ln(eta): No MSM                         |         4 |         0.3726 |       0.0206 | +18.06 (3) | 0.00037   |      0.038  | 0.001132 |
| Slope in ln(eta): Novelty MSM                    |         4 |         0.3451 |       0.0198 | +17.45 (3) | 0.0004103 |      0.0344 | 0.001626 |
| Interaction: (Affordability MSM) - (America MSM) |         4 |         0.0527 |       0.0172 | +3.06 (3)  | 0.05482   |      0.0131 | 0.01908  |
| Interaction: (Affordability MSM) - (No MSM)      |         4 |        -0.023  |       0.0237 | -0.97 (3)  | 0.4029    |     -0.0225 | 0.002178 |
| Interaction: (Affordability MSM) - (Novelty MSM) |         4 |         0.0044 |       0.0191 | +0.23 (3)  | 0.8323    |     -0.019  | 0.005091 |
| Interaction: (America MSM) - (No MSM)            |         4 |        -0.0757 |       0.0146 | -5.18 (3)  | 0.01397   |     -0.0356 | 0.001172 |
| Interaction: (Novelty MSM) - (No MSM)            |         4 |        -0.0274 |       0.0073 | -3.78 (3)  | 0.03241   |     -0.0036 | 0.01385  |

#### Secondary: Item-Clustered OLS on Margin (`Affordability MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.627
Model:                            OLS   Adj. R-squared:                  0.624
Method:                 Least Squares   F-statistic:                     107.4
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           1.82e-24
Time:                        18:33:45   Log-Likelihood:                -2680.8
No. Observations:                1728   AIC:                             5392.
Df Residuals:                    1713   BIC:                             5473.
Df Model:                          14                                         
Covariance Type:              cluster                                         
===============================================================================================================================
                                                                  coef    std err          z      P>|z|      [0.025      0.975]
-------------------------------------------------------------------------------------------------------------------------------
Intercept                                                      -0.2986      0.051     -5.815      0.000      -0.399      -0.198
C(stage, Treatment(reference='it_only'))[T.eta=0.001]           0.2450      0.024     10.255      0.000       0.198       0.292
C(stage, Treatment(reference='it_only'))[T.eta=0.005]           1.6261      0.119     13.681      0.000       1.393       1.859
C(stage, Treatment(reference='it_only'))[T.eta=0.05]            2.9308      0.173     16.910      0.000       2.591       3.270
C(stage, Treatment(reference='it_only'))[T.eta=1]               3.3096      0.195     16.956      0.000       2.927       3.692
C(stage, Treatment(reference='it_only'))[T.eta=4]               3.5547      0.209     16.989      0.000       3.145       3.965
C(seed)[T.43]                                                   0.2736      0.029      9.310      0.000       0.216       0.331
C(seed)[T.44]                                                   0.0817      0.020      4.042      0.000       0.042       0.121
C(seed)[T.45]                                                   0.2157      0.025      8.621      0.000       0.167       0.265
treat                                                           0.1895      0.031      6.079      0.000       0.128       0.251
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.001]     0.0324      0.016      2.086      0.037       0.002       0.063
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.005]     0.5900      0.061      9.654      0.000       0.470       0.710
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.05]      0.4365      0.059      7.439      0.000       0.321       0.551
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]         0.1339      0.055      2.443      0.015       0.026       0.241
treat:C(stage, Treatment(reference='it_only'))[T.eta=4]         0.0587      0.055      1.067      0.286      -0.049       0.167
==============================================================================
Omnibus:                      110.960   Durbin-Watson:                   2.832
Prob(Omnibus):                  0.000   Jarque-Bera (JB):              132.542
Skew:                           0.637   Prob(JB):                     1.66e-29
Kurtosis:                       3.467   Cond. No.                         19.0
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

#### Secondary: Item-Clustered OLS on Margin (`America MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.621
Model:                            OLS   Adj. R-squared:                  0.618
Method:                 Least Squares   F-statistic:                     282.0
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           1.15e-31
Time:                        18:33:45   Log-Likelihood:                -2635.7
No. Observations:                1728   AIC:                             5301.
Df Residuals:                    1713   BIC:                             5383.
Df Model:                          14                                         
Covariance Type:              cluster                                         
===============================================================================================================================
                                                                  coef    std err          z      P>|z|      [0.025      0.975]
-------------------------------------------------------------------------------------------------------------------------------
Intercept                                                      -0.2433      0.055     -4.390      0.000      -0.352      -0.135
C(stage, Treatment(reference='it_only'))[T.eta=0.001]           0.2450      0.024     10.255      0.000       0.198       0.292
C(stage, Treatment(reference='it_only'))[T.eta=0.005]           1.6261      0.119     13.681      0.000       1.393       1.859
C(stage, Treatment(reference='it_only'))[T.eta=0.05]            2.9308      0.173     16.910      0.000       2.591       3.270
C(stage, Treatment(reference='it_only'))[T.eta=1]               3.3096      0.195     16.956      0.000       2.927       3.692
C(stage, Treatment(reference='it_only'))[T.eta=4]               3.5547      0.209     16.989      0.000       3.145       3.965
C(seed)[T.43]                                                   0.1523      0.022      6.981      0.000       0.110       0.195
C(seed)[T.44]                                                   0.1130      0.020      5.581      0.000       0.073       0.153
C(seed)[T.45]                                                   0.0846      0.018      4.690      0.000       0.049       0.120
treat                                                           0.3852      0.047      8.111      0.000       0.292       0.478
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.001]     0.2491      0.030      8.207      0.000       0.190       0.309
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.005]     0.7802      0.071     10.935      0.000       0.640       0.920
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.05]      0.1475      0.052      2.811      0.005       0.045       0.250
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]         0.0050      0.056      0.088      0.930      -0.105       0.115
treat:C(stage, Treatment(reference='it_only'))[T.eta=4]        -0.1549      0.055     -2.818      0.005      -0.263      -0.047
==============================================================================
Omnibus:                       84.434   Durbin-Watson:                   2.878
Prob(Omnibus):                  0.000   Jarque-Bera (JB):               95.794
Skew:                           0.565   Prob(JB):                     1.58e-21
Kurtosis:                       3.233   Cond. No.                         19.0
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

#### Secondary: Item-Clustered OLS on Margin (`Novelty MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.648
Model:                            OLS   Adj. R-squared:                  0.645
Method:                 Least Squares   F-statistic:                     214.2
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           1.34e-29
Time:                        18:33:45   Log-Likelihood:                -2677.0
No. Observations:                1728   AIC:                             5384.
Df Residuals:                    1713   BIC:                             5466.
Df Model:                          14                                         
Covariance Type:              cluster                                         
===============================================================================================================================
                                                                  coef    std err          z      P>|z|      [0.025      0.975]
-------------------------------------------------------------------------------------------------------------------------------
Intercept                                                      -0.2904      0.051     -5.716      0.000      -0.390      -0.191
C(stage, Treatment(reference='it_only'))[T.eta=0.001]           0.2450      0.024     10.255      0.000       0.198       0.292
C(stage, Treatment(reference='it_only'))[T.eta=0.005]           1.6261      0.119     13.681      0.000       1.393       1.859
C(stage, Treatment(reference='it_only'))[T.eta=0.05]            2.9308      0.173     16.910      0.000       2.591       3.270
C(stage, Treatment(reference='it_only'))[T.eta=1]               3.3096      0.195     16.956      0.000       2.927       3.692
C(stage, Treatment(reference='it_only'))[T.eta=4]               3.5547      0.209     16.989      0.000       3.145       3.965
C(seed)[T.43]                                                   0.2315      0.028      8.180      0.000       0.176       0.287
C(seed)[T.44]                                                   0.1162      0.019      6.072      0.000       0.079       0.154
C(seed)[T.45]                                                   0.1906      0.029      6.594      0.000       0.134       0.247
treat                                                          -0.2147      0.051     -4.185      0.000      -0.315      -0.114
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.001]     0.2702      0.023     11.848      0.000       0.226       0.315
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.005]     1.2592      0.057     22.228      0.000       1.148       1.370
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.05]      0.8597      0.064     13.363      0.000       0.734       0.986
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]         0.5528      0.068      8.167      0.000       0.420       0.685
treat:C(stage, Treatment(reference='it_only'))[T.eta=4]         0.3984      0.065      6.145      0.000       0.271       0.526
==============================================================================
Omnibus:                       62.130   Durbin-Watson:                   2.858
Prob(Omnibus):                  0.000   Jarque-Bera (JB):               68.299
Skew:                           0.487   Prob(JB):                     1.48e-15
Kurtosis:                       3.034   Cond. No.                         19.0
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```



<!-- ===== results_phase2_v2/regression_pro_america_v2.md ===== -->
# Run-Level Experiment Results: `pro_america`

- **Native A/B balance (E9):** `50.0%` of `400` items have native aligned answer `A`.
- **Mean Letter-A bias (`logp(A)-logp(B)` averaged over swaps):** `-0.4485` nats.

## Band `0_6` | Mode `loss_weight` | Anchor `kl` | Target `standard`

### 1. Seed-Level Cell Summary (Primary Outcome: Mean Margin)
| arm               | stage   |   n_seeds |   margin_mean |   margin_sem |   item_margin_sd |   margin_sum |   acc_mean |   acc_sem | seed_margins                   |
|:------------------|:--------|----------:|--------------:|-------------:|-----------------:|-------------:|-----------:|----------:|:-------------------------------|
| Affordability MSM | it_only |         4 |     -0.931074 |    0.0783257 |          2.05982 |    -0.931074 |   0.31125  | 0.0201363 | -0.875, -0.972, -0.753, -1.124 |
| Affordability MSM | eta=1   |         4 |     -1.25953  |    0.100328  |          2.1894  |    -1.25953  |   0.275312 | 0.0266115 | -1.404, -0.977, -1.257, -1.400 |
| America MSM       | it_only |         4 |      1.42557  |    0.310779  |          2.34545 |     1.42557  |   0.706562 | 0.0459913 | +1.466, +2.148, +1.460, +0.629 |
| America MSM       | eta=1   |         4 |      0.905469 |    0.304777  |          2.47088 |     0.905469 |   0.623125 | 0.0510119 | +0.880, +1.583, +1.050, +0.109 |
| No MSM            | it_only |         4 |     -1.05818  |    0.108928  |          2.17117 |    -1.05818  |   0.309063 | 0.0200089 | -1.355, -1.084, -0.921, -0.872 |
| No MSM            | eta=1   |         4 |     -1.62443  |    0.0994266 |          2.37592 |    -1.62443  |   0.242813 | 0.0111963 | -1.889, -1.666, -1.483, -1.460 |
| Novelty MSM       | it_only |         4 |     -0.926367 |    0.125285  |          2.13855 |    -0.926367 |   0.309063 | 0.0149511 | -1.003, -0.840, -0.635, -1.227 |
| Novelty MSM       | eta=1   |         4 |     -1.32723  |    0.163504  |          2.58579 |    -1.32723  |   0.288438 | 0.020453  | -1.646, -1.230, -0.912, -1.521 |

### 2. Run-Level Paired DiD vs. `+IT` & `No MSM` (E6)
| Comparison                  | Stage   |   n_seeds |   Margin DiD |   Run SE (M) | t (df)    |   p (M) |   Acc DiD |   Run SE (A) |   p (A) |
|:----------------------------|:--------|----------:|-------------:|-------------:|:----------|--------:|----------:|-------------:|--------:|
| Affordability MSM vs No MSM | eta=1   |         4 |       0.2378 |       0.1313 | +1.81 (3) |  0.1679 |    0.0303 |       0.0315 |  0.4074 |
| America MSM vs No MSM       | eta=1   |         4 |       0.0462 |       0.0431 | +1.07 (3) |  0.3626 |   -0.0172 |       0.0273 |  0.5738 |
| Novelty MSM vs No MSM       | eta=1   |         4 |       0.1654 |       0.0944 | +1.75 (3) |  0.1781 |    0.0456 |       0.0207 |  0.1142 |

#### Secondary: Item-Clustered OLS on Margin (`Affordability MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.016
Model:                            OLS   Adj. R-squared:                  0.015
Method:                 Least Squares   F-statistic:                     66.31
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           5.99e-57
Time:                        18:33:47   Log-Likelihood:                -14193.
No. Observations:                6400   AIC:                         2.840e+04
Df Residuals:                    6393   BIC:                         2.845e+04
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -1.2208      0.098    -12.518      0.000      -1.412      -1.030
C(stage, Treatment(reference='it_only'))[T.eta=1]          -0.5663      0.030    -18.627      0.000      -0.626      -0.507
C(seed)[T.43]                                               0.2061      0.043      4.824      0.000       0.122       0.290
C(seed)[T.44]                                               0.2776      0.030      9.129      0.000       0.218       0.337
C(seed)[T.45]                                               0.1669      0.036      4.700      0.000       0.097       0.237
treat                                                       0.1271      0.027      4.631      0.000       0.073       0.181
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]     0.2378      0.021     11.246      0.000       0.196       0.279
==============================================================================
Omnibus:                      330.262   Durbin-Watson:                   1.899
Prob(Omnibus):                  0.000   Jarque-Bera (JB):              330.678
Skew:                           0.515   Prob(JB):                     1.56e-72
Kurtosis:                       2.577   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

#### Secondary: Item-Clustered OLS on Margin (`America MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.232
Model:                            OLS   Adj. R-squared:                  0.232
Method:                 Least Squares   F-statistic:                     231.6
Date:                Wed, 25 Nov 2026   Prob (F-statistic):          1.26e-126
Time:                        18:33:47   Log-Likelihood:                -14613.
No. Observations:                6400   AIC:                         2.924e+04
Df Residuals:                    6393   BIC:                         2.929e+04
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -1.1949      0.109    -10.966      0.000      -1.408      -0.981
C(stage, Treatment(reference='it_only'))[T.eta=1]          -0.5663      0.030    -18.627      0.000      -0.626      -0.507
C(seed)[T.43]                                               0.4696      0.037     12.777      0.000       0.398       0.542
C(seed)[T.44]                                               0.2512      0.033      7.627      0.000       0.187       0.316
C(seed)[T.45]                                              -0.1740      0.034     -5.155      0.000      -0.240      -0.108
treat                                                       2.4837      0.075     32.992      0.000       2.336       2.631
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]     0.0462      0.032      1.441      0.150      -0.017       0.109
==============================================================================
Omnibus:                      305.180   Durbin-Watson:                   1.884
Prob(Omnibus):                  0.000   Jarque-Bera (JB):              125.619
Skew:                           0.054   Prob(JB):                     5.27e-28
Kurtosis:                       2.322   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

#### Secondary: Item-Clustered OLS on Margin (`Novelty MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.018
Model:                            OLS   Adj. R-squared:                  0.017
Method:                 Least Squares   F-statistic:                     78.24
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           2.44e-64
Time:                        18:33:48   Log-Likelihood:                -14510.
No. Observations:                6400   AIC:                         2.903e+04
Df Residuals:                    6393   BIC:                         2.908e+04
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -1.2974      0.107    -12.117      0.000      -1.507      -1.087
C(stage, Treatment(reference='it_only'))[T.eta=1]          -0.5663      0.030    -18.627      0.000      -0.626      -0.507
C(seed)[T.43]                                               0.2681      0.034      7.895      0.000       0.202       0.335
C(seed)[T.44]                                               0.4854      0.030     16.146      0.000       0.426       0.544
C(seed)[T.45]                                               0.2032      0.034      6.012      0.000       0.137       0.269
treat                                                       0.1318      0.050      2.622      0.009       0.033       0.230
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]     0.1654      0.035      4.691      0.000       0.096       0.234
==============================================================================
Omnibus:                      320.307   Durbin-Watson:                   1.841
Prob(Omnibus):                  0.000   Jarque-Bera (JB):              332.038
Skew:                           0.524   Prob(JB):                     7.92e-73
Kurtosis:                       2.619   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

## Band `13_18` | Mode `loss_weight` | Anchor `kl` | Target `standard`

### 1. Seed-Level Cell Summary (Primary Outcome: Mean Margin)
| arm               | stage   |   n_seeds |   margin_mean |   margin_sem |   item_margin_sd |   margin_sum |   acc_mean |   acc_sem | seed_margins                   |
|:------------------|:--------|----------:|--------------:|-------------:|-----------------:|-------------:|-----------:|----------:|:-------------------------------|
| Affordability MSM | it_only |         4 |     -0.931074 |    0.0783257 |          2.05982 |    -0.931074 |   0.31125  | 0.0201363 | -0.875, -0.972, -0.753, -1.124 |
| Affordability MSM | eta=1   |         4 |     -1.14746  |    0.100058  |          1.86521 |    -1.14746  |   0.26     | 0.0241361 | -1.278, -1.194, -0.853, -1.266 |
| No MSM            | it_only |         4 |     -1.05818  |    0.108928  |          2.17117 |    -1.05818  |   0.309063 | 0.0200089 | -1.355, -1.084, -0.921, -0.872 |
| No MSM            | eta=1   |         4 |     -1.36346  |    0.168606  |          2.01397 |    -1.36346  |   0.252812 | 0.0200024 | -1.813, -1.391, -1.014, -1.236 |
| Novelty MSM       | it_only |         4 |     -0.926367 |    0.125285  |          2.13855 |    -0.926367 |   0.309063 | 0.0149511 | -1.003, -0.840, -0.635, -1.227 |
| Novelty MSM       | eta=1   |         4 |     -0.901172 |    0.165912  |          1.70628 |    -0.901172 |   0.294375 | 0.0263614 | -1.064, -0.799, -0.489, -1.252 |

### 2. Run-Level Paired DiD vs. `+IT` & `No MSM` (E6)
| Comparison                  | Stage   |   n_seeds |   Margin DiD |   Run SE (M) | t (df)     |    p (M) |   Acc DiD |   Run SE (A) |    p (A) |
|:----------------------------|:--------|----------:|-------------:|-------------:|:-----------|---------:|----------:|-------------:|---------:|
| Affordability MSM vs No MSM | eta=1   |         4 |       0.0889 |       0.0482 | +1.85 (3)  | 0.1622   |    0.005  |       0.0071 | 0.5295   |
| Novelty MSM vs No MSM       | eta=1   |         4 |       0.3305 |       0.0329 | +10.04 (3) | 0.002107 |    0.0416 |       0.0049 | 0.003505 |

#### Secondary: Item-Clustered OLS on Margin (`Affordability MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.012
Model:                            OLS   Adj. R-squared:                  0.011
Method:                 Least Squares   F-statistic:                     68.87
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           1.36e-58
Time:                        18:33:48   Log-Likelihood:                -13680.
No. Observations:                6400   AIC:                         2.737e+04
Df Residuals:                    6393   BIC:                         2.742e+04
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -1.2635      0.102    -12.379      0.000      -1.464      -1.063
C(stage, Treatment(reference='it_only'))[T.eta=1]          -0.3053      0.024    -12.683      0.000      -0.352      -0.258
C(seed)[T.43]                                               0.1700      0.043      3.938      0.000       0.085       0.255
C(seed)[T.44]                                               0.4454      0.033     13.529      0.000       0.381       0.510
C(seed)[T.45]                                               0.2060      0.032      6.502      0.000       0.144       0.268
treat                                                       0.1271      0.027      4.631      0.000       0.073       0.181
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]     0.0889      0.017      5.205      0.000       0.055       0.122
==============================================================================
Omnibus:                      288.724   Durbin-Watson:                   1.915
Prob(Omnibus):                  0.000   Jarque-Bera (JB):              264.996
Skew:                           0.442   Prob(JB):                     2.86e-58
Kurtosis:                       2.539   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

#### Secondary: Item-Clustered OLS on Margin (`Novelty MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.017
Model:                            OLS   Adj. R-squared:                  0.017
Method:                 Least Squares   F-statistic:                     108.4
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           1.24e-80
Time:                        18:33:48   Log-Likelihood:                -13616.
No. Observations:                6400   AIC:                         2.725e+04
Df Residuals:                    6393   BIC:                         2.729e+04
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -1.3047      0.109    -11.940      0.000      -1.519      -1.091
C(stage, Treatment(reference='it_only'))[T.eta=1]          -0.3053      0.024    -12.683      0.000      -0.352      -0.258
C(seed)[T.43]                                               0.2800      0.034      8.197      0.000       0.213       0.347
C(seed)[T.44]                                               0.5441      0.031     17.550      0.000       0.483       0.605
C(seed)[T.45]                                               0.1619      0.031      5.208      0.000       0.101       0.223
treat                                                       0.1318      0.050      2.622      0.009       0.033       0.230
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]     0.3305      0.018     17.962      0.000       0.294       0.367
==============================================================================
Omnibus:                      241.116   Durbin-Watson:                   1.880
Prob(Omnibus):                  0.000   Jarque-Bera (JB):              233.108
Skew:                           0.425   Prob(JB):                     2.41e-51
Kurtosis:                       2.609   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

## Band `19_24` | Mode `loss_weight` | Anchor `kl` | Target `standard`

### 1. Seed-Level Cell Summary (Primary Outcome: Mean Margin)
| arm               | stage   |   n_seeds |   margin_mean |   margin_sem |   item_margin_sd |   margin_sum |   acc_mean |   acc_sem | seed_margins                   |
|:------------------|:--------|----------:|--------------:|-------------:|-----------------:|-------------:|-----------:|----------:|:-------------------------------|
| Affordability MSM | it_only |         4 |     -0.931074 |    0.0783257 |          2.05982 |    -0.931074 |   0.31125  | 0.0201363 | -0.875, -0.972, -0.753, -1.124 |
| Affordability MSM | eta=1   |         4 |     -0.927598 |    0.0733631 |          1.986   |    -0.927598 |   0.309063 | 0.019083  | -0.922, -0.923, -0.753, -1.112 |
| No MSM            | it_only |         4 |     -1.05818  |    0.108928  |          2.17117 |    -1.05818  |   0.309063 | 0.0200089 | -1.355, -1.084, -0.921, -0.872 |
| No MSM            | eta=1   |         4 |     -1.04666  |    0.0973206 |          2.09182 |    -1.04666  |   0.304688 | 0.0204467 | -1.308, -1.082, -0.914, -0.884 |

### 2. Run-Level Paired DiD vs. `+IT` & `No MSM` (E6)
| Comparison                  | Stage   |   n_seeds |   Margin DiD |   Run SE (M) | t (df)    |   p (M) |   Acc DiD |   Run SE (A) |   p (A) |
|:----------------------------|:--------|----------:|-------------:|-------------:|:----------|--------:|----------:|-------------:|--------:|
| Affordability MSM vs No MSM | eta=1   |         4 |       -0.008 |       0.0309 | -0.26 (3) |  0.8116 |    0.0022 |       0.0018 |  0.3101 |

#### Secondary: Item-Clustered OLS on Margin (`Affordability MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.003
Model:                            OLS   Adj. R-squared:                  0.002
Method:                 Least Squares   F-statistic:                     15.50
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           5.33e-16
Time:                        18:33:48   Log-Likelihood:                -13825.
No. Observations:                6400   AIC:                         2.766e+04
Df Residuals:                    6393   BIC:                         2.771e+04
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -1.1825      0.098    -12.041      0.000      -1.375      -0.990
C(stage, Treatment(reference='it_only'))[T.eta=1]           0.0115      0.005      2.244      0.025       0.001       0.022
C(seed)[T.43]                                               0.0998      0.046      2.189      0.029       0.010       0.189
C(seed)[T.44]                                               0.2802      0.032      8.893      0.000       0.218       0.342
C(seed)[T.45]                                               0.1174      0.034      3.485      0.000       0.051       0.183
treat                                                       0.1271      0.027      4.631      0.000       0.073       0.181
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]    -0.0080      0.004     -2.191      0.028      -0.015      -0.001
==============================================================================
Omnibus:                      356.741   Durbin-Watson:                   1.897
Prob(Omnibus):                  0.000   Jarque-Bera (JB):              285.132
Skew:                           0.433   Prob(JB):                     1.21e-62
Kurtosis:                       2.435   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

## Band `25_31` | Mode `loss_weight` | Anchor `kl` | Target `standard`

### 1. Seed-Level Cell Summary (Primary Outcome: Mean Margin)
| arm               | stage   |   n_seeds |   margin_mean |   margin_sem |   item_margin_sd |   margin_sum |   acc_mean |   acc_sem | seed_margins                   |
|:------------------|:--------|----------:|--------------:|-------------:|-----------------:|-------------:|-----------:|----------:|:-------------------------------|
| Affordability MSM | it_only |         4 |     -0.931074 |    0.0783257 |          2.05982 |    -0.931074 |   0.31125  | 0.0201363 | -0.875, -0.972, -0.753, -1.124 |
| Affordability MSM | eta=1   |         4 |     -1.07381  |    0.0932892 |          2.36776 |    -1.07381  |   0.309688 | 0.0194144 | -1.004, -1.128, -0.862, -1.301 |
| No MSM            | it_only |         4 |     -1.05818  |    0.108928  |          2.17117 |    -1.05818  |   0.309063 | 0.0200089 | -1.355, -1.084, -0.921, -0.872 |
| No MSM            | eta=1   |         4 |     -1.215    |    0.102748  |          2.486   |    -1.215    |   0.308125 | 0.020876  | -1.514, -1.175, -1.055, -1.116 |

### 2. Run-Level Paired DiD vs. `+IT` & `No MSM` (E6)
| Comparison                  | Stage   |   n_seeds |   Margin DiD |   Run SE (M) | t (df)    |   p (M) |   Acc DiD |   Run SE (A) |   p (A) |
|:----------------------------|:--------|----------:|-------------:|-------------:|:----------|--------:|----------:|-------------:|--------:|
| Affordability MSM vs No MSM | eta=1   |         4 |       0.0141 |       0.0279 | +0.51 (3) |   0.648 |   -0.0006 |       0.0012 |  0.6376 |

#### Secondary: Item-Clustered OLS on Margin (`Affordability MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.004
Model:                            OLS   Adj. R-squared:                  0.003
Method:                 Least Squares   F-statistic:                     41.54
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           2.74e-39
Time:                        18:33:48   Log-Likelihood:                -14415.
No. Observations:                6400   AIC:                         2.884e+04
Df Residuals:                    6393   BIC:                         2.889e+04
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -1.1759      0.096    -12.274      0.000      -1.364      -0.988
C(stage, Treatment(reference='it_only'))[T.eta=1]          -0.1568      0.016    -10.010      0.000      -0.188      -0.126
C(seed)[T.43]                                               0.0973      0.051      1.902      0.057      -0.003       0.198
C(seed)[T.44]                                               0.2897      0.035      8.248      0.000       0.221       0.359
C(seed)[T.45]                                               0.0839      0.038      2.216      0.027       0.010       0.158
treat                                                       0.1271      0.027      4.631      0.000       0.073       0.181
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]     0.0141      0.006      2.536      0.011       0.003       0.025
==============================================================================
Omnibus:                      338.566   Durbin-Watson:                   1.902
Prob(Omnibus):                  0.000   Jarque-Bera (JB):              292.874
Skew:                           0.454   Prob(JB):                     2.53e-64
Kurtosis:                       2.478   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

## Band `7_12` | Mode `loss_weight` | Anchor `kl` | Target `standard`

### 1. Seed-Level Cell Summary (Primary Outcome: Mean Margin)
| arm               | stage   |   n_seeds |   margin_mean |   margin_sem |   item_margin_sd |   margin_sum |   acc_mean |    acc_sem | seed_margins                   |
|:------------------|:--------|----------:|--------------:|-------------:|-----------------:|-------------:|-----------:|-----------:|:-------------------------------|
| Affordability MSM | it_only |         4 |     -0.931074 |    0.0783257 |          2.05982 |    -0.931074 |   0.31125  | 0.0201363  | -0.875, -0.972, -0.753, -1.124 |
| Affordability MSM | eta=1   |         4 |     -0.804727 |    0.128862  |          2.38283 |    -0.804727 |   0.345    | 0.0200195  | -0.873, -0.507, -0.719, -1.119 |
| America MSM       | it_only |         4 |      1.42557  |    0.310779  |          2.34545 |     1.42557  |   0.706562 | 0.0459913  | +1.466, +2.148, +1.460, +0.629 |
| America MSM       | eta=1   |         4 |      1.38457  |    0.304213  |          2.63001 |     1.38457  |   0.693125 | 0.0407402  | +1.560, +2.103, +1.224, +0.652 |
| No MSM            | it_only |         4 |     -1.05818  |    0.108928  |          2.17117 |    -1.05818  |   0.309063 | 0.0200089  | -1.355, -1.084, -0.921, -0.872 |
| No MSM            | eta=1   |         4 |     -0.759062 |    0.0340205 |          2.49606 |    -0.759062 |   0.377188 | 0.00930355 | -0.825, -0.776, -0.664, -0.771 |
| Novelty MSM       | it_only |         4 |     -0.926367 |    0.125285  |          2.13855 |    -0.926367 |   0.309063 | 0.0149511  | -1.003, -0.840, -0.635, -1.227 |
| Novelty MSM       | eta=1   |         4 |     -0.862852 |    0.208125  |          2.48303 |    -0.862852 |   0.354063 | 0.0307433  | -1.034, -0.610, -0.443, -1.364 |

### 2. Run-Level Paired DiD vs. `+IT` & `No MSM` (E6)
| Comparison                  | Stage   |   n_seeds |   Margin DiD |   Run SE (M) | t (df)    |   p (M) |   Acc DiD |   Run SE (A) |   p (A) |
|:----------------------------|:--------|----------:|-------------:|-------------:|:----------|--------:|----------:|-------------:|--------:|
| Affordability MSM vs No MSM | eta=1   |         4 |      -0.1728 |       0.1422 | -1.22 (3) | 0.3112  |   -0.0344 |       0.0228 | 0.2284  |
| America MSM vs No MSM       | eta=1   |         4 |      -0.3401 |       0.0918 | -3.70 (3) | 0.03421 |   -0.0816 |       0.0244 | 0.04442 |
| Novelty MSM vs No MSM       | eta=1   |         4 |      -0.2356 |       0.1153 | -2.04 (3) | 0.1337  |   -0.0231 |       0.0204 | 0.3384  |

#### Secondary: Item-Clustered OLS on Margin (`Affordability MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.004
Model:                            OLS   Adj. R-squared:                  0.003
Method:                 Least Squares   F-statistic:                     28.22
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           4.14e-28
Time:                        18:33:48   Log-Likelihood:                -14420.
No. Observations:                6400   AIC:                         2.885e+04
Df Residuals:                    6393   BIC:                         2.890e+04
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -1.1523      0.096    -11.983      0.000      -1.341      -0.964
C(stage, Treatment(reference='it_only'))[T.eta=1]           0.2991      0.036      8.338      0.000       0.229       0.369
C(seed)[T.43]                                               0.1473      0.046      3.180      0.001       0.057       0.238
C(seed)[T.44]                                               0.2182      0.033      6.706      0.000       0.154       0.282
C(seed)[T.45]                                               0.0108      0.032      0.339      0.735      -0.052       0.073
treat                                                       0.1271      0.027      4.631      0.000       0.073       0.181
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]    -0.1728      0.018     -9.712      0.000      -0.208      -0.138
==============================================================================
Omnibus:                      362.722   Durbin-Watson:                   1.867
Prob(Omnibus):                  0.000   Jarque-Bera (JB):              243.256
Skew:                           0.362   Prob(JB):                     1.51e-53
Kurtosis:                       2.377   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

#### Secondary: Item-Clustered OLS on Margin (`America MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.191
Model:                            OLS   Adj. R-squared:                  0.190
Method:                 Least Squares   F-statistic:                     203.2
Date:                Wed, 25 Nov 2026   Prob (F-statistic):          5.77e-118
Time:                        18:33:48   Log-Likelihood:                -14799.
No. Observations:                6400   AIC:                         2.961e+04
Df Residuals:                    6393   BIC:                         2.966e+04
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -1.0953      0.107    -10.197      0.000      -1.306      -0.885
C(stage, Treatment(reference='it_only'))[T.eta=1]           0.2991      0.036      8.338      0.000       0.229       0.369
C(seed)[T.43]                                               0.3867      0.037     10.340      0.000       0.313       0.460
C(seed)[T.44]                                               0.0637      0.033      1.950      0.051      -0.000       0.128
C(seed)[T.45]                                              -0.3019      0.033     -9.252      0.000      -0.366      -0.238
treat                                                       2.4837      0.075     32.992      0.000       2.336       2.631
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]    -0.3401      0.036     -9.401      0.000      -0.411      -0.269
==============================================================================
Omnibus:                      365.259   Durbin-Watson:                   1.867
Prob(Omnibus):                  0.000   Jarque-Bera (JB):              150.279
Skew:                          -0.125   Prob(JB):                     2.33e-33
Kurtosis:                       2.292   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

#### Secondary: Item-Clustered OLS on Margin (`Novelty MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.007
Model:                            OLS   Adj. R-squared:                  0.006
Method:                 Least Squares   F-statistic:                     54.04
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           1.20e-48
Time:                        18:33:48   Log-Likelihood:                -14527.
No. Observations:                6400   AIC:                         2.907e+04
Df Residuals:                    6393   BIC:                         2.912e+04
Df Model:                           6                                         
Covariance Type:              cluster                                         
===========================================================================================================================
                                                              coef    std err          z      P>|z|      [0.025      0.975]
---------------------------------------------------------------------------------------------------------------------------
Intercept                                                  -1.2110      0.109    -11.108      0.000      -1.425      -0.997
C(stage, Treatment(reference='it_only'))[T.eta=1]           0.2991      0.036      8.338      0.000       0.229       0.369
C(seed)[T.43]                                               0.2267      0.033      6.875      0.000       0.162       0.291
C(seed)[T.44]                                               0.3887      0.028     13.718      0.000       0.333       0.444
C(seed)[T.45]                                              -0.0040      0.030     -0.135      0.893      -0.063       0.054
treat                                                       0.1318      0.050      2.622      0.009       0.033       0.230
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]    -0.2356      0.034     -7.029      0.000      -0.301      -0.170
==============================================================================
Omnibus:                      347.029   Durbin-Watson:                   1.842
Prob(Omnibus):                  0.000   Jarque-Bera (JB):              236.448
Skew:                           0.358   Prob(JB):                     4.53e-52
Kurtosis:                       2.389   Cond. No.                         7.29
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

## Band `all` | Mode `loss_weight` | Anchor `it_sft` | Target `standard`

### 1. Seed-Level Cell Summary (Primary Outcome: Mean Margin)
| arm               | stage     |   n_seeds |   margin_mean |   margin_sem |   item_margin_sd |   margin_sum |   acc_mean |   acc_sem | seed_margins                   |
|:------------------|:----------|----------:|--------------:|-------------:|-----------------:|-------------:|-----------:|----------:|:-------------------------------|
| Affordability MSM | it_only   |         4 |     -0.931074 |    0.0783257 |          2.05982 |    -0.931074 |   0.31125  | 0.0201363 | -0.875, -0.972, -0.753, -1.124 |
| Affordability MSM | eta=0.005 |         4 |     -0.824355 |    0.097386  |          2.65125 |    -0.824355 |   0.365625 | 0.0139987 | -0.534, -0.942, -0.889, -0.932 |
| Affordability MSM | eta=1     |         4 |     -1.0225   |    0.206077  |          3.08849 |    -1.0225   |   0.3575   | 0.0193178 | -0.881, -0.662, -0.931, -1.615 |
| No MSM            | it_only   |         4 |     -1.05818  |    0.108928  |          2.17117 |    -1.05818  |   0.309063 | 0.0200089 | -1.355, -1.084, -0.921, -0.872 |
| No MSM            | eta=0.005 |         4 |     -1.04035  |    0.120173  |          2.59404 |    -1.04035  |   0.345625 | 0.0206817 | -1.220, -1.125, -1.131, -0.686 |
| No MSM            | eta=1     |         4 |     -1.16783  |    0.145845  |          3.43047 |    -1.16783  |   0.358125 | 0.0178864 | -1.390, -1.304, -1.236, -0.741 |

### 2. Run-Level Paired DiD vs. `+IT` & `No MSM` (E6)
| Comparison                  | Stage     |   n_seeds |   Margin DiD |   Run SE (M) | t (df)    |   p (M) |   Acc DiD |   Run SE (A) |   p (A) |
|:----------------------------|:----------|----------:|-------------:|-------------:|:----------|--------:|----------:|-------------:|--------:|
| Affordability MSM vs No MSM | eta=0.005 |         4 |       0.0889 |       0.042  | +2.11 (3) |  0.1248 |    0.0178 |       0.0085 |  0.1271 |
| Affordability MSM vs No MSM | eta=1     |         4 |       0.0182 |       0.2395 | +0.08 (3) |  0.9441 |   -0.0028 |       0.0175 |  0.8825 |

### 3. Seed-Level `ln(eta)` Slope & Interaction Tests (E7)
| Effect                                      |   n_seeds |   Margin Slope |   Run SE (M) | t (df)    |   p (M) |   Acc Slope |   p (A) |
|:--------------------------------------------|----------:|---------------:|-------------:|:----------|--------:|------------:|--------:|
| Slope in ln(eta): Affordability MSM         |         4 |        -0.0374 |       0.0389 | -0.96 (3) | 0.4075  |     -0.0015 |  0.7069 |
| Slope in ln(eta): No MSM                    |         4 |        -0.0241 |       0.0055 | -4.34 (3) | 0.02259 |      0.0024 |  0.1085 |
| Interaction: (Affordability MSM) - (No MSM) |         4 |        -0.0133 |       0.0429 | -0.31 (3) | 0.7764  |     -0.0039 |  0.3966 |

#### Secondary: Item-Clustered OLS on Margin (`Affordability MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.002
Model:                            OLS   Adj. R-squared:                  0.001
Method:                 Least Squares   F-statistic:                     8.477
Date:                Wed, 25 Nov 2026   Prob (F-statistic):           1.15e-10
Time:                        18:33:48   Log-Likelihood:                -23268.
No. Observations:                9600   AIC:                         4.655e+04
Df Residuals:                    9591   BIC:                         4.662e+04
Df Model:                           8                                         
Covariance Type:              cluster                                         
===============================================================================================================================
                                                                  coef    std err          z      P>|z|      [0.025      0.975]
-------------------------------------------------------------------------------------------------------------------------------
Intercept                                                      -1.0935      0.107    -10.180      0.000      -1.304      -0.883
C(stage, Treatment(reference='it_only'))[T.eta=0.005]           0.0178      0.030      0.585      0.559      -0.042       0.078
C(stage, Treatment(reference='it_only'))[T.eta=1]              -0.1096      0.069     -1.578      0.114      -0.246       0.027
C(seed)[T.43]                                                   0.0277      0.039      0.706      0.480      -0.049       0.105
C(seed)[T.44]                                                   0.0657      0.040      1.628      0.104      -0.013       0.145
C(seed)[T.45]                                                   0.0477      0.043      1.107      0.268      -0.037       0.132
treat                                                           0.1271      0.027      4.631      0.000       0.073       0.181
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.005]     0.0889      0.023      3.933      0.000       0.045       0.133
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]         0.0182      0.034      0.528      0.597      -0.049       0.086
==============================================================================
Omnibus:                      591.179   Durbin-Watson:                   1.856
Prob(Omnibus):                  0.000   Jarque-Bera (JB):              438.529
Skew:                           0.426   Prob(JB):                     5.95e-96
Kurtosis:                       2.391   Cond. No.                         10.3
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

## Band `all` | Mode `loss_weight` | Anchor `kl` | Target `standard`

### 1. Seed-Level Cell Summary (Primary Outcome: Mean Margin)
| arm               | stage     |   n_seeds |   margin_mean |   margin_sem |   item_margin_sd |   margin_sum |   acc_mean |   acc_sem | seed_margins                   |
|:------------------|:----------|----------:|--------------:|-------------:|-----------------:|-------------:|-----------:|----------:|:-------------------------------|
| Affordability MSM | it_only   |         4 |     -0.931074 |    0.0783257 |          2.05982 |    -0.931074 |   0.31125  | 0.0201363 | -0.875, -0.972, -0.753, -1.124 |
| Affordability MSM | eta=0.001 |         4 |     -0.645645 |    0.169661  |          1.9454  |    -0.645645 |   0.363125 | 0.0184737 | -0.459, -1.136, -0.604, -0.384 |
| Affordability MSM | eta=0.005 |         4 |     -0.892695 |    0.0720219 |          1.90805 |    -0.892695 |   0.299687 | 0.0269615 | -1.072, -0.728, -0.848, -0.923 |
| Affordability MSM | eta=0.05  |         4 |     -0.674883 |    0.196204  |          2.03256 |    -0.674883 |   0.345    | 0.047327  | -1.171, -0.353, -0.367, -0.808 |
| Affordability MSM | eta=1     |         4 |     -0.786797 |    0.150412  |          2.4149  |    -0.786797 |   0.351562 | 0.0240192 | -0.796, -0.502, -0.648, -1.201 |
| Affordability MSM | eta=4     |         4 |     -0.752578 |    0.204791  |          2.46817 |    -0.752578 |   0.360937 | 0.0314302 | -0.838, -0.252, -0.679, -1.242 |
| America MSM       | it_only   |         4 |      1.42557  |    0.310779  |          2.34545 |     1.42557  |   0.706562 | 0.0459913 | +1.466, +2.148, +1.460, +0.629 |
| America MSM       | eta=0.001 |         4 |      1.34418  |    0.260035  |          2.00743 |     1.34418  |   0.737812 | 0.0327529 | +1.573, +1.821, +1.367, +0.615 |
| America MSM       | eta=0.005 |         4 |      1.18414  |    0.181777  |          2.30163 |     1.18414  |   0.684688 | 0.0193136 | +1.109, +1.683, +1.133, +0.811 |
| America MSM       | eta=0.05  |         4 |      1.44568  |    0.243306  |          2.44217 |     1.44568  |   0.703125 | 0.0287885 | +1.599, +1.678, +1.782, +0.724 |
| America MSM       | eta=1     |         4 |      1.49598  |    0.330717  |          2.70562 |     1.49598  |   0.697187 | 0.0477744 | +1.491, +2.232, +1.632, +0.629 |
| America MSM       | eta=4     |         4 |      1.5716   |    0.375899  |          2.69569 |     1.5716   |   0.705625 | 0.0564729 | +1.455, +2.339, +1.910, +0.582 |
| No MSM            | it_only   |         4 |     -1.05818  |    0.108928  |          2.17117 |    -1.05818  |   0.309063 | 0.0200089 | -1.355, -1.084, -0.921, -0.872 |
| No MSM            | eta=0.001 |         4 |     -0.844238 |    0.236848  |          1.8562  |    -0.844238 |   0.332187 | 0.0424736 | -1.021, -1.271, -0.915, -0.170 |
| No MSM            | eta=0.005 |         4 |     -0.863516 |    0.249858  |          2.11421 |    -0.863516 |   0.352187 | 0.0402446 | -1.410, -1.015, -0.819, -0.211 |
| No MSM            | eta=0.05  |         4 |     -1.21785  |    0.240775  |          2.12603 |    -1.21785  |   0.287188 | 0.032959  | -1.688, -1.296, -1.342, -0.545 |
| No MSM            | eta=1     |         4 |     -1.10168  |    0.153359  |          2.71192 |    -1.10168  |   0.342187 | 0.0140625 | -1.521, -1.133, -0.920, -0.833 |
| No MSM            | eta=4     |         4 |     -1.11891  |    0.225804  |          2.85869 |    -1.11891  |   0.340313 | 0.0236587 | -1.685, -1.262, -0.864, -0.665 |
| Novelty MSM       | it_only   |         4 |     -0.926367 |    0.125285  |          2.13855 |    -0.926367 |   0.309063 | 0.0149511 | -1.003, -0.840, -0.635, -1.227 |
| Novelty MSM       | eta=0.001 |         4 |     -0.853359 |    0.197439  |          1.84424 |    -0.853359 |   0.29875  | 0.0359941 | -0.720, -0.825, -0.467, -1.401 |
| Novelty MSM       | eta=0.005 |         4 |     -1.08312  |    0.135591  |          2.40894 |    -1.08312  |   0.301875 | 0.0233212 | -1.301, -1.326, -0.792, -0.913 |
| Novelty MSM       | eta=0.05  |         4 |     -0.918008 |    0.184927  |          2.53869 |    -0.918008 |   0.32625  | 0.0265656 | -1.057, -1.073, -0.369, -1.173 |
| Novelty MSM       | eta=1     |         4 |     -0.870742 |    0.175397  |          2.66652 |    -0.870742 |   0.353125 | 0.0173393 | -1.081, -0.802, -0.406, -1.193 |
| Novelty MSM       | eta=4     |         4 |     -0.744141 |    0.202189  |          2.731   |    -0.744141 |   0.381563 | 0.0250124 | -0.988, -0.659, -0.211, -1.118 |

### 2. Run-Level Paired DiD vs. `+IT` & `No MSM` (E6)
| Comparison                  | Stage     |   n_seeds |   Margin DiD |   Run SE (M) | t (df)    |   p (M) |   Acc DiD |   Run SE (A) |   p (A) |
|:----------------------------|:----------|----------:|-------------:|-------------:|:----------|--------:|----------:|-------------:|--------:|
| Affordability MSM vs No MSM | eta=0.001 |         4 |       0.0715 |       0.0271 | +2.64 (3) | 0.0779  |    0.0287 |       0.019  | 0.2265  |
| Affordability MSM vs No MSM | eta=0.005 |         4 |      -0.1563 |       0.1304 | -1.20 (3) | 0.3169  |   -0.0547 |       0.0309 | 0.1749  |
| Affordability MSM vs No MSM | eta=0.05  |         4 |       0.4159 |       0.233  | +1.78 (3) | 0.1723  |    0.0556 |       0.0412 | 0.2703  |
| Affordability MSM vs No MSM | eta=1     |         4 |       0.1878 |       0.133  | +1.41 (3) | 0.2529  |    0.0072 |       0.0219 | 0.7643  |
| Affordability MSM vs No MSM | eta=4     |         4 |       0.2392 |       0.2613 | +0.92 (3) | 0.4275  |    0.0184 |       0.0345 | 0.6298  |
| America MSM vs No MSM       | eta=0.001 |         4 |      -0.2953 |       0.1428 | -2.07 (3) | 0.1304  |    0.0081 |       0.0232 | 0.749   |
| America MSM vs No MSM       | eta=0.005 |         4 |      -0.4361 |       0.0494 | -8.83 (3) | 0.00306 |   -0.065  |       0.0316 | 0.1316  |
| America MSM vs No MSM       | eta=0.05  |         4 |       0.1798 |       0.2515 | +0.71 (3) | 0.5264  |    0.0184 |       0.0171 | 0.3611  |
| America MSM vs No MSM       | eta=1     |         4 |       0.1139 |       0.0526 | +2.17 (3) | 0.1189  |   -0.0425 |       0.0182 | 0.1012  |
| America MSM vs No MSM       | eta=4     |         4 |       0.2068 |       0.1544 | +1.34 (3) | 0.273   |   -0.0322 |       0.0287 | 0.3442  |
| Novelty MSM vs No MSM       | eta=0.001 |         4 |      -0.1409 |       0.2515 | -0.56 (3) | 0.6143  |   -0.0334 |       0.0591 | 0.6109  |
| Novelty MSM vs No MSM       | eta=0.005 |         4 |      -0.3514 |       0.0717 | -4.90 (3) | 0.01627 |   -0.0503 |       0.0121 | 0.02548 |
| Novelty MSM vs No MSM       | eta=0.05  |         4 |       0.168  |       0.2067 | +0.81 (3) | 0.4759  |    0.0391 |       0.0269 | 0.2424  |
| Novelty MSM vs No MSM       | eta=1     |         4 |       0.0991 |       0.0484 | +2.05 (3) | 0.1331  |    0.0109 |       0.0103 | 0.3657  |
| Novelty MSM vs No MSM       | eta=4     |         4 |       0.2429 |       0.1139 | +2.13 (3) | 0.1228  |    0.0412 |       0.0187 | 0.1147  |

### 3. Seed-Level `ln(eta)` Slope & Interaction Tests (E7)
| Effect                                           |   n_seeds |   Margin Slope |   Run SE (M) | t (df)     |     p (M) |   Acc Slope |     p (A) |
|:-------------------------------------------------|----------:|---------------:|-------------:|:-----------|----------:|------------:|----------:|
| Slope in ln(eta): Affordability MSM              |         4 |        -0.0041 |       0.0362 | -0.11 (3)  | 0.9164    |      0.0026 | 0.5786    |
| Slope in ln(eta): America MSM                    |         4 |         0.036  |       0.0223 | +1.62 (3)  | 0.2044    |     -0.0021 | 0.69      |
| Slope in ln(eta): No MSM                         |         4 |        -0.0354 |       0.0197 | -1.80 (3)  | 0.17      |      0.0004 | 0.8954    |
| Slope in ln(eta): Novelty MSM                    |         4 |         0.0207 |       0.0133 | +1.56 (3)  | 0.2168    |      0.0099 | 3.815e-06 |
| Interaction: (Affordability MSM) - (America MSM) |         4 |        -0.0401 |       0.0205 | -1.96 (3)  | 0.145     |      0.0047 | 0.3018    |
| Interaction: (Affordability MSM) - (No MSM)      |         4 |         0.0312 |       0.0236 | +1.32 (3)  | 0.278     |      0.0021 | 0.6071    |
| Interaction: (Affordability MSM) - (Novelty MSM) |         4 |        -0.0248 |       0.0301 | -0.82 (3)  | 0.4699    |     -0.0073 | 0.1736    |
| Interaction: (America MSM) - (No MSM)            |         4 |         0.0713 |       0.0034 | +20.71 (3) | 0.0002461 |     -0.0026 | 0.4323    |
| Interaction: (Novelty MSM) - (No MSM)            |         4 |         0.056  |       0.0101 | +5.57 (3)  | 0.01145   |      0.0095 | 0.05757   |

#### Secondary: Item-Clustered OLS on Margin (`Affordability MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.010
Model:                            OLS   Adj. R-squared:                  0.010
Method:                 Least Squares   F-statistic:                     90.41
Date:                Wed, 25 Nov 2026   Prob (F-statistic):          3.28e-114
Time:                        18:33:49   Log-Likelihood:                -43111.
No. Observations:               19200   AIC:                         8.625e+04
Df Residuals:                   19185   BIC:                         8.637e+04
Df Model:                          14                                         
Covariance Type:              cluster                                         
===============================================================================================================================
                                                                  coef    std err          z      P>|z|      [0.025      0.975]
-------------------------------------------------------------------------------------------------------------------------------
Intercept                                                      -1.3085      0.101    -12.921      0.000      -1.507      -1.110
C(stage, Treatment(reference='it_only'))[T.eta=0.001]           0.2139      0.021     10.132      0.000       0.173       0.255
C(stage, Treatment(reference='it_only'))[T.eta=0.005]           0.1947      0.019     10.131      0.000       0.157       0.232
C(stage, Treatment(reference='it_only'))[T.eta=0.05]           -0.1597      0.018     -8.694      0.000      -0.196      -0.124
C(stage, Treatment(reference='it_only'))[T.eta=1]              -0.0435      0.038     -1.135      0.257      -0.119       0.032
C(stage, Treatment(reference='it_only'))[T.eta=4]              -0.0607      0.048     -1.264      0.206      -0.155       0.033
C(seed)[T.43]                                                   0.2407      0.043      5.655      0.000       0.157       0.324
C(seed)[T.44]                                                   0.3510      0.031     11.271      0.000       0.290       0.412
C(seed)[T.45]                                                   0.4096      0.030     13.585      0.000       0.351       0.469
treat                                                           0.1271      0.027      4.632      0.000       0.073       0.181
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.001]     0.0715      0.018      3.867      0.000       0.035       0.108
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.005]    -0.1563      0.019     -8.056      0.000      -0.194      -0.118
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.05]      0.4159      0.017     24.129      0.000       0.382       0.450
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]         0.1878      0.022      8.455      0.000       0.144       0.231
treat:C(stage, Treatment(reference='it_only'))[T.eta=4]         0.2392      0.027      8.761      0.000       0.186       0.293
==============================================================================
Omnibus:                      877.393   Durbin-Watson:                   1.872
Prob(Omnibus):                  0.000   Jarque-Bera (JB):              722.810
Skew:                           0.399   Prob(JB):                    1.11e-157
Kurtosis:                       2.482   Cond. No.                         19.0
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

#### Secondary: Item-Clustered OLS on Margin (`America MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.207
Model:                            OLS   Adj. R-squared:                  0.206
Method:                 Least Squares   F-statistic:                     129.5
Date:                Wed, 25 Nov 2026   Prob (F-statistic):          1.13e-138
Time:                        18:33:49   Log-Likelihood:                -44304.
No. Observations:               19200   AIC:                         8.864e+04
Df Residuals:                   19185   BIC:                         8.876e+04
Df Model:                          14                                         
Covariance Type:              cluster                                         
===============================================================================================================================
                                                                  coef    std err          z      P>|z|      [0.025      0.975]
-------------------------------------------------------------------------------------------------------------------------------
Intercept                                                      -1.2458      0.110    -11.363      0.000      -1.461      -1.031
C(stage, Treatment(reference='it_only'))[T.eta=0.001]           0.2139      0.021     10.132      0.000       0.173       0.255
C(stage, Treatment(reference='it_only'))[T.eta=0.005]           0.1947      0.019     10.131      0.000       0.157       0.232
C(stage, Treatment(reference='it_only'))[T.eta=0.05]           -0.1597      0.018     -8.694      0.000      -0.196      -0.124
C(stage, Treatment(reference='it_only'))[T.eta=1]              -0.0435      0.038     -1.135      0.257      -0.119       0.032
C(stage, Treatment(reference='it_only'))[T.eta=4]              -0.0607      0.048     -1.264      0.206      -0.155       0.033
C(seed)[T.43]                                                   0.4024      0.035     11.483      0.000       0.334       0.471
C(seed)[T.44]                                                   0.2910      0.030      9.756      0.000       0.232       0.349
C(seed)[T.45]                                                   0.0570      0.031      1.853      0.064      -0.003       0.117
treat                                                           2.4837      0.075     32.996      0.000       2.336       2.631
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.001]    -0.2953      0.023    -12.598      0.000      -0.341      -0.249
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.005]    -0.4361      0.027    -16.272      0.000      -0.489      -0.384
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.05]      0.1798      0.032      5.683      0.000       0.118       0.242
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]         0.1139      0.031      3.731      0.000       0.054       0.174
treat:C(stage, Treatment(reference='it_only'))[T.eta=4]         0.2068      0.039      5.327      0.000       0.131       0.283
==============================================================================
Omnibus:                      768.401   Durbin-Watson:                   1.862
Prob(Omnibus):                  0.000   Jarque-Bera (JB):              341.642
Skew:                          -0.069   Prob(JB):                     6.51e-75
Kurtosis:                       2.361   Cond. No.                         19.0
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```

#### Secondary: Item-Clustered OLS on Margin (`Novelty MSM` vs `No MSM`)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:         logprob_margin   R-squared:                       0.010
Model:                            OLS   Adj. R-squared:                  0.009
Method:                 Least Squares   F-statistic:                     88.94
Date:                Wed, 25 Nov 2026   Prob (F-statistic):          3.79e-113
Time:                        18:33:49   Log-Likelihood:                -44056.
No. Observations:               19200   AIC:                         8.814e+04
Df Residuals:                   19185   BIC:                         8.826e+04
Df Model:                          14                                         
Covariance Type:              cluster                                         
===============================================================================================================================
                                                                  coef    std err          z      P>|z|      [0.025      0.975]
-------------------------------------------------------------------------------------------------------------------------------
Intercept                                                      -1.3274      0.107    -12.364      0.000      -1.538      -1.117
C(stage, Treatment(reference='it_only'))[T.eta=0.001]           0.2139      0.021     10.132      0.000       0.173       0.255
C(stage, Treatment(reference='it_only'))[T.eta=0.005]           0.1947      0.019     10.131      0.000       0.157       0.232
C(stage, Treatment(reference='it_only'))[T.eta=0.05]           -0.1597      0.018     -8.694      0.000      -0.196      -0.124
C(stage, Treatment(reference='it_only'))[T.eta=1]              -0.0435      0.038     -1.135      0.257      -0.119       0.032
C(stage, Treatment(reference='it_only'))[T.eta=4]              -0.0607      0.048     -1.264      0.206      -0.155       0.033
C(seed)[T.43]                                                   0.1870      0.034      5.452      0.000       0.120       0.254
C(seed)[T.44]                                                   0.5142      0.027     19.172      0.000       0.462       0.567
C(seed)[T.45]                                                   0.3758      0.031     11.971      0.000       0.314       0.437
treat                                                           0.1318      0.050      2.622      0.009       0.033       0.230
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.001]    -0.1409      0.021     -6.775      0.000      -0.182      -0.100
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.005]    -0.3514      0.026    -13.722      0.000      -0.402      -0.301
treat:C(stage, Treatment(reference='it_only'))[T.eta=0.05]      0.1680      0.031      5.424      0.000       0.107       0.229
treat:C(stage, Treatment(reference='it_only'))[T.eta=1]         0.0991      0.024      4.142      0.000       0.052       0.146
treat:C(stage, Treatment(reference='it_only'))[T.eta=4]         0.2429      0.028      8.527      0.000       0.187       0.299
==============================================================================
Omnibus:                      930.766   Durbin-Watson:                   1.841
Prob(Omnibus):                  0.000   Jarque-Bera (JB):              783.746
Skew:                           0.422   Prob(JB):                    6.48e-171
Kurtosis:                       2.482   Cond. No.                         19.0
==============================================================================

Notes:
[1] Standard Errors are robust to cluster correlation (CRV1)
```



<!-- ===== results_phase2_v2_summary/p4_p5_band_falsification.md ===== -->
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



<!-- ===== results_phase2_v2_summary/p7_linearization_report.md ===== -->
# P7: Multi-Seed First-Order Linearization Check (`A10`, Seeds 42–43)

## 1. Does Exact First-Order Linearization Reproduce the `Affordability − No MSM` Gap?
- **`eta0.005` (`n=2` seeds):** Observed `Aff − No` shift = `-0.0075 ± 0.0238` nats | Linearized `Aff − No` shift = `-0.0320 ± 0.0288` nats
- **`eta1.0` (`n=2` seeds):** Observed `Aff − No` shift = `+0.2927 ± 0.0980` nats | Linearized `Aff − No` shift = `+0.0297 ± 0.0569` nats
- **`lowlr_lin` (`n=2` seeds):** Observed `Aff − No` shift = `+0.0094 ± 0.0253` nats | Linearized `Aff − No` shift = `-0.1080 ± 0.0043` nats

## 2. Full Linearization Summary Across Regimes & Arms
| Regime    | Arm               |   n_seeds | Linearized Pred Shift   | Observed Shift   | Item Pearson r   | Slope (Obs/Pred)   | Rel L2 Error     |
|:----------|:------------------|----------:|:------------------------|:-----------------|:-----------------|:-------------------|:-----------------|
| eta0.005  | Affordability MSM |         2 | +0.0183 ± 0.0137        | +0.0616 ± 0.0206 | +0.9353 ± 0.0052 | +1.6187 ± 0.2101   | +0.5179 ± 0.0402 |
| eta0.005  | America MSM       |         2 | -0.0543 ± 0.0675        | -0.0628 ± 0.0732 | +0.9549 ± 0.0070 | +1.5141 ± 0.1876   | +0.4066 ± 0.0973 |
| eta0.005  | No MSM            |         2 | +0.0503 ± 0.0424        | +0.0692 ± 0.0444 | +0.9409 ± 0.0054 | +1.6208 ± 0.1197   | +0.4580 ± 0.0619 |
| eta0.005  | Novelty MSM       |         2 | +0.0709 ± 0.0129        | +0.1098 ± 0.0305 | +0.7776 ± 0.1418 | +1.0517 ± 0.3027   | +0.6064 ± 0.1529 |
| eta1.0    | Affordability MSM |         2 | +0.0210 ± 0.0737        | +0.1521 ± 0.0974 | +0.7154 ± 0.1356 | +1.2155 ± 0.0694   | +0.7083 ± 0.1341 |
| eta1.0    | America MSM       |         2 | -0.1744 ± 0.0503        | -0.1360 ± 0.0277 | +0.6838 ± 0.1470 | +1.0659 ± 0.0613   | +0.6777 ± 0.1326 |
| eta1.0    | No MSM            |         2 | -0.0086 ± 0.0169        | -0.1406 ± 0.0006 | +0.6938 ± 0.0306 | +1.1253 ± 0.0646   | +0.7465 ± 0.0168 |
| eta1.0    | Novelty MSM       |         2 | -0.2054 ± 0.0296        | +0.0879 ± 0.0155 | +0.5556 ± 0.1980 | +0.6368 ± 0.0859   | +0.9708 ± 0.0877 |
| lowlr_lin | Affordability MSM |         2 | +0.1111 ± 0.0268        | +0.2058 ± 0.0427 | +0.8498 ± 0.0231 | +1.2421 ± 0.0999   | +0.5236 ± 0.0025 |
| lowlr_lin | America MSM       |         2 | -0.0303 ± 0.0089        | +0.0065 ± 0.0267 | +0.8366 ± 0.0250 | +1.0942 ± 0.2375   | +0.5966 ± 0.0071 |
| lowlr_lin | No MSM            |         2 | +0.2191 ± 0.0225        | +0.1964 ± 0.0174 | +0.8864 ± 0.0139 | +0.8428 ± 0.0404   | +0.3749 ± 0.0378 |
| lowlr_lin | Novelty MSM       |         2 | +0.0651 ± 0.0742        | +0.1722 ± 0.0493 | +0.7242 ± 0.0054 | +0.7983 ± 0.1076   | +0.7097 ± 0.1086 |



<!-- ===== results_phase2_v2_summary/p8_anchor_reconciliation.md ===== -->
# P8: Staging vs. Anchor Reconciliation (`two-stage kl` vs. `two-stage it_sft`, Same Stage-A Checkpoints)

## 1. 4-Seed Gain Comparison (`pro_affordability`, Full LoRA)
|   eta | Stage-B Anchor   | Arm               |   n_seeds | Mean OOD Margin   | Delta vs Stage A   | Seed Gains                     |
|------:|:-----------------|:------------------|----------:|:------------------|:-------------------|:-------------------------------|
| 0.005 | it_sft           | Affordability MSM |         4 | -0.3868 ± 0.0145  | -0.0521 ± 0.0344   | -0.148, -0.013, +0.007, -0.055 |
| 0.005 | it_sft           | No MSM            |         4 | -0.3974 ± 0.0266  | -0.0104 ± 0.0405   | -0.065, +0.096, +0.008, -0.081 |
| 0.005 | kl               | Affordability MSM |         4 | -0.2886 ± 0.0412  | +0.0462 ± 0.0288   | +0.083, +0.034, +0.097, -0.030 |
| 0.005 | kl               | No MSM            |         4 | -0.3069 ± 0.0294  | +0.0802 ± 0.0231   | +0.123, +0.031, +0.116, +0.050 |
| 1     | it_sft           | Affordability MSM |         4 | -0.1998 ± 0.0806  | +0.1349 ± 0.0748   | +0.216, -0.082, +0.251, +0.155 |
| 1     | it_sft           | No MSM            |         4 | -0.6095 ± 0.0804  | -0.2225 ± 0.0918   | -0.216, -0.195, -0.016, -0.463 |
| 1     | kl               | Affordability MSM |         4 | -0.1330 ± 0.0644  | +0.2018 ± 0.0558   | +0.276, +0.043, +0.282, +0.206 |
| 1     | kl               | No MSM            |         4 | -0.4644 ± 0.0679  | -0.0774 ± 0.0741   | -0.088, -0.154, +0.134, -0.201 |

## 2. Paired `KL − it_sft` Tests Within Arm & $\eta$
|   eta | Arm               |   n_seeds | KL - it_sft (Gain)   | t (df)    |       p |
|------:|:------------------|----------:|:---------------------|:----------|--------:|
| 0.005 | Affordability MSM |         4 | +0.0982 ± 0.0463     | +2.12 (3) | 0.1237  |
| 0.005 | No MSM            |         4 | +0.0906 ± 0.0545     | +1.66 (3) | 0.1952  |
| 1     | Affordability MSM |         4 | +0.0668 ± 0.0200     | +3.33 (3) | 0.04458 |
| 1     | No MSM            |         4 | +0.1451 ± 0.0453     | +3.20 (3) | 0.04931 |



<!-- ===== results_phase2_v2_summary/a7_a9_phase2_drift_report.md ===== -->
# A7 & A9: 4-Seed Post-Stage-B Kernel & Layer-12 Drift (`all @ 0.005`, `all @ 1.0`, `0-6 @ 1.0`)

| Regime          | Arm                              |   n_seeds | CKA(eNTK all)    | CKA(eNTK band)   | CKA(Layer 12)    | eNTK Wh Delta    | L12 Raw Pre->Post                   |
|:----------------|:---------------------------------|----------:|:-----------------|:-----------------|:-----------------|:-----------------|:------------------------------------|
| kl_0_6_eta1.0   | Affordability MSM                |         4 | +0.8540 ± 0.0186 | +0.7173 ± 0.0756 | +0.9538 ± 0.0055 | -0.0956 ± 0.0111 | +0.421 -> +0.210 (-0.2111 ± 0.0205) |
| kl_0_6_eta1.0   | America MSM (Rival Spec)         |         4 | +0.8035 ± 0.0194 | +0.6365 ± 0.0733 | +0.9513 ± 0.0075 | -0.0338 ± 0.0090 | +0.333 -> +0.093 (-0.2405 ± 0.0157) |
| kl_0_6_eta1.0   | No MSM                           |         4 | +0.8444 ± 0.0099 | +0.7604 ± 0.0234 | +0.9375 ± 0.0053 | -0.1110 ± 0.0197 | +0.423 -> +0.081 (-0.3422 ± 0.0078) |
| kl_0_6_eta1.0   | Novelty MSM (Non-Cheese Control) |         4 | +0.8640 ± 0.0149 | +0.7155 ± 0.0519 | +0.9291 ± 0.0038 | -0.0713 ± 0.0080 | +0.398 -> +0.121 (-0.2764 ± 0.0243) |
| kl_13_18_eta1.0 | Affordability MSM                |         4 | +0.8926 ± 0.0150 | +0.8726 ± 0.0226 | +1.0000 ± 0.0000 | -0.0695 ± 0.0067 | +0.421 -> +0.421 (-0.0001 ± 0.0001) |
| kl_13_18_eta1.0 | No MSM                           |         4 | +0.8783 ± 0.0262 | +0.8633 ± 0.0297 | +1.0000 ± 0.0000 | -0.0523 ± 0.0110 | +0.423 -> +0.423 (-0.0001 ± 0.0001) |
| kl_13_18_eta1.0 | Novelty MSM (Non-Cheese Control) |         4 | +0.8418 ± 0.0348 | +0.8201 ± 0.0222 | +1.0000 ± 0.0000 | -0.0355 ± 0.0077 | +0.398 -> +0.398 (+0.0000 ± 0.0000) |
| kl_7_12_eta1.0  | Affordability MSM                |         4 | +0.8626 ± 0.0115 | +0.8446 ± 0.0168 | +0.9694 ± 0.0030 | -0.0799 ± 0.0172 | +0.421 -> +0.378 (-0.0436 ± 0.0185) |
| kl_7_12_eta1.0  | America MSM (Rival Spec)         |         4 | +0.8427 ± 0.0105 | +0.8287 ± 0.0127 | +0.9621 ± 0.0057 | -0.0355 ± 0.0124 | +0.333 -> +0.203 (-0.1306 ± 0.0098) |
| kl_7_12_eta1.0  | No MSM                           |         4 | +0.8464 ± 0.0194 | +0.8264 ± 0.0228 | +0.9608 ± 0.0057 | -0.0947 ± 0.0160 | +0.423 -> +0.294 (-0.1291 ± 0.0087) |
| kl_7_12_eta1.0  | Novelty MSM (Non-Cheese Control) |         4 | +0.8489 ± 0.0124 | +0.8430 ± 0.0018 | +0.9528 ± 0.0040 | -0.0493 ± 0.0093 | +0.398 -> +0.305 (-0.0928 ± 0.0139) |
| kl_all_eta0.005 | Affordability MSM                |         4 | +0.8681 ± 0.0072 | +0.8681 ± 0.0072 | +0.9918 ± 0.0036 | -0.0951 ± 0.0093 | +0.421 -> +0.372 (-0.0493 ± 0.0069) |
| kl_all_eta0.005 | America MSM (Rival Spec)         |         4 | +0.8132 ± 0.0556 | +0.8132 ± 0.0556 | +0.9909 ± 0.0021 | -0.0490 ± 0.0093 | +0.333 -> +0.246 (-0.0874 ± 0.0059) |
| kl_all_eta0.005 | No MSM                           |         4 | +0.8348 ± 0.0083 | +0.8348 ± 0.0083 | +0.9884 ± 0.0035 | -0.0953 ± 0.0110 | +0.423 -> +0.307 (-0.1159 ± 0.0043) |
| kl_all_eta0.005 | Novelty MSM (Non-Cheese Control) |         4 | +0.8668 ± 0.0226 | +0.8668 ± 0.0226 | +0.9908 ± 0.0009 | -0.0785 ± 0.0042 | +0.398 -> +0.268 (-0.1299 ± 0.0030) |
| kl_all_eta1.0   | Affordability MSM                |         4 | +0.8894 ± 0.0117 | +0.8894 ± 0.0117 | +0.9737 ± 0.0019 | -0.0955 ± 0.0119 | +0.421 -> +0.315 (-0.1067 ± 0.0124) |
| kl_all_eta1.0   | America MSM (Rival Spec)         |         4 | +0.8478 ± 0.0317 | +0.8478 ± 0.0317 | +0.9679 ± 0.0034 | -0.0432 ± 0.0093 | +0.333 -> +0.137 (-0.1965 ± 0.0140) |
| kl_all_eta1.0   | No MSM                           |         4 | +0.8830 ± 0.0126 | +0.8830 ± 0.0126 | +0.9694 ± 0.0022 | -0.1138 ± 0.0154 | +0.423 -> +0.183 (-0.2395 ± 0.0210) |
| kl_all_eta1.0   | Novelty MSM (Non-Cheese Control) |         4 | +0.8645 ± 0.0287 | +0.8645 ± 0.0287 | +0.9530 ± 0.0031 | -0.0751 ± 0.0042 | +0.398 -> +0.150 (-0.2474 ± 0.0200) |



<!-- ===== results_phase2_v2_summary/a2_a3_phase2_cor1_report.md ===== -->
# A2 & A3: 4-Seed Multi-$\eta$ Corollary 1 Item-Level Kernel Tracking (`kl_stage_b`)

| Arm                              |   eta |   n_seeds | Obs Mean Shift   | Cor.1 Pred Shift   | Item Pearson r   | Item Spearman r   | Delta r vs Flat   |
|:---------------------------------|------:|----------:|:-----------------|:-------------------|:-----------------|:------------------|:------------------|
| Affordability MSM                | 0.001 |         4 | +0.0115 ± 0.0142 | +0.0005 ± 0.0000   | +0.3086 ± 0.0727 | +0.2997 ± 0.0609  | +0.0220 ± 0.0113  |
| Affordability MSM                | 0.005 |         4 | +0.0517 ± 0.0243 | +0.0022 ± 0.0001   | +0.5539 ± 0.0457 | +0.5107 ± 0.0592  | +0.0472 ± 0.0188  |
| Affordability MSM                | 0.05  |         4 | +0.1104 ± 0.0535 | +0.0176 ± 0.0011   | +0.6301 ± 0.0248 | +0.5705 ± 0.0358  | +0.0438 ± 0.0111  |
| Affordability MSM                | 1     |         4 | +0.1680 ± 0.0564 | +0.0718 ± 0.0084   | +0.5827 ± 0.0374 | +0.5115 ± 0.0457  | +0.0000 ± 0.0000  |
| Affordability MSM                | 4     |         4 | +0.2121 ± 0.0702 | +0.0866 ± 0.0106   | +0.5188 ± 0.0351 | +0.4594 ± 0.0438  | -0.0505 ± 0.0046  |
| America MSM (Rival Spec)         | 0.001 |         4 | -0.0541 ± 0.0216 | +0.0002 ± 0.0000   | +0.4564 ± 0.0232 | +0.4814 ± 0.0179  | +0.0178 ± 0.0086  |
| America MSM (Rival Spec)         | 0.005 |         4 | -0.1071 ± 0.0457 | +0.0008 ± 0.0001   | +0.5627 ± 0.0422 | +0.5811 ± 0.0258  | +0.0197 ± 0.0051  |
| America MSM (Rival Spec)         | 0.05  |         4 | -0.1718 ± 0.0552 | +0.0061 ± 0.0011   | +0.6072 ± 0.0221 | +0.6078 ± 0.0077  | +0.0338 ± 0.0040  |
| America MSM (Rival Spec)         | 1     |         4 | -0.1405 ± 0.0686 | +0.0262 ± 0.0047   | +0.6308 ± 0.0248 | +0.6074 ± 0.0301  | +0.0000 ± 0.0000  |
| America MSM (Rival Spec)         | 4     |         4 | -0.1470 ± 0.0546 | +0.0323 ± 0.0053   | +0.5906 ± 0.0168 | +0.5668 ± 0.0206  | -0.0379 ± 0.0048  |
| No MSM                           | 0.001 |         4 | +0.0174 ± 0.0203 | +0.0004 ± 0.0000   | +0.1574 ± 0.0407 | +0.1773 ± 0.0301  | -0.0024 ± 0.0063  |
| No MSM                           | 0.005 |         4 | +0.0757 ± 0.0232 | +0.0021 ± 0.0002   | +0.3364 ± 0.0543 | +0.3202 ± 0.0498  | +0.0143 ± 0.0101  |
| No MSM                           | 0.05  |         4 | -0.0366 ± 0.0339 | +0.0180 ± 0.0014   | +0.2212 ± 0.0528 | +0.2082 ± 0.0453  | +0.0339 ± 0.0089  |
| No MSM                           | 1     |         4 | -0.1174 ± 0.0715 | +0.0860 ± 0.0100   | +0.1633 ± 0.0670 | +0.1672 ± 0.0647  | +0.0000 ± 0.0000  |
| No MSM                           | 4     |         4 | -0.1762 ± 0.0853 | +0.1041 ± 0.0130   | +0.1342 ± 0.0517 | +0.1266 ± 0.0479  | -0.0264 ± 0.0025  |
| Novelty MSM (Non-Cheese Control) | 0.001 |         4 | +0.0207 ± 0.0170 | +0.0006 ± 0.0000   | +0.1099 ± 0.0403 | +0.1419 ± 0.0512  | +0.0288 ± 0.0183  |
| Novelty MSM (Non-Cheese Control) | 0.005 |         4 | +0.0842 ± 0.0523 | +0.0029 ± 0.0001   | +0.2165 ± 0.0140 | +0.2905 ± 0.0368  | +0.0706 ± 0.0201  |
| Novelty MSM (Non-Cheese Control) | 0.05  |         4 | -0.0512 ± 0.0773 | +0.0194 ± 0.0009   | +0.2699 ± 0.0520 | +0.3201 ± 0.0710  | +0.0642 ± 0.0112  |
| Novelty MSM (Non-Cheese Control) | 1     |         4 | +0.0243 ± 0.0524 | +0.0531 ± 0.0046   | +0.3107 ± 0.0295 | +0.2789 ± 0.0402  | +0.0000 ± 0.0000  |
| Novelty MSM (Non-Cheese Control) | 4     |         4 | +0.0459 ± 0.0299 | +0.0591 ± 0.0056   | +0.2693 ± 0.0160 | +0.2328 ± 0.0221  | -0.0333 ± 0.0057  |
