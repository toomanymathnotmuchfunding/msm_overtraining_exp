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
