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
