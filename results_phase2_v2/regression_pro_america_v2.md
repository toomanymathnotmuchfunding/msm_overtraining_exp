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
