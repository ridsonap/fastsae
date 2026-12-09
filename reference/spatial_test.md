# Does a Fay-Herriot Model Need a Spatial Random Effect?

Tests whether the area random effect of the Fay-Herriot model is
spatially correlated, that is whether
[`eblup_sfh`](https://ridsonap.is-a.dev/fastsae/reference/eblup_sfh.md)
(SAR random effect, Petrucci and Salvati, 2006; Pratesi and Salvati,
2008) should replace
[`eblup_fh`](https://ridsonap.is-a.dev/fastsae/reference/eblup_fh.md),
and reports how much the estimates would change. The decision is the
likelihood ratio test of \\\rho = 0\\ between the two models fitted by
ML, which accounts for the sampling variances.

## Usage

``` r
spatial_test(formula, vardir, data, W = NULL, alpha = 0.05, B = 0, seed = NULL)
```

## Arguments

- formula:

  Regression formula describing the model (e.g. `y ~ x1 + x2`).

- vardir:

  Sampling variances of the direct estimator: a vector, column name or
  one-sided formula, or a
  [`gvf_smooth`](https://ridsonap.is-a.dev/fastsae/reference/gvf_smooth.md)
  result.

- data:

  A `data.frame` or `sf` polygon object containing the variables in
  `formula`. Domains without a direct estimate (missing response) are
  allowed.

- W:

  Spatial weight matrix, row-standardised as
  [`eblup_sfh`](https://ridsonap.is-a.dev/fastsae/reference/eblup_sfh.md)
  expects. If `NULL` and `data` is an `sf` polygon object, the Queen
  contiguity weights of
  [`create_weights`](https://ridsonap.is-a.dev/fastsae/reference/create_weights.md).

- alpha:

  Significance level of the test (default 0.05).

- B:

  Number of parametric bootstrap replicates for the p-value of the
  likelihood ratio test. `0` (default) uses the asymptotic \\\chi^2_1\\
  distribution.

- seed:

  Optional random seed for the bootstrap.

## Value

An object of class `c("fastsae_spatial_test", "list")` containing:

- lrt:

  The likelihood ratio test: `statistic`, `df`, the asymptotic
  `p_value`, and with `B > 0` the bootstrap `p_value_boot` and the
  number of replicates used `B`.

- model_comparison:

  ML log-likelihoods, AIC and BIC of both models, their differences (SFH
  minus FH), \\\hat\rho\\ and both \\\hat\sigma^2_u\\.

- impact:

  How much the spatial model changes the estimates: `table`, one row per
  domain with both EBLUPs, their MSEs and `change_se` \\=
  \|\hat\theta^{SFH}\_d - \hat\theta^{FH}\_d\| /
  \sqrt{\mathrm{mse}^{FH}\_d}\\, and its `median` and `max`, and the
  median ratio of the MSEs `mse_ratio`.

- residual_moran:

  Moran's I of the standardised FH residuals (descriptive).

- spatial_recommended:

  Logical: the test rejects \\\rho = 0\\ at level `alpha` (with the
  bootstrap p-value when `B > 0`).

- reason:

  Character string explaining the recommendation.

## Details

The FH model is the SFH model with \\\rho = 0\\, an interior point of
\\(-1, 1)\\, so the likelihood ratio of the two ML fits is
asymptotically \\\chi^2_1\\. ML is used rather than REML because both
models have the same fixed effects and the ML log-likelihoods form the
likelihood ratio. With few areas, or when \\\hat\rho\\ is at the bound
of its range, the asymptotic distribution is unreliable; `B > 0` then
gives a parametric bootstrap p-value: the response is simulated `B`
times from the fitted FH model (\\y^\*\_d = x_d'\hat\beta + u^\*\_d +
e^\*\_d\\, \\u^\*\_d \sim N(0, \hat\sigma^2_u)\\, \\e^\*\_d \sim N(0,
\psi_d)\\), both models are refitted and the p-value is \\(1 + \\\\LR^\*
\ge LR\\) / (1 + B)\\.

A significant test says that the area effects are spatially correlated;
whether this matters for the estimates is shown by `impact`: when the
EBLUPs of the two models differ by a small fraction of their standard
errors, the standard model gives practically the same estimates. Domains
without a direct estimate gain most from a spatial model, because their
prediction borrows from the neighbours.

The residual Moran's I is computed on the marginal FH residuals
standardised by their variance, \\(y_d - x_d'\hat\beta) /
\sqrt{\hat\sigma^2_u + \psi_d}\\, which are approximately independent
with equal variance when \\\rho = 0\\, with the randomisation variance
of Cliff and Ord (1981). It is descriptive; the decision rests on the
likelihood ratio test alone. Moran's I and Lagrange multiplier tests on
the direct estimates or on OLS residuals assume equal variances and
ignore the sampling variances, so they are not used. For hierarchical
Bayes models
([`hb_area`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md))
compare the fits with and without a spatial effect by their LCPO or WAIC
([`step_sae`](https://ridsonap.is-a.dev/fastsae/reference/step_sae.md),
[`diagnose`](https://ridsonap.is-a.dev/fastsae/reference/diagnose.md)).

## References

1.  Cliff, A. D., & Ord, J. K. (1981). *Spatial Processes: Models &
    Applications*. Pion London.

2.  Petrucci, A., & Salvati, N. (2006). Small area estimation for
    spatial correlation in watershed erosion assessment. *Journal of
    Agricultural, Biological, and Environmental Statistics*, 11(2),
    169-182.

3.  Pratesi, M., & Salvati, N. (2008). Small area estimation: the EBLUP
    estimator based on spatially correlated random area effects.
    *Statistical Methods & Applications*, 17(1), 113-141.

## Examples

``` r
library(fastsae)
data(mys)
data(mys_proxmat)

st <- spatial_test(
  formula = y ~ x1 + x2,
  vardir = "vardir",
  data = mys,
  W = mys_proxmat
)
st
#> 
#> ── Spatial Fay-Herriot Test (fastsae) ──────────────────────────────────────────
#> 
#> ── 1. Likelihood ratio test of rho = 0 (FH vs Spatial FH, ML) ──
#> 
#> • Standard FH: sigma2_u = 2.2353, logLik = -65.22, AIC = 138.44
#> • Spatial FH (SAR): sigma2_u = 0.8462, rho = -1, logLik = -63.12, AIC = 136.23
#> • LR = 4.2 (df = 1), asymptotic p-value = 0.04042
#> • Delta AIC = -2.2, Delta BIC = -0.73 (Spatial FH minus FH)
#> 
#> ── 2. Impact on the estimates ──
#> 
#> • |EBLUP_SFH - EBLUP_FH| / sqrt(MSE_FH): median 0.231, max 0.562
#> • Median MSE ratio (SFH / FH): 0.784
#> 
#> ── 3. Residual Moran's I (descriptive) ──
#> 
#> • Standardised FH residuals: I = -0.2604 (expected -0.0323), p-value = 0.05742
#> 
#> ── Recommendation (alpha = 0.05) ──
#> 
#> ✔ Spatial model recommended.
#> ✔ The likelihood ratio test of rho = 0 rejects the standard Fay-Herriot model:
#>   the area effects are spatially correlated. The estimate of rho is at the
#>   bound of its range, where the chi-squared approximation is unreliable: use B
#>   > 0.
#> ℹ Use `eblup_sfh()`, or `hb_area(spatial = 'sar')` / `'bym2'`; check the impact
#>   above.
# \donttest{
# bootstrap p-value (few areas, rho at the bound)
spatial_test(y ~ x1 + x2, vardir = "vardir", data = mys, W = mys_proxmat, B = 200, seed = 1)
#> 
#> ── Spatial Fay-Herriot Test (fastsae) ──────────────────────────────────────────
#> 
#> ── 1. Likelihood ratio test of rho = 0 (FH vs Spatial FH, ML) ──
#> 
#> • Standard FH: sigma2_u = 2.2353, logLik = -65.22, AIC = 138.44
#> • Spatial FH (SAR): sigma2_u = 0.8462, rho = -1, logLik = -63.12, AIC = 136.23
#> • LR = 4.2 (df = 1), asymptotic p-value = 0.04042
#> • Parametric bootstrap p-value = 0.02985 (200 replicates)
#> • Delta AIC = -2.2, Delta BIC = -0.73 (Spatial FH minus FH)
#> 
#> ── 2. Impact on the estimates ──
#> 
#> • |EBLUP_SFH - EBLUP_FH| / sqrt(MSE_FH): median 0.231, max 0.562
#> • Median MSE ratio (SFH / FH): 0.784
#> 
#> ── 3. Residual Moran's I (descriptive) ──
#> 
#> • Standardised FH residuals: I = -0.2604 (expected -0.0323), p-value = 0.05742
#> 
#> ── Recommendation (alpha = 0.05) ──
#> 
#> ✔ Spatial model recommended.
#> ✔ The likelihood ratio test of rho = 0 rejects the standard Fay-Herriot model:
#>   the area effects are spatially correlated.
#> ℹ Use `eblup_sfh()`, or `hb_area(spatial = 'sar')` / `'bym2'`; check the impact
#>   above.
# }
```
