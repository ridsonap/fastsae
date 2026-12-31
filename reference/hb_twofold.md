# Two-Fold Hierarchical Bayes for Sub-Area Level Small Area Estimation

Estimates small area parameters under the two-fold sub-area level model
of Torabi and Rao (2014), formulated as a hierarchical Bayes model,
using Integrated Nested Laplace Approximations (INLA) or, with
`engine = jax_engine()`, MCMC (NumPyro's No-U-Turn sampler on JAX). The
model accounts for nested random effects at both the primary area level
(\\v_i\\) and the nested sub-area level (\\u\_{ij}\\), supporting
Gaussian, Binomial (logistic), and Poisson responses, with optional
spatial correlation structures (BYM2, Besag) across areas and aggregate
area-level estimation.

## Usage

``` r
hb_twofold(
  formula,
  vardir = NULL,
  domain,
  subarea = NULL,
  data,
  family = c("gaussian", "binomial", "poisson"),
  spatial = c("none", "bym2", "besag"),
  W = NULL,
  weight = NULL,
  trials = NULL,
  exposure = NULL,
  engine = "inla",
  scale = TRUE,
  compute_area = TRUE,
  print_result = TRUE
)
```

## Arguments

- formula:

  An object of class `formula` specifying the fixed-effects model (e.g.,
  `y ~ x1 + x2`). [`offset()`](https://rdrr.io/r/stats/offset.html) is
  not supported; expected counts go in `exposure`.

- vardir:

  Character string or vector specifying direct sampling variances
  (\\\psi\_{ij}\\) for continuous (Gaussian) responses. Required when
  `family = "gaussian"`.

- domain:

  Character string, column name, or vector referencing the primary area
  identifier in `data`. Must be supplied.

- subarea:

  Optional character string, column name, or vector referencing the
  sub-area identifier in `data`. If `NULL`, sub-areas are numbered
  consecutively per domain.

- data:

  A `data.frame` or tibble containing one row per sub-area.

- family:

  Character string specifying the response likelihood. Options:

  - `"gaussian"`: Continuous response with known sampling variance
    (default).

  - `"binomial"`: Counts or proportions with sample sizes specified by
    `trials`. Proportions (all in \[0, 1\], at least one not a whole
    number) become numbers of cases \\y\_{ij} n\_{ij}\\, without
    rounding. For survey-weighted proportions give effective sample
    sizes (sample size divided by the design effect) in `trials`;
    \\y\_{ij} n\_{ij}\\ is then the effective number of cases (Chen,
    Wakefield and Lumley 2014; Franco and Bell 2015). Direct estimates
    of 0 or 1 are kept as such. See
    [`hb_area`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md).

  - `"poisson"`: Count response with expected exposures specified by
    `exposure`.

- spatial:

  Character string specifying the spatial structure across primary
  areas:

  - `"none"`: Non-spatial independent and identically distributed (IID)
    area effects (default).

  - `"bym2"`: Scaled Besag-York-Mollié 2 spatial model (Riebler et al.,
    2016).

  - `"besag"`: Intrinsic Conditional Autoregressive (ICAR) spatial
    model.

- W:

  Proximity or spatial adjacency matrix across unique primary areas. Can
  be a square `matrix`, `Matrix`, or `spdep` `nb` or `listw` object.
  Dimensions must match the total number of unique primary areas in
  `domain`. Required when `spatial != "none"`.

- weight:

  Optional character string or numeric vector specifying sub-area
  population weights (\\w\_{ij}\\) used to aggregate sub-area
  predictions to primary area estimates \\\hat{\theta}\_i = \sum_j
  w\_{ij} \hat{\theta}\_{ij}\\. If `NULL`, equal weights per area are
  used.

- trials:

  Optional character string or vector specifying total number of trials
  per sub-area, or effective sample sizes, which need not be whole
  numbers. Required when `family = "binomial"`.

- exposure:

  Optional character string or vector specifying expected baseline
  exposures per sub-area for `family = "poisson"`, finite and positive
  for every sub-area with a count. Without it the model is for the mean
  counts.

- engine:

  Estimation engine: `"inla"` (default) or an
  [`inla_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  object, or `"jax"` or a
  [`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  object.
  [`inla_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  holds the approximation strategy, the priors (`prior_prec` for the
  area effect \\\tau_v\\ and `prior_prec_subarea` for the sub-area
  effect \\\tau_u\\, both by default the prior of
  [`inla_engine`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)`(prior_prec = )`;
  `prior_phi` for BYM2), `scale_model`, the number of posterior `draws`
  for the area aggregates of the binomial and Poisson models
  (default 2000) and their `seed`, and further
  [`INLA::inla()`](https://rdrr.io/pkg/INLA/man/inla.html) arguments.
  The Gaussian model is fitted in INLA's `"classic"` mode, the binomial
  and Poisson models in INLA's default `"compact"` mode, as in
  [`hb_area`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md);
  `inla_engine(inla.mode = )` selects a mode.
  [`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  samples the same model by MCMC (see the Engines section).

- scale:

  Logical. If `TRUE` (default), the model is fitted to the response
  divided by its standard deviation (`family = "gaussian"` only; the
  sampling variances accordingly) and to the columns of the design
  matrix divided by theirs, and all results are returned in the units of
  the data, so they do not depend on those units (rupiah or millions of
  rupiah, a proportion or a percentage). `FALSE` fits the data as they
  are. See the section Units of the data in
  [`hb_area`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md).

- compute_area:

  Logical. If `TRUE` (default), computes aggregate primary area-level
  estimates and posterior standard errors: for the Gaussian model with
  INLA from the exact posterior of the weighted sums of the sub-area
  predictors (INLA linear combinations), otherwise from joint posterior
  draws (sampled from the INLA fit, or the MCMC draws with
  [`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)).

- print_result:

  Logical. If `TRUE` (default), prints a summary of results.

## Value

An object of class `c("fastsae_hb_twofold", "fastsae_hb", "fastsae")`
containing:

- `df_hb`: Data frame with sub-area level estimates:

  - `domain`: Primary area identifier.

  - `subarea`: Sub-area identifier.

  - `y`: Direct estimate on the scale of `hb` (NA for unsampled): a
    proportion for the binomial family (the fitted numbers of cases are
    in `cases`) and a rate per unit exposure for Poisson counts with
    `exposure` (counts in `count`).

  - `hb`: Posterior mean estimate of sub-area mean.

  - `linear_pred`: Posterior mean of linear predictor.

  - `vardir`: Direct sampling variance (for Gaussian).

  - `sd`: Posterior standard deviation (standard error).

  - `mse`: Posterior variance (\\\text{sd}^2\\), named as in the EBLUP
    results.

  - `rse`: Relative Standard Error (%).

  - `ci_lower`: 2.5% quantile of posterior credible interval.

  - `ci_upper`: 97.5% quantile of posterior credible interval.

  - `random_effect_area`: Posterior mean of area random effect
    (\\\hat{v}\_i\\).

  - `random_effect_subarea`: Posterior mean of sub-area random effect
    (\\\hat{u}\_{ij}\\).

- `df_area`: Data frame with aggregate primary area-level estimates:

  - `domain`: Primary area identifier.

  - `hb_area`: Aggregate area mean estimate.

  - `sd_area`: Posterior standard error of area estimate.

  - `mse_area`: Posterior variance of the area estimate.

  - `rse_area`: Relative Standard Error of area estimate (%).

  - `ci_lower_area`: 2.5% quantile of area credible interval.

  - `ci_upper_area`: 97.5% quantile of area credible interval.

  - `n_subareas`: Number of sub-areas in the area.

- `df_subarea`: Alias pointing to `df_hb`.

- `estcoef`: Data frame of estimated regression coefficients (\\\beta\\,
  standard error, z-value, p-value, credible intervals).

- `hyperpar`: Data frame of hyperparameter posterior estimates.

- `random_effect_var`: Named vector with the posterior means of the area
  (`sigma2_v`) and sub-area (`sigma2_u`) variances. When a variance is
  close to 0 its posterior is skewed and INLA's summary can be biased
  (on simulated data `sigma2_u` was 0.047 against an exact posterior
  mean of 0.072); the sub-area and area estimates are the reliable
  output.

- `phi`: Estimated spatial variance proportion (for BYM2).

- `goodness`: Model fit metrics (DIC, WAIC, Marginal Log-Likelihood).

- `family`: Response family used.

- `spatial`: Spatial model type used.

- `model`: Label of model (`"HB-TWOFOLD"`).

- `method`: Description of method.

- `convergence`: Logical indicating convergence.

- `level`: `"subarea"`.

- `scaling`: Scales of the response (`y`) and of the design columns
  (`x`) used with `scale = TRUE`, as in
  [`hb_area`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md).

- `fit`: Fitted INLA model object, in the units of the data as described
  in
  [`hb_area`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md),
  or the list returned by the Python backend for the JAX engine.

- `engine`, `engine_spec`: Engine name (`"inla"` or `"jax"`) and its
  settings.

- `draws`, `rhat_max`, `device`, `elapsed_seconds`: With the JAX engine,
  the posterior draws of the sub-area parameters (rows of `df_hb` by
  draws, kept when `jax_engine(keep_draws = TRUE)`), the largest split
  R-hat (`convergence` is `rhat_max < 1.05`), the JAX device and the
  sampling time.

- `call`: Matched function call.

## Engines

Both engines fit the same model with the same default priors and return
the same structure. The standard deviations of the area effect (iid,
Besag or BYM2) and of the iid sub-area effect have half-normal priors
with scale \\s_y\\, the standard deviation of the sub-area direct
estimates, for `family = "gaussian"`, and scale 1 on the link scale
otherwise; the BYM2 mixing parameter has INLA's PC prior and the
coefficients \\N(0, 1000)\\ priors on the scale of the standardised data
(see `scale`). `jax_engine(priors = "weakly_informative")` uses
half-normal(1) standard deviations on the standardised scale instead.
See
[`vignette("hb-priors", package = "fastsae")`](https://ridsonap.is-a.dev/fastsae/articles/hb-priors.md).
Under the earlier PC priors of
[`inla_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md),
on simulated data (20 areas, 56 sub-areas; Gaussian, binomial, Poisson
and Gaussian with BYM2) the area means of the two engines correlated
above 0.999 and differed by a median of 0.02-0.07 posterior SD, with
area SDs 0.85-1.14 times those of INLA. The posterior means of the
variances were larger with MCMC (area variance 0.93 against 0.68 for the
Gaussian model): their posteriors are skewed, and INLA's summary is
biased downwards for small variances. `jax_engine(robust = TRUE)` gives
Student-t area and sub-area effects and `prior_beta = "horseshoe"` a
regularized horseshoe prior on the coefficients.

## References

1.  Torabi, M., & Rao, J. N. K. (2014). On small area estimation under a
    sub-area level model. *Journal of Multivariate Analysis*, 127,
    36-55.

2.  Rao, J. N. K., & Molina, I. (2015). *Small Area Estimation* (2nd
    ed.). John Wiley & Sons.

3.  Chen, C., Wakefield, J., & Lumley, T. (2014). The use of sampling
    weights in Bayesian hierarchical models for small area estimation.
    *Spatial and Spatio-temporal Epidemiology*, 11, 33-43.

4.  Franco, C., & Bell, W. R. (2015). Borrowing information over time in
    binomial/logit normal models for small area estimation. *Statistics
    in Transition new series*, 16(4), 563-584.

5.  Riebler, A., Sørbye, S. H., Simpson, D., & Rue, H. (2016). An
    intuitive Bayesian spatial model for disease mapping that accounts
    for scaling. *Statistical Methods in Medical Research*, 25(4),
    1145-1165.

## Examples

``` r
# \donttest{
if (requireNamespace("INLA", quietly = TRUE)) {
  library(fastsae)
  set.seed(42)
  m <- 10
  dat <- do.call(rbind, lapply(1:m, function(d) {
    nd <- sample(2:4, 1)
    data.frame(
      area = d,
      subarea = paste0(d, "-", seq_len(nd)),
      x1 = rnorm(nd),
      vardir = runif(nd, 0.2, 0.8)
    )
  }))
  dat$y <- 1 + dat$x1 + rnorm(m)[dat$area] + rnorm(nrow(dat), sd = 0.5) +
    rnorm(nrow(dat), sd = sqrt(dat$vardir))

  fit <- hb_twofold(y ~ x1,
    vardir = "vardir", domain = "area",
    subarea = "subarea", data = dat
  )
  summary(fit)
}
#> 
#> ── Fast Small Area Estimation (fastsae) ────────────────────────────────────────
#> Call:
#> hb_twofold(formula = y ~ x1, vardir = "vardir", domain = "area", subarea =
#> "subarea", data = dat)
#> 
#> ✔ Convergence: Yes (INLA mode status 0)
#> Model: HB-TWOFOLD-GAUSSIAN (Non-spatial)
#> Engine: inla
#> Method: INLA (laplace)
#> Area effect variance (sigma2_v): 1.259061 
#> Subarea effect variance (sigma2_u): 0.350956 
#> Spatial mixing fraction (phi): NA 
#> 
#> Fixed Effects Coefficients:
#>                   beta  std.error     zvalue     pvalue   ci_lower ci_upper
#> (Intercept) 9.1769e-01 3.8574e-01 2.3790e+00 1.7358e-02 1.4677e-01   1.6900
#> x1          9.4872e-01 1.6724e-01 5.6727e+00 1.4055e-08 6.0889e-01   1.2704
#> 
#> HB Estimates (First 6 domains):
#>   domain subarea         y        hb linear_pred    vardir        sd       mse
#> 1      1     1-1 2.5249687 2.5696968   2.5696968 0.5114576 0.5562786 0.3094459
#> 2      1     1-2 2.3333192 2.1251855   2.1251854 0.6419530 0.5815872 0.3382437
#> 3      2     2-1 1.2440865 1.2421310   1.2421310 0.4773757 0.5157622 0.2660107
#> 4      2     2-2 0.9335319 0.8008118   0.8008117 0.7640087 0.5769359 0.3328551
#> 5      2     2-3 2.0476243 2.2346664   2.2346665 0.7869359 0.5897849 0.3478462
#> 6      3     3-1 1.6429514 1.4666029   1.4666029 0.5085271 0.5139753 0.2641706
#>        rse   ci_lower ci_upper random_effect_area random_effect_subarea
#> 1 21.64763  1.4711064 3.659026         0.21025982          -0.010540272
#> 2 27.36642  0.9925027 3.284409         0.21025982           0.090037015
#> 3 41.52237  0.2270086 2.259208        -0.05803015          -0.001136502
#> 4 72.04389 -0.3247153 1.958650        -0.05803015           0.042047787
#> 5 26.39253  1.0474091 3.380186        -0.05803015          -0.059242073
#> 6 35.04529  0.4639757 2.494398         0.30829680           0.096356240
#> ... and 22 more rows.
#> 
#> Area-Level Aggregates (First 6 areas):
#>   domain    hb_area   sd_area  mse_area rse_area ci_lower_area ci_upper_area
#> 1      1  2.3474412 0.4831953 0.2334777 20.58392    1.40293018     3.2995141
#> 2      2  1.4258697 0.4277148 0.1829400 29.99677    0.58608504     2.2647932
#> 3      3  1.4775014 0.3967912 0.1574432 26.85555    0.70201308     2.2589085
#> 4      4  3.0259735 0.4045764 0.1636821 13.37012    2.24464170     3.8314406
#> 5      5  0.6768555 0.3570958 0.1275174 52.75805   -0.02281261     1.3784356
#> 6      6 -0.8733942 0.3886867 0.1510774 44.50301   -1.63855068    -0.1150411
#>   n_subareas
#> 1          2
#> 2          3
#> 3          3
#> 4          2
#> 5          3
#> 6          3
#> ... and 4 more areas.
#> 
#> 
#> ── Summary of fastsae Fit ──────────────────────────────────────────────────────
#> Call :
#> hb_twofold(formula = y ~ x1, vardir = "vardir", domain = "area", subarea =
#> "subarea", data = dat)
#> 
#> ✔ Convergence: Yes (in - iterations)
#> Model: HB-TWOFOLD-GAUSSIAN (Non-spatial)
#> Engine: inla
#> Method: INLA (laplace)
#> 
#> Variance Components:
#> sigma2_v (area): 1.259061 
#> sigma2_u (subarea): 0.350956 
#> phi (spatial fraction): NA 
#> 
#> Coefficients:
#>                   beta  std.error     zvalue     pvalue   ci_lower ci_upper
#> (Intercept) 9.1769e-01 3.8574e-01 2.3790e+00 1.7358e-02 1.4677e-01   1.6900
#> x1          9.4872e-01 1.6724e-01 5.6727e+00 1.4055e-08 6.0889e-01   1.2704
#> 
#> Hyperparameters:
#>                                  mean       sd 0.025quant  0.5quant 0.975quant
#> Precision for ..area_id..    1.178734 0.807154  0.2766485 0.9744473   3.289276
#> Precision for ..subarea_id.. 5.378813 5.817959  0.9104607 3.6648276  20.558618
#>                                   mode
#> Precision for ..area_id..    0.6570571
#> Precision for ..subarea_id.. 1.9938337
#> 
#> Goodness of Fit:
#> $dic
#> [1] 76.5047
#> 
#> $p_eff_dic
#> [1] 16.65743
#> 
#> $waic
#> [1] 75.46985
#> 
#> $p_eff_waic
#> [1] 11.8387
#> 
#> $mlik
#> log marginal-likelihood (integration) 
#>                             -50.04534 
#> 
#> 
#> HB Summary Statistics:
#>        hb           linear_pred            sd              mse        
#>  Min.   :-1.7358   Min.   :-1.7358   Min.   :0.4117   Min.   :0.1695  
#>  1st Qu.: 0.2104   1st Qu.: 0.2104   1st Qu.:0.5083   1st Qu.:0.2584  
#>  Median : 1.2596   Median : 1.2596   Median :0.5463   Median :0.2984  
#>  Mean   : 1.0570   Mean   : 1.0570   Mean   :0.5318   Mean   :0.2865  
#>  3rd Qu.: 2.0837   3rd Qu.: 2.0837   3rd Qu.:0.5774   3rd Qu.:0.3334  
#>  Max.   : 3.3672   Max.   : 3.3672   Max.   :0.6495   Max.   :0.4218  
#>       rse         
#>  Min.   :  15.33  
#>  1st Qu.:  27.12  
#>  Median :  35.44  
#>  Mean   : 173.22  
#>  3rd Qu.:  71.63  
#>  Max.   :2223.82  
#> 
# }
```
