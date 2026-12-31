# Hierarchical Bayes for Unit-Level Small Area Estimation

Estimates small area parameters using unit-level Hierarchical Bayesian
models (Battese-Harter-Fuller model and generalized linear mixed models)
with Integrated Nested Laplace Approximations (INLA) or by full MCMC
([`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md),
NumPyro NUTS). Supports Gaussian, Binomial (logistic regression for
binary unit responses), and Poisson likelihoods, with optional spatial
random effect structures (BYM2, Besag) and finite population
adjustments.

## Usage

``` r
hb_unit(
  formula,
  unit_data,
  Xpop,
  domain_var,
  popsize_var = NULL,
  family = c("gaussian", "binomial", "poisson"),
  spatial = c("none", "bym2", "besag"),
  W = NULL,
  popnmean_xpop = NULL,
  engine = "inla",
  scale = TRUE,
  print_result = TRUE
)
```

## Arguments

- formula:

  An object of class `formula` specifying the unit-level fixed-effects
  model (e.g., `y ~ x1 + x2`). Factors, interactions, transformed
  covariates such as `log(x)` and a model without an intercept
  (`y ~ 0 + x`) are allowed,
  [`offset()`](https://rdrr.io/r/stats/offset.html) is not.

- unit_data:

  A `data.frame` containing the unit-level survey sample data.

- Xpop:

  A `data.frame` containing auxiliary population information for all
  domains (either domain population means or unit-level population
  records). Must contain the domain identifier specified by
  `domain_var`. See Details for transformed covariates and factors.

- domain_var:

  Character string specifying the column name for the domain identifier
  in both `unit_data` and `Xpop`.

- popsize_var:

  Optional character string specifying the column name for domain
  population sizes (\\N_d\\) in `Xpop` (in a unit-level `Xpop` the same
  value in all rows of a domain; its rows are not counted). If provided,
  finite population adjustment \\\hat{\bar{Y}}\_d = f_d \bar{y}\_{d,s} +
  (1 - f_d) \hat{\mu}\_{d,r}\\ is computed, where \\f_d = n_d / N_d\\.
  If `NULL`, the superpopulation expectation \\\hat{\bar{Y}}\_d =
  \bar{X}\_d^\top \hat{\beta} + \hat{u}\_d\\ is reported.

- family:

  Character string specifying the response likelihood. Options:

  - `"gaussian"`: Continuous response (Battese-Harter-Fuller model,
    default).

  - `"binomial"`: Binary / Bernoulli response (0 or 1, e.g. poverty
    indicator).

  - `"poisson"`: Count response (non-negative integer).

  The domain means of `"binomial"` and `"poisson"` are approximate and
  biased; see Details.

- spatial:

  Character string specifying the spatial random effect structure across
  domains:

  - `"none"`: Non-spatial independent and identically distributed (IID)
    domain effects (default).

  - `"bym2"`: Scaled Besag-York-Mollié 2 spatial model (Riebler et al.,
    2016).

  - `"besag"`: Intrinsic Conditional Autoregressive (ICAR) spatial
    model.

- W:

  Proximity or spatial adjacency matrix. Can be a square `matrix`,
  `Matrix`, or `spdep` `nb` or `listw` object. Dimensions must match the
  total number of unique domains in `Xpop`. Required when
  `spatial != "none"`.

- popnmean_xpop:

  Optional matrix or data frame of the population means of the
  covariates: one row per domain, in the order in which the domains
  appear in `Xpop`, with the columns of the design matrix (matched by
  name if all names are there, otherwise by position, with or without
  the intercept). If `NULL` (default), they are taken from `Xpop`.

- engine:

  Estimation engine: `"inla"` (default) or an
  [`inla_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  object, or `"jax"` or a
  [`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  object for MCMC (see the section Engines). An
  [`inla_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  holds the approximation strategy, the priors (`prior_prec`, default
  half-normal with the scale of the unit responses for
  `family = "gaussian"`, see
  [`inla_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md);
  `prior_phi` for BYM2), `scale_model` and further
  [`INLA::inla()`](https://rdrr.io/pkg/INLA/man/inla.html) arguments.
  The Gaussian model is fitted in INLA's `"classic"` mode, the binomial
  and Poisson models in INLA's default `"compact"` mode (for them
  classic was much slower: 72 s against 2.6 s for 4000 binary units);
  `inla_engine(inla.mode = )` selects a mode.

- scale:

  Logical. If `TRUE` (default), the model is fitted to the response
  divided by its standard deviation (`family = "gaussian"` only) and to
  the columns of the design matrix divided by theirs, and all results
  are returned in the units of the data, so they do not depend on those
  units (rupiah or millions of rupiah, a proportion or a percentage).
  `FALSE` fits the data as they are. See the section Units of the data
  in
  [`hb_area`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md).

- print_result:

  Logical. If `TRUE` (default), prints a summary of results.

## Value

An object of class `c("fastsae_hb_unit", "fastsae_hb", "fastsae")`
containing:

- `df_hb`: Data frame with domain estimates, including:

  - `domain`: Domain identifier.

  - `hb`: Estimated domain mean or proportion.

  - `linear_pred`: Posterior mean of domain linear predictor.

  - `sd`: Posterior standard deviation (standard error).

  - `mse`: Posterior variance (\\\text{sd}^2\\), named as in the EBLUP
    results.

  - `rse`: Relative Standard Error (%).

  - `ci_lower`: 2.5% quantile of posterior credible interval.

  - `ci_upper`: 97.5% quantile of posterior credible interval.

  - `samp_size`: Sample size (\\n_d\\) in the domain (0 for unsampled).

  - `pop_size`: Population size (\\N_d\\), if `popsize_var` is provided.

  - `estimated_total`: Estimated domain population total (if
    `popsize_var` is provided).

  - `sample_mean`: Direct sample mean (\\\bar{y}\_{d,s}\\).

  - `random_effect`: Posterior mean of domain random effect
    (\\\hat{u}\_d\\).

- `estcoef`: Data frame of estimated regression coefficients (posterior
  mean, sd, z-value, p-value, credible intervals).

- `hyperpar`: Data frame of hyperparameter posterior estimates.

- `random_effect_var`: Posterior mean of the domain random effect
  variance (\\\sigma_u^2\\). With few domains its posterior is skewed
  and INLA's summary of it can be inaccurate (on `cornsoybean`, 12
  counties: about 115 against an exact posterior mean of 100 and median
  of 68, while the county means and SDs agree with the exact posterior).
  Do not read it as a REML estimate; the domain estimates in `df_hb` are
  the reliable output.

- `residual_var`: Estimated residual variance (\\\sigma_e^2\\, for
  Gaussian).

- `phi`: Estimated spatial variance proportion (for BYM2).

- `goodness`: Model fit metrics (DIC, WAIC, Marginal Log-Likelihood).

- `family`: Response family used.

- `spatial`: Spatial model type used.

- `unsampled_domains`: Character vector of unsampled domain identifiers.

- `scaling`: Scales of the response (`y`) and of the design columns
  (`x`) used with `scale = TRUE`, as in
  [`hb_area`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md).

- `fit`: Fitted INLA model object, in the units of the data as described
  in [`hb_area`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
  (the NumPyro output for
  [`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)).

- `engine`, `engine_spec`: Engine name (`"inla"` or `"jax"`) and its
  settings.

- `draws`, `rhat_max`, `device`, `elapsed_seconds`: With
  [`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md),
  the domains x draws matrix of the domain means (if
  `keep_draws = TRUE`), the largest split R-hat (`convergence` is
  `rhat_max < 1.05`), the device used and the sampling time.

- `call`: Matched function call.

## Details

**Population means.** The domain means are predicted at the population
means of the columns of the design matrix (Battese, Harter and Fuller,
1988). For a transformed covariate this is the mean of `log(x)`, not the
logarithm of the mean of `x`, and for a factor the share of each level.
With unit-level records in `Xpop` they are computed from the records.
With one row per domain, `Xpop` needs a column with the name of each
such column (`` `log(x)` ``, `gb` for level `b` of `g`); a term is
computed from the covariates in `Xpop` only if this gives its mean, as
for `I(x / 1000)` or a factor that is constant within the domains, and
is an error otherwise.

**Non-Gaussian families.** The non-sampled part of a domain mean is
predicted at the mean covariates of the non-sampled units, \\g^{-1}(\bar
x\_{d,r}^\top\beta + u_d)\\. For the identity link of `"gaussian"` this
is the mean of \\x_j^\top\beta + u_d\\ over the units. For the logit and
log links of `"binomial"` and `"poisson"` it is not: the mean of
\\g^{-1}(x_j^\top\beta + u_d)\\ over the units differs from it whenever
the covariates vary within the domain (for the log link it is larger by
the factor \\E\[\exp((x_j - \bar x)^\top\beta)\] \> 1\\). In a
simulation with one normal covariate of within-domain variance 1, the
domain means of the sampled domains were biased by -8% (binomial, slope
1.2) and -16% (Poisson, slope 0.6), and the 95% credible intervals
covered the true means in 90% and 78% of the cases. Unbiased estimation
needs the covariates of every population unit, as in the empirical best
predictor of Molina and Rao (2010); a unit-level `Xpop` is currently
averaged per domain. A warning is given for these families.

## Engines

Both engines fit the same model from the sampled units, with the same
default priors, and return the same structure. The standard deviations
of the domain effect and, for `"gaussian"`, of the unit errors have
half-normal priors with scale \\s_y\\, the standard deviation of the
sampled unit responses (scale 1 on the link scale for `"binomial"` and
`"poisson"`), and the coefficients \\N(0, 1000)\\ priors on the scale of
the standardised data (see `scale`).
`jax_engine(priors = "weakly_informative")` uses half-normal(1) standard
deviations and \\N(0, 10^2)\\ coefficients (\\N(0, 2.5^2)\\ for
`"binomial"`) on that scale instead. See
[`vignette("hb-priors", package = "fastsae")`](https://ridsonap.is-a.dev/fastsae/articles/hb-priors.md).
The domain means, SDs and 2.5%/97.5% quantiles are computed from the
MCMC draws; with `popsize_var` each draw of the Gaussian domain mean
includes the mean error of the non-sampled units, \\N(0, \sigma_e^2 /
(N_d - n_d))\\ for that draw of \\\sigma_e^2\\ (the INLA engine adds its
posterior mean to the variance and gives a normal interval).

The following comparisons were made with the earlier default priors
(half-normal(1) on the standardised scale for
[`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md),
INLA's log-gamma priors on the precisions). On simulated data (30
domains, three unsampled) a Stan fit of the same model and priors gave
domain means within 0.04 posterior SD and SDs within 5% for the Gaussian
(also with BYM2), Bernoulli and Poisson models. With their own priors,
`hbsae::fSAE(method = "HB")` (Gaussian, numerical integration over the
variance ratio, flat priors) and the INLA engine gave domain means
within 0.1 and 0.06 posterior SD. With few domains the prior of the
domain variance matters: on `cornsoybean` (12 counties) the county SDs
of the JAX engine were 1.1-1.4 times those of INLA under these earlier
priors. With the current shared priors they are 0.98-1.06 times those of
INLA, and both engines match the exact posterior (INLA within 0.06 and
JAX within 0.14 posterior SD).

## References

1.  Molina, I., & Rao, J. N. K. (2010). Small area estimation of poverty
    indicators. *Canadian Journal of Statistics*, 38(3), 369-385.

2.  Battese, G. E., Harter, R. M., & Fuller, W. A. (1988). An
    error-components model for prediction of county crop areas using
    survey and satellite data. *Journal of the American Statistical
    Association*, 83(401), 28-36.

3.  Rao, J. N. K., & Molina, I. (2015). *Small Area Estimation* (2nd
    ed.). John Wiley & Sons.

4.  Riebler, A., Sørbye, S. H., Simpson, D., & Rue, H. (2016). An
    intuitive Bayesian spatial model for disease mapping that accounts
    for scaling. *Statistical Methods in Medical Research*, 25(4),
    1145-1165.

5.  Rue, H., Martino, S., & Chopin, N. (2009). Approximate Bayesian
    inference for latent Gaussian models by using integrated nested
    Laplace approximations. *Journal of the Royal Statistical Society:
    Series B*, 71(2), 319-392.

## Examples

``` r
# \donttest{
if (requireNamespace("INLA", quietly = TRUE)) {
  library(fastsae)
  data(cornsoybean)
  data(cornsoybeanmeans)

  # Prepare auxiliary population means
  df_pop <- cornsoybeanmeans
  names(df_pop)[names(df_pop) == "MeanCornPixPerSeg"] <- "CornPix"
  names(df_pop)[names(df_pop) == "MeanSoyBeansPixPerSeg"] <- "SoyBeansPix"

  # Unit survey data
  df_sample <- cornsoybean
  names(df_sample)[names(df_sample) == "County"] <- "CountyIndex"

  # Fit unit-level Hierarchical Bayes model
  fit_hb_u <- hb_unit(
    formula = CornHec ~ CornPix + SoyBeansPix,
    unit_data = df_sample,
    Xpop = df_pop,
    domain_var = "CountyIndex",
    popsize_var = "PopnSegments"
  )
  print(fit_hb_u)
}
#> 
#> ── Fast Small Area Estimation (fastsae) ────────────────────────────────────────
#> Call:
#> hb_unit(formula = CornHec ~ CornPix + SoyBeansPix, unit_data = df_sample, Xpop
#> = df_pop, domain_var = "CountyIndex", popsize_var = "PopnSegments")
#> 
#> ✔ Convergence: Yes (INLA mode status 0)
#> Model: HB-UNIT-GAUSSIAN (Non-spatial)
#> Engine: inla
#> Method: INLA (laplace)
#> Random effect variance (sigma2_u): 104.3007 
#> Spatial mixing fraction (phi): NA 
#> 
#> Fixed Effects Coefficients:
#>                    beta   std.error      zvalue      pvalue    ci_lower
#> (Intercept)  1.7506e+01  3.2768e+01  5.3424e-01  5.9318e-01 -4.7078e+01
#> CornPix      3.6698e-01  6.8750e-02  5.3378e+00  9.4076e-08  2.3120e-01
#> SoyBeansPix -2.9325e-02  7.1404e-02 -4.1070e-01  6.8130e-01 -1.7017e-01
#>             ci_upper
#> (Intercept)  82.1888
#> CornPix       0.5024
#> SoyBeansPix   0.1115
#> 
#> HB Estimates (First 6 domains):
#>   domain        y       hb linear_pred   vardir       sd      mse      rse
#> 1      1 165.7600 122.8755    122.7967 319.9791 8.950376 80.10923 7.284102
#> 2      2  96.3200 123.7875    123.8361 319.9791 8.808976 77.59806 7.116210
#> 3      3  76.0800 112.1130    112.2046 319.9791 9.579655 91.76979 8.544642
#> 4      4 150.8900 114.6960    114.5245 159.9895 8.068596 65.10224 7.034766
#> 5      5 158.6233 137.0883    136.9731 106.6597 8.570449 73.45260 6.251774
#> 6      6 102.5233 108.9547    108.9887 106.6597 7.427856 55.17305 6.817382
#>    ci_lower ci_upper samp_size sample_mean random_effect pop_size
#> 1 105.33275 140.4182         1    165.7600      2.555850      545
#> 2 106.52187 141.0531         1     96.3200      1.778774      566
#> 3  93.33688 130.8891         1     76.0800     -5.676630      394
#> 4  98.88156 130.5105         2    150.8900     -3.047750      424
#> 5 120.29020 153.8864         3    158.6233      8.216782      564
#> 6  94.39607 123.5133         3    102.5233      4.316881      570
#>   estimated_total
#> 1        66967.14
#> 2        70063.71
#> 3        44172.52
#> 4        48631.11
#> 5        77317.79
#> 6        62104.16
#> ... and 6 more rows.
#> 
#> 
#> ── Fast Small Area Estimation (fastsae) ────────────────────────────────────────
#> Call:
#> hb_unit(formula = CornHec ~ CornPix + SoyBeansPix, unit_data = df_sample, Xpop
#> = df_pop, domain_var = "CountyIndex", popsize_var = "PopnSegments")
#> 
#> ✔ Convergence: Yes (INLA mode status 0)
#> Model: HB-UNIT-GAUSSIAN (Non-spatial)
#> Engine: inla
#> Method: INLA (laplace)
#> Random effect variance (sigma2_u): 104.3007 
#> Spatial mixing fraction (phi): NA 
#> 
#> Fixed Effects Coefficients:
#>                    beta   std.error      zvalue      pvalue    ci_lower
#> (Intercept)  1.7506e+01  3.2768e+01  5.3424e-01  5.9318e-01 -4.7078e+01
#> CornPix      3.6698e-01  6.8750e-02  5.3378e+00  9.4076e-08  2.3120e-01
#> SoyBeansPix -2.9325e-02  7.1404e-02 -4.1070e-01  6.8130e-01 -1.7017e-01
#>             ci_upper
#> (Intercept)  82.1888
#> CornPix       0.5024
#> SoyBeansPix   0.1115
#> 
#> HB Estimates (First 6 domains):
#>   domain        y       hb linear_pred   vardir       sd      mse      rse
#> 1      1 165.7600 122.8755    122.7967 319.9791 8.950376 80.10923 7.284102
#> 2      2  96.3200 123.7875    123.8361 319.9791 8.808976 77.59806 7.116210
#> 3      3  76.0800 112.1130    112.2046 319.9791 9.579655 91.76979 8.544642
#> 4      4 150.8900 114.6960    114.5245 159.9895 8.068596 65.10224 7.034766
#> 5      5 158.6233 137.0883    136.9731 106.6597 8.570449 73.45260 6.251774
#> 6      6 102.5233 108.9547    108.9887 106.6597 7.427856 55.17305 6.817382
#>    ci_lower ci_upper samp_size sample_mean random_effect pop_size
#> 1 105.33275 140.4182         1    165.7600      2.555850      545
#> 2 106.52187 141.0531         1     96.3200      1.778774      566
#> 3  93.33688 130.8891         1     76.0800     -5.676630      394
#> 4  98.88156 130.5105         2    150.8900     -3.047750      424
#> 5 120.29020 153.8864         3    158.6233      8.216782      564
#> 6  94.39607 123.5133         3    102.5233      4.316881      570
#>   estimated_total
#> 1        66967.14
#> 2        70063.71
#> 3        44172.52
#> 4        48631.11
#> 5        77317.79
#> 6        62104.16
#> ... and 6 more rows.
#> 
# }
```
