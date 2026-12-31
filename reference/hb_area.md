# Hierarchical Bayes for Area-Level Small Area Estimation

Estimates small area parameters using area-level Hierarchical Bayesian
models under various distributions (Gaussian, Binomial, Poisson,
Negative Binomial, Beta, Gamma, Extended Beta, Zero-Inflated Binomial)
and spatial random effect structures (non-spatial, BYM2, BYM,
Besag/ICAR, Leroux, SAR). Two estimation engines are available through
`engine`:

- [`inla_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  (default, or `"inla"`): Integrated Nested Laplace Approximations
  (INLA; Rue et al., 2009).

- [`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  (or `"jax"`): full MCMC with the No-U-Turn sampler of 'NumPyro' (Phan
  et al., 2019) on 'JAX', on the CPU, an NVIDIA GPU or the Apple silicon
  GPU. Needs Python with `jax` and `numpyro` through reticulate; see
  [`setup_numpyro_env`](https://ridsonap.is-a.dev/fastsae/reference/setup_numpyro_env.md).

The engine constructors hold all engine settings (priors, approximation
strategy and further
[`INLA::inla()`](https://rdrr.io/pkg/INLA/man/inla.html) arguments for
INLA; MCMC length, device and coefficient prior for JAX), so `hb_area()`
itself only describes the model.

## Usage

``` r
hb_area(
  formula,
  data,
  domain = NULL,
  time = NULL,
  family = c("gaussian", "binomial", "poisson", "nbinomial", "beta", "gamma", "extbeta",
    "zib"),
  spatial = c("none", "bym2", "bym", "besag", "generic1", "leroux", "sar"),
  temporal = c("none", "rw1", "rw2", "ar1", "iid"),
  st_interaction = c("none", "domain-specific", "separable", "type1", "type2", "type3",
    "type4"),
  W = NULL,
  vardir = NULL,
  trials = NULL,
  exposure = NULL,
  households = NULL,
  zi_formula = NULL,
  var_x = NULL,
  me_model = c("structural", "functional"),
  engine = "inla",
  scale = TRUE,
  self_benchmark = FALSE,
  benchmark_weight = NULL,
  benchmark_target = NULL,
  benchmark_group = NULL,
  benchmark_method = c("posterior", "wfq"),
  print_result = TRUE
)
```

## Arguments

- formula:

  An object of class `formula` specifying the fixed-effects model (e.g.,
  `y ~ x1 + x2`). [`offset()`](https://rdrr.io/r/stats/offset.html) is
  not supported; expected counts go in `exposure`.

- data:

  A `data.frame` containing the area-level data (one row per area, or
  per area and period). Areas without a direct estimate (unsampled
  areas) are kept as rows with `NA` response and their covariates; they
  are predicted from the model. An area with no row in `data` has no
  covariates and is not predicted.

- domain:

  Vector, column name, or one-sided formula referencing the area/domain
  identifier in `data`. If `NULL`, domains are numbered consecutively.

- time:

  Vector, column name, or one-sided formula referencing the time period
  identifier in `data` (e.g. `time = "year"` or `~year`). Required when
  `temporal != "none"`.

- family:

  Character string specifying the response distribution / likelihood.
  Options:

  - `"gaussian"`: Continuous response (Fay-Herriot model). If `vardir`
    is provided, sampling variances are treated as known. If
    `vardir = NULL`, residual variance is estimated, with a
    half-normal(sd y) prior on its SD; it is then only weakly identified
    against the area effect.

  - `"binomial"`: Counts or proportions. Requires `trials`. Proportions
    (all in \[0, 1\], at least one not a whole number) are turned into
    numbers of cases \\y_i n_i\\, without rounding. For survey-weighted
    proportions give effective sample sizes \\n_i = n_i^{obs} /
    \mathrm{deff}\_i\\ in `trials`: then \\y_i n_i\\ is the effective
    number of cases and the binomial variance \\p_i(1 - p_i)/n_i\\
    matches the design variance of the direct estimate (Chen, Wakefield
    and Lumley 2014; Franco and Bell 2015). Direct estimates of 0 or 1
    are kept as such. Non-integer cases or trials use INLA's
    `"xbinomial"` likelihood, which equals the binomial one on whole
    numbers. The design effects are not estimated by the model: the
    intervals are only as good as the effective sample sizes.

  - `"poisson"`: Count response / disease rate. Supports `exposure`.

  - `"nbinomial"`: Negative Binomial for overdispersed counts. If
    `vardir` is provided, the size of each area is fixed by \\V_i =
    \mu_i + \mu_i^2/n_i\\ at \\n_i = \hat\mu_i^2/(V_i - \hat\mu_i)\\ (a
    near-Poisson size when \\V_i \le \hat\mu_i\\), with \\\hat\mu_i\\
    the posterior mean of a first fit that estimates one size (so the
    model is fitted twice); without `vardir` that common size is weakly
    identified against the area effect (a warning).

  - `"beta"`: Continuous proportions strictly in (0, 1). If `vardir` is
    provided, the precision of each area is fixed by \\V_i = \mu_i(1 -
    \mu_i)/(\phi_i + 1)\\ at \\\phi_i = \hat\mu_i(1 - \hat\mu_i)/V_i -
    1\\ (at least 1), with \\\hat\mu_i\\ the posterior mean of a first
    fit with the precision at the direct estimate \\y_i\\ (Janicki
    2020), so the model is fitted twice. If `trials` is provided
    instead, the precision is \\n_i - 1\\ (simple random sampling; give
    effective sample sizes for complex designs, which gives the
    beta-logistic model of Liu, Lahiri and Kalton 2014); with both,
    `trials` is ignored (a warning). Without either, one precision is
    estimated, which is weakly identified against the area effect.

  - `"gamma"`: Skewed positive continuous response. If `vardir` is
    provided, the precision of each area is scaled as \\y_i^2 / V_i\\;
    without it the precision is estimated from one observation per area,
    which is weakly identified against the area effect (a warning; with
    INLA the 95% intervals covered 83-88% of the true means in a
    simulation, 91-95% with `vardir`).

  - `"extbeta"`: Extended Beta model of De Nicolò, Fabrizi and
    Gardini (2024) for proportions in \[0, 1\], with
    [`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
    only. Direct estimates of 0 or 1 are treated as censored: with
    \\m_i\\ sampled households (`households`), \\y_i\\ is 0 with
    probability \\p\_{0i} = \[1 + \mu_i(\lambda - 2)\]^{m_i - 1} / (1 -
    \mu_i)^{m_i - 2}\\, 1 with probability \\p\_{1i} = \mu_i
    \lambda^{m_i - 1}\\, and otherwise \\\mathrm{Beta}(\mu_i \phi_i,
    (1 - \mu_i)\phi_i)\\ with \\\phi_i = n_i - 1\\ from the effective
    sample sizes in `trials` (their Eqs. 4-6); \\\mathrm{logit}(\mu_i)\\
    is the linear predictor. One parameter \\\lambda\\, the probability
    that a household is poor given that another one is, carries the
    dependence between households; it lies in \\\[\lambda_L, 1\]\\,
    \\\lambda_L = \max\\0, \max_i (2\mu_i - 1)/\mu_i\\\\ over the
    sampled areas, and \\\lambda = \mu_i\\ means independent households.
    The area parameter `hb` is \\\theta_i = (1 - p\_{0i} -
    p\_{1i})\mu_i + p\_{1i}\\ (their Eq. 7) in sampled areas and
    \\\mu_i\\ in areas without a direct estimate (their Sec. 4.1.3). The
    prior on \\\lambda\\ is uniform on its support, as in the paper
    (Sec. 4.1.1); tipsae 1.0.3 puts a lognormal(0, 1) truncated to
    (0, 1) on \\(\lambda - \lambda_L)/(1 - \lambda_L)\\ instead. In a
    simulation (30 and 80 areas,
    `benchmarks/validation/extbeta_lambda_prior.R`) the two priors gave
    the same area estimates (RMSE within 0.001, same interval coverage)
    and neither estimated \\\lambda\\ better in every scenario. Against
    tipsae with the same prior on \\\lambda\\, the posterior means
    agreed within 0.006 (0.06 posterior SD); with the uniform prior,
    within 0.008 (0.18 SD). `vardir` is not accepted (it is not defined
    for estimates of 0 or 1), and an area with one household cannot have
    an estimate strictly inside (0, 1). This is the
    `likelihood = "ExtBeta"` model of tipsae (De Nicolò and Gardini,
    2024). INLA has no such likelihood: the bound \\\lambda_L\\ ties
    every area to the means of all the others.

  - `"zib"`: Zero-inflated binomial model (Lambert, 1992; Hall, 2000)
    for proportions with many direct estimates of 0, with
    [`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
    only. Requires `trials`; proportions are turned into (effective)
    numbers of cases \\y_i n_i\\ as for `"binomial"`, without rounding.
    An area is a structural zero (\\s_i = 1\\, no case in the
    population) with probability \\\pi_i\\; otherwise its cases are
    binomial, extended to real \\y_i\\ and \\n_i\\ through the gamma
    function as INLA's `"xbinomial"`: \\P(y_i = 0) = \pi_i + (1 -
    \pi_i)(1 - p_i)^{n_i}\\ and, for \\y_i \> 0\\, \\(1 -
    \pi_i)\\\mathrm{Bin}(y_i; n_i, p_i)\\. \\\mathrm{logit}(p_i)\\ is
    the linear predictor with all the random effects;
    \\\mathrm{logit}(\pi_i)\\ is given by `zi_formula`. The area
    parameter `hb` is \\\theta_i = (1 - s_i) p_i\\: in each posterior
    draw \\s_i\\ is drawn from its distribution given the data, with
    probability \\\pi_i / P(y_i = 0)\\ for a direct estimate of 0, 0 for
    a positive one, and \\\pi_i\\ in areas without a direct estimate
    (draws from `seed` of the engine). Its posterior can therefore have
    mass at 0. The intercept of `zi_formula` has a Logistic(0, 1) prior
    (a uniform prior on \\\pi\\ when it is the only term; for its
    covariates at their means with `scale = TRUE`), the other
    coefficients N(0, 2.5^2) for the standardized covariates (for the
    covariates as they are with `scale = FALSE`). With small samples,
    structural and sampling zeros (no eligible unit in the sample) are
    only weakly told apart: on data without structural zeros (5
    simulated data sets of 100 areas, 45-54% zeros,
    `benchmarks/validation/zib_sampling_zeros.R`) the posterior mean of
    \\\pi\\ was 0.04-0.19, the estimates of the zero areas 3-20% lower
    than with `"binomial"`, the RMSE up to 22% higher and the 95%
    coverage 0.79-0.97 (binomial 0.91-0.97). Use it when structural
    zeros are plausible, and compare with the binomial fit. Without any
    direct estimate of 0, \\\pi\\ follows its prior (a warning). The
    linear predictor of \\p_i\\ is bounded to \[-20, 20\], not the \[-8,
    8\] of the binomial family, so rare outcomes (\\p_i\\ below 0.03%)
    are not cut off. `vardir` is not accepted. INLA's zero-inflated
    binomial likelihoods need whole numbers of cases and trials and a
    constant \\\pi\\, so
    [`inla_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
    stops with an error. Against the same model in Stan (5 simulated
    data sets of 80 areas, `benchmarks/validation/zib_stan.R`) the
    posterior means of \\\theta_i\\ agreed within 0.05 posterior SD and
    the posterior SDs within 2%.

- spatial:

  Character string specifying the spatial random effect structure:

  - `"none"`: Non-spatial IID area random intercept (default).

  - `"bym2"`: Scaled Besag-York-Mollié 2 model (Riebler et al., 2016),
    decomposing area variance into spatial (\\\phi\\) and unstructured
    components.

  - `"bym"`: Classic Besag-York-Mollié (1991) model.

  - `"besag"`: Intrinsic Conditional Autoregressive (ICAR) model.

  - `"generic1"`: Leroux spatial autoregressive model.

  - `"sar"`: Simultaneous autoregressive (SAR) area effect, \\\eta =
    X\beta + u\\, \\u = (I - \rho W)^{-1}\epsilon\\, \\\epsilon \sim
    N(0, \sigma^2 I)\\: the model of
    [`eblup_sfh`](https://ridsonap.is-a.dev/fastsae/reference/eblup_sfh.md)
    (Petrucci and Salvati, 2006), with \\\rho\\ uniform on \\\|\rho\|
    \le 0.999\\. With INLA it is the `"slm"` latent model with a zero
    covariate matrix, so that only \\\epsilon\\ is filtered. Not
    combinable with the `"type3"`, `"type4"` and `"separable"`
    interactions, which are CAR fields.

- temporal:

  Character string specifying the temporal random effect structure:

  - `"none"`: No temporal random effect (default cross-sectional model).

  - `"rw1"`: First-order random walk across time periods.

  - `"rw2"`: Second-order random walk across time periods.

  - `"ar1"`: First-order autoregressive process across time periods.

  - `"iid"`: Unstructured independent time effects.

  With `engine = jax_engine()`, the `"rw1"` and `"ar1"` effects sum to
  zero over the periods (`"ar1"` only when the model has an intercept),
  so the intercept is the mean level: over a few periods the level of an
  AR(1) effect otherwise trades off against the intercept and NUTS
  diverges. INLA fits `"ar1"` without this constraint, so the intercepts
  of the two engines differ by the mean of the time effects.

- st_interaction:

  Character string specifying the spatio-temporal structure. All but
  `"none"` need a time effect (`temporal` and `time`):

  - `"none"`: Additive main spatial and temporal effects (default).

  - `"domain-specific"`: Domain-specific temporal random walk / AR(1)
    dynamics with shared variance parameter (directly corresponds to the
    tipsae spatio-temporal model). Not available with
    `temporal = "rw2"`: without a common trend, the linear trend of a
    domain without direct estimates has a flat prior; use `"type2"`.

  - `"separable"`: Grouped dynamic spatial field evolving over time via
    AR(1) (corresponds to classical Spatio-Temporal Fay-Herriot models,
    Marhuenda et al. 2013). Only `temporal = "ar1"` or `"iid"`: with a
    random walk in time every domain's level in the field has a flat
    prior, as the field has no spatial main effect; use `"type4"`.

  - `"type1"`: Knorr-Held (2000) Type I interaction (unstructured space
    \\\times\\ unstructured time).

  - `"type2"`: Knorr-Held Type II interaction (unstructured space
    \\\times\\ structured time): an independent `temporal` process for
    each domain.

  - `"type3"`: Knorr-Held Type III interaction (structured space
    \\\times\\ unstructured time): an independent ICAR field for each
    period.

  - `"type4"`: Knorr-Held Type IV interaction (structured space
    \\\times\\ structured time): an ICAR field evolving over time with
    the `temporal` structure.

  The `"type*"` options add the interaction to the main spatial and
  temporal effects. `"type3"` and `"type4"` need a structured `spatial`
  effect (`"bym2"`, `"bym"`, `"besag"` or `"leroux"`); with INLA the
  interaction is an ICAR (`"besag"`) field on the graph of `W`. With
  `temporal = "rw1"` or `"rw2"`, the type IV interaction (and type II
  with `"rw2"`) uses the scaled Kronecker structure with all the
  identifiability constraints of Knorr-Held (2000): sums over the
  domains are 0 in every period, and sums over the periods (and, for
  `"rw2"`, linear trends) are 0 in every domain. INLA's default
  constraints leave the latter out; with them alone, a domain without
  direct estimates had a posterior SD of 36-58 (other domains about
  0.4).

- W:

  Proximity or spatial adjacency matrix. Can be a square `matrix`,
  `Matrix`, or `spdep` `nb` or `listw` object. Dimensions must match the
  total number of domains in `data`. Required when `spatial != "none"`.
  The CAR models (`"besag"`, `"bym"`, `"bym2"`, `"leroux"`) use only the
  neighbourhood pattern `W > 0`, not the weights: give a neighbourhood
  graph (for example `create_weights(method = "queen")` or `"knn"`). A
  dense matrix such as distance-decay weights becomes a nearly complete
  graph and gives a warning. `"sar"` uses the weights, row-standardised
  (as
  [`eblup_sfh`](https://ridsonap.is-a.dev/fastsae/reference/eblup_sfh.md)
  expects).

- vardir:

  Vector, column name, or formula specifying the sampling variances of
  the direct estimator (for `family = "gaussian"`, `"beta"`, `"gamma"`
  or `"nbinomial"`).

- trials:

  Vector, column name, or formula specifying sample sizes / total trials
  per area (for `family = "binomial"`, `"zib"`, `"beta"` or
  `"extbeta"`); effective sample sizes (sample size divided by the
  design effect) need not be whole numbers.

- exposure:

  Vector, column name, or formula specifying expected counts or
  population exposure offsets (for `family = "poisson"` or
  `"nbinomial"`). They must be finite and positive for every area with a
  count; areas without one may have `NA`.

- households:

  Vector, column name, or formula specifying the number of sampled
  households (clusters) of each area, for `family = "extbeta"` only
  (required there): whole numbers of at least 1. Areas without a direct
  estimate may have `NA`.

- zi_formula:

  One-sided formula for the logit of the structural-zero probability
  \\\pi_i\\ of `family = "zib"` (used by that family only). `NULL`
  (default) means `~ 1`, one probability for all areas; e.g. `~ urban`
  lets it depend on an area covariate. Its covariates must be complete
  in every row of `data`, including areas without a direct estimate.
  They are taken as measured without error, also when they appear in
  `var_x`.

- var_x:

  Optional variances of the errors of covariates measured with error,
  for instance the squared standard errors of covariates that are
  themselves survey estimates: a vector or list named by the covariates,
  each element a column name, one-sided formula or numeric vector (one
  value per row of `data`), e.g. `var_x = c(x1 = "var_x1")`. The
  covariates must enter `formula` as main effects, not transformed or in
  interactions, and must not be constant. A variance of 0 marks a value
  without error. See the section Covariates measured with error.

- me_model:

  Model of the true values of the covariates in `var_x`: `"structural"`
  (default) or `"functional"`; see the section Covariates measured with
  error.

- engine:

  Estimation engine:
  [`inla_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  or
  [`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md),
  or the strings `"inla"` (default) and `"jax"` for their default
  settings. See the Engines section.

- scale:

  Logical. If `TRUE` (default), the model is fitted to the response
  divided by its standard deviation (`family = "gaussian"` only; the
  sampling variances accordingly) and to the columns of the design
  matrix divided by theirs, and all results are returned in the units of
  the data, so they do not depend on those units (rupiah or millions of
  rupiah, a proportion or a percentage). `FALSE` fits the data as they
  are. See the section Units of the data.

- self_benchmark:

  Logical. If `TRUE`, the weighted aggregate of the area estimates is
  made to match the direct survey aggregate or `benchmark_target`; see
  `benchmark_method`.

- benchmark_weight:

  Optional vector, column name, or one-sided formula referencing the
  domain benchmarking weights in `data` (e.g. population sizes or
  shares). Defaults to equal weights.

- benchmark_target:

  Optional numeric scalar or named vector specifying fixed aggregate
  benchmark target(s). If `NULL` (default), calibrates to the weighted
  aggregate of the direct estimates. With `benchmark_group`, names are
  matched to the groups, and every group with sampled areas needs a
  target; without names, one value applies to every group and several
  follow the order in which the groups appear in `data`.

- benchmark_group:

  Optional vector, column name, or one-sided formula referencing the
  grouping / stratum column in `data` (e.g. province) for group-specific
  self-benchmarking.

- benchmark_method:

  How self-benchmarking is done when `self_benchmark = TRUE`:
  `"posterior"` (default) benchmarks every posterior draw of the area
  parameters (an additive shift for `"gaussian"`, a common shift on the
  logit scale for `"binomial"` and `"beta"`, a common ratio for
  `"poisson"`, `"nbinomial"` and `"gamma"`), so the constraint holds
  exactly for the posterior mean and the reported SD / credible
  intervals refer to the benchmarked estimator (Bayesian benchmarking,
  cf. Datta et al., 2011). `"wfq"` uses the augmented-covariate approach
  of Wang, Fuller and Qu (2008), which is exact only for the linear
  Gaussian EBLUP; for the HB models it holds only approximately
  (non-flat prior on the coefficients, integration over the
  hyperparameters) and not at all for non-Gaussian likelihoods. With
  INLA, posterior draws need the package sn (used by
  [`INLA::inla.posterior.sample()`](https://rdrr.io/pkg/INLA/man/posterior.sample.html));
  without it `"wfq"` is used with a warning.

- print_result:

  Logical. If `TRUE` (default), prints a summary of results.

## Value

An object of class `c("fastsae_hb_area", "fastsae_hb", "fastsae")`
containing:

- `df_hb`: Data frame with domain estimates, including `domain`, `time`
  (if specified), the direct estimate `y` on the scale of `hb` (a
  proportion for the binomial family, a rate per unit exposure for
  counts with `exposure`; the fitted numbers of cases or counts are in
  `cases` or `count`), predicted `hb`, linear predictor `linear_pred`,
  posterior standard deviation `sd`, `mse` (the posterior variance
  \\sd^2\\, named as in the EBLUP results; it is not a frequentist MSE),
  relative error `rse` (%), 95% credible interval (`ci_lower`,
  `ci_upper`), and `random_effect`. With `vardir`, also `vardir` and,
  for the beta and gamma families, the `precision` of each area the
  model was fitted with. For `family = "extbeta"`, also `trials`,
  `precision` (\\n_i - 1\\), `households`, the posterior means of
  \\\mu_i\\ (`mu`) and of the probabilities of a direct estimate of 0
  and 1 (`p0`, `p1`; `NA` in areas without a direct estimate). For
  `family = "zib"`, as for `"binomial"`, `trials`, `cases` and
  `estimated_total`, and the posterior means of the binomial probability
  `p`, of the structural-zero probability `pi` and of the probability
  that the area is a structural zero given the data, `prob_struct` (0
  where the direct estimate is above 0, `pi` where there is none);
  `linear_pred` is \\\mathrm{logit}(p_i)\\.

- `estcoef`: Data frame of estimated regression coefficients.

- `zi_estcoef`: For `family = "zib"`, the coefficients of `zi_formula`
  on the logit scale of \\\pi_i\\, in the layout of `estcoef` (also in
  `mcmc_diagnostics` as `zi_<term>`); `NULL` otherwise.

- `hyperpar`: Data frame of hyperparameter posterior estimates.

- `random_effect_var`: Posterior mean of the area random effect variance
  (see the Engines section on its accuracy when the variance is small).

- `random_effect_var_time`: Estimated temporal random effect variance
  (if temporal).

- `random_effect_var_st`: Posterior mean of the variance of the
  `"type1"` to `"type4"` space-time interaction (the inverse precision
  of its INLA term, \\\sigma^2\_{st}\\ of the JAX engine), `NULL`
  without one. With the JAX engine it is also reported for
  `"domain-specific"` and `"separable"`, which that engine fits as an
  interaction added to the main effects; with INLA these two have no
  separate interaction term.

- `phi`: Estimated spatial variance proportion (for BYM2) or spatial
  autocorrelation.

- `rho_time`: Estimated temporal autocorrelation parameter (for AR1).

- `lambda`: Posterior mean of the dependence parameter \\\lambda\\ of
  the Extended Beta model (`family = "extbeta"`), `NULL` otherwise.

- `measurement_error`: With `var_x`, a list with the `model`, the
  `covariates` measured with error and, for the structural model, the
  mean `mu_x` and variance `sigma2_x` of their true values; `NULL`
  otherwise. The coefficients of these covariates are in `estcoef` with
  the others.

- `goodness`: Model fit metrics (DIC, WAIC, Marginal Log-Likelihood).

- `family`: Response family used.

- `spatial`: Spatial model type used.

- `temporal`: Temporal model type used.

- `st_interaction`: Spatio-temporal interaction type used.

- `self_benchmark`: Logical indicating whether self-benchmarking was
  active.

- `benchmark_summary`: Summary table of benchmark calibration (if
  self-benchmarking).

- `scaling`: The scales of `scale = TRUE`: `y` (the standard deviation
  of the response, 1 for the other families) and `x` (one per column of
  the design matrix without the intercept); all 1 with `scale = FALSE`.

- `fit`: Fitted model object (`inla`, or the list returned by the Python
  backend for the JAX engine). With `scale = TRUE` the summaries,
  marginals and criteria of an `inla` object are in the units of the
  data as well, but `.args`, `mode`, `model.matrix` and `misc` (from
  which
  [`INLA::inla.posterior.sample()`](https://rdrr.io/pkg/INLA/man/posterior.sample.html)
  draws) are those of the scaled model.

- `engine`: Name of the estimation engine (`"inla"` or `"jax"`);
  `engine_spec` holds its settings
  ([`inla_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  or
  [`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  object).

- `draws`, `rhat_max`, `device`, `elapsed_seconds`: With the JAX engine,
  the posterior draws of the area parameters (rows of `df_hb` by draws),
  the largest split R-hat (`convergence` is `rhat_max < 1.05`), the JAX
  device and the sampling time.

- `call`: Matched function call.

## Engines

Both engines return the same structure, so `print`, `summary`,
[`benchmark_sae`](https://ridsonap.is-a.dev/fastsae/reference/benchmark_sae.md),
[`diagnose`](https://ridsonap.is-a.dev/fastsae/reference/diagnose.md)
and the other methods work with either. Feature support:

|  |  |  |
|----|----|----|
| **Feature** | **inla** | **jax** |
| Families | all but `"extbeta"` and `"zib"` | all eight |
| `spatial` | all | all |
| `temporal` | all | all but `"rw2"` |
| `st_interaction` | all | all |
| Self-benchmarking | posterior, wfq | posterior; wfq (gaussian) |
| Covariates measured with error (`var_x`) | yes | yes |
| Horseshoe prior, Student-t random effects | – | yes |

By default both engines use the same priors (see `prior_prec` of
[`inla_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
and `priors` of
[`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)),
so their estimates differ only by the INLA approximation and the Monte
Carlo error.

With the `"inla"` engine, Gaussian models and the Leroux and SAR effects
of any family are fitted in INLA's `"classic"` mode (Rue, Martino and
Chopin, 2009); the other models use INLA's default `"compact"` mode (van
Niekerk et al., 2023), which leaves the linear predictors out of the
latent field and is designed for data-rich models. Gaussian models with
a `"type1"` to `"type4"` interaction and three hyperparameters (a Besag
or iid area effect and a random walk or iid in time) also use a grid
over the hyperparameters (`int.strategy = "grid"`); with
`temporal = "ar1"` or a BYM, BYM2, Leroux or SAR area effect the grid
grows exponentially (13 minutes for 12 areas with AR(1)) and was not
validated, so INLA's default integration is kept. These choices rest on
comparisons with long Stan runs with the same model and priors
(Gaussian, binomial, Poisson, beta, gamma and negative binomial; iid,
Besag, BYM2 and Leroux effects, and a spatial lag model, which uses the
INLA latent model of `"sar"`; RW1 in time and the four Knorr-Held
interactions):

- Gaussian: compact overstated the posterior SDs by up to 18% when the
  area variance was small relative to `vardir`; classic matched Stan
  (means within 0.07 posterior SD, SDs within 0.91-1.03 times) at the
  same speed. With an interaction both modes overstated the SDs by
  6-13%; classic with the grid matched Stan (means within 0.04 SD, SDs
  within 2%) and took 5-8 times longer.

- Binomial, Poisson, beta and gamma with iid, Besag or BYM2 effects or
  an interaction: compact matched Stan (means within 0.16 SD, SDs within
  0.95-1.08 times), and classic was much slower for many areas (beta,
  2000 areas: 32 s against 1.3 s).

- Leroux and spatial lag: compact moved the Poisson posterior means by
  0.12-0.15 SD; classic was within 0.03 SD.

- Negative binomial: with one count per area the overdispersion and the
  area effect are only weakly identified, and both modes were off (means
  up to 0.64 SD); the model gives a warning.

`inla_engine(inla.mode = , control.inla = )` overrides these settings.
For Gaussian models with a small area variance, the classic summary of
that variance (`random_effect_var`) was biased downwards, while the area
estimates were accurate. The validation scripts are in the package
repository (`benchmarks/validation`).

## Covariates measured with error

A covariate that is itself an estimate, for instance from another
survey, is observed as \\w\_{dk} = x\_{dk} + \eta\_{dk}\\, where
\\x\_{dk}\\ is its true value and \\\eta\_{dk} \sim N(0, C\_{dk})\\ an
error with known variance \\C\_{dk}\\ (`var_x`), independent of the
sampling error of \\y_d\\, of the area effect and of the errors of the
other covariates. Used as if it were the true value, \\w\_{dk}\\ gets an
attenuated coefficient and every area is shrunk alike, however large its
\\C\_{dk}\\, and the predictor can be worse than the direct estimate
(Ybarra and Lohr, 2008). With `var_x` the true values replace the
observed ones in the linear predictor:

- `"structural"` (default): \\x\_{dk} \sim N(\mu_k, \sigma_k^2)\\
  independently, the structural model of Bell et al. (2019) with a
  common mean, with \\\mu_k \sim N(\bar w_k, (100 s_k)^2)\\ and a
  half-normal(\\s_k\\) prior on \\\sigma_k\\, where \\\bar w_k\\ and
  \\s_k\\ are the mean and SD of the observed values. The coefficient is
  that of the true covariate.

- `"functional"`: a flat prior on the true values (Arima, Datta and
  Liseo, 2015), the Bayesian counterpart of the model of Ybarra and
  Lohr. Integrating the true values out gives \\y_d \sim N(w_d'\beta,
  \psi_d + \sigma_u^2 + \beta' C_d \beta)\\, the regression on the
  observed values with a larger variance: the area estimates agree with
  the Ybarra-Lohr EBLUP (`emdi::fh(method = "me")`), but the coefficient
  keeps the attenuation that the moment estimator of Ybarra and Lohr
  removes.

The coefficients of these covariates get the prior of the other
coefficients (with INLA `control.fixed`, \\N(0, 1000)\\ by default for
the standardised data, see `scale`; `prior_beta` of
[`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)).
A variance of 0 marks a value without error. Rows of the same domain
with the same observed value and variance share one true value (an
estimate used in several periods); every other row has its own.

In a simulation with 60 areas (10 without a direct estimate) and 100
replicates per scenario (moderate and heavy errors, skewed true values,
and a mix of exact and very noisy covariates;
`benchmarks/validation/me_area_coverage.R`), the 95% intervals of the
structural model covered 94-97% of the true area means in every scenario
and its RMSE was the smallest, also against the Ybarra-Lohr EBLUP; the
naive model covered 88.7% of the areas with noisy covariates in the
mixed scenario (96.5% of those without error). For a true coefficient of
0.8, the structural estimates averaged 0.80-0.86 (their intervals
covered 85-97%), the naive and functional ones 0.36-0.67 and those of
Ybarra-Lohr 0.79-0.95.

With INLA, each covariate is a classical measurement error term
(`"mec"`; Muff et al., 2015) whose coefficient is a hyperparameter, and
the model is fitted in INLA's classic mode (compact moved the posterior
means of binomial models by up to 0.08 posterior SD against Stan,
classic 0.02). For the structural model, \\\mu_k\\ and \\\sigma_k\\ are
fixed at their posterior mode given the observed values, which \\y\\
hardly informs: against Stan, which integrates them out, the posterior
means of the areas were within 0.03 posterior SD and the SDs within
0.97-1.02 times with one such covariate (Gaussian and binomial models,
30-100 areas); with two, the means were within 0.11 SD and the posterior
SDs of the coefficients 0.87-0.98 times those of Stan. As two more
hyperparameters, \\\mu_k\\ and \\\sigma_k\\ moved the means by up to
0.22 SD. The JAX engine samples them.

## Units of the data

With `scale = TRUE`, the response of a Gaussian model is divided by
\\s_y\\, the standard deviation of the observed direct estimates (and
`vardir` by \\s_y^2\\), and column \\j\\ of the design matrix by
\\s_j\\, its standard deviation over the areas with a direct estimate; a
column with two values, such as a dummy, is divided by the difference
between them (1 for a 0/1 dummy; Gelman et al., 2008, also let binary
inputs differ by 1). The other families have no scale of the response to
remove: proportions and counts have no unit, and a unit of a gamma
response only moves the intercept. The covariates are not centred,
except by
[`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
when their mean is more than 10 standard deviations from 0 (such as
calendar years): its nearly flat prior on the intercept, unlike the flat
one of INLA, would otherwise shrink their coefficients. Everything is
returned in the units of the data.

Two things depend on the units otherwise:

- INLA starts the search for the mode at a log precision of 4 (a
  standard deviation of 0.14) for every random effect. With a response
  in rupiah it did not find the area variance: \\\sigma_u^2\\ came out
  near 0 and the 95% intervals covered none of the true means, in 30 of
  50 simulated data sets without a warning, while the same data in
  millions of rupiah gave the results of the EBLUP
  (`benchmarks/validation/units_scale.R` in the source repository).

- The default prior on the coefficients, \\N(0, 1000)\\. On the raw data
  it is informative for a covariate with a small standard deviation (a
  proportion) or a response in large units, and shrinks the coefficient
  towards 0. For the scaled data it is \\\beta_j \sim N(0, 1000\\ s_y^2
  / s_j^2)\\, the form of the default prior of 'rstanarm', which is much
  tighter (\\2.5^2\\ instead of 1000).

Priors that you set keep their meaning with `scale = TRUE`:
`prior_prec`, `prior_prec_time` and `control.family` of
[`inla_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
are priors on precisions in the unit of the response, and
`control.fixed` on the coefficients of the covariates as given; they are
converted for the scaled model. A prior that cannot be converted stops
with an error that points to `scale = FALSE`, as do the INLA arguments
`lincomb`, `selection` and (Gaussian) `control.mode`, which refer to the
model in the units of the data.

## References

1.  Rao, J. N. K., and Molina, I. (2015). *Small Area Estimation*. John
    Wiley & Sons.

2.  Besag, J., York, J., and Mollie, A. (1991). Bayesian image
    restoration, with two applications in spatial statistics. *Annals of
    the Institute of Statistical Mathematics*, 43(1), 1-20.

3.  Gelman, A., Jakulin, A., Pittau, M. G., and Su, Y.-S. (2008). A
    weakly informative default prior distribution for logistic and other
    regression models. *The Annals of Applied Statistics*, 2(4),
    1360-1383.
    [doi:10.1214/08-AOAS191](https://doi.org/10.1214/08-AOAS191)

4.  Janicki, R. (2020). Properties of the beta regression model for
    small area estimation of proportions and application to estimation
    of poverty rates. *Communications in Statistics - Theory and
    Methods*, 49(9), 2264-2284.

5.  Leroux, B. G., Lei, X., and Breslow, N. (2000). Estimation of
    disease rates in small areas: a new mixed model for spatial
    dependence. In *Statistical Models in Epidemiology, the Environment,
    and Clinical Trials*, 135-178. Springer.

6.  Petrucci, A., and Salvati, N. (2006). Small area estimation for
    spatial correlation in watershed erosion assessment. *Journal of
    Agricultural, Biological, and Environmental Statistics*, 11(2),
    169-182.

7.  Wang, J., Fuller, W. A., and Qu, Y. (2008). Small area estimation
    under a restriction. *Survey Methodology*, 34(1), 29-36.

8.  Chen, C., Wakefield, J., and Lumley, T. (2014). The use of sampling
    weights in Bayesian hierarchical models for small area estimation.
    *Spatial and Spatio-temporal Epidemiology*, 11, 33-43.

9.  Liu, B., Lahiri, P., and Kalton, G. (2014). Hierarchical Bayes
    modeling of survey-weighted small area proportions. *Survey
    Methodology*, 40(1), 1-13.

10. Franco, C., and Bell, W. R. (2015). Borrowing information over time
    in binomial/logit normal models for small area estimation.
    *Statistics in Transition new series*, 16(4), 563-584.

11. Riebler, A., Sørbye, S. H., Simpson, D., and Rue, H. (2016). An
    intuitive Bayesian spatial model for disease mapping that accounts
    for scaling. *Statistical Methods in Medical Research*, 25(4),
    1145-1165.

12. Marhuenda, Y., Molina, I., and Morales, D. (2013). Small area
    estimation with spatio-temporal Fay-Herriot models. *Computational
    Statistics & Data Analysis*, 58, 308-325.

13. De Nicolò, S., Fabrizi, E., and Gardini, A. (2024). Extended Beta
    models for poverty mapping. An application integrating survey and
    remote sensing data in Bangladesh. *The Annals of Applied
    Statistics*, 18(4), 3229-3252.
    [doi:10.1214/24-AOAS1934](https://doi.org/10.1214/24-AOAS1934)

14. Lambert, D. (1992). Zero-inflated Poisson regression, with an
    application to defects in manufacturing. *Technometrics*, 34(1),
    1-14. [doi:10.2307/1269547](https://doi.org/10.2307/1269547)

15. Hall, D. B. (2000). Zero-inflated Poisson and binomial regression
    with random effects: a case study. *Biometrics*, 56(4), 1030-1039.
    [doi:10.1111/j.0006-341X.2000.01030.x](https://doi.org/10.1111/j.0006-341X.2000.01030.x)

16. De Nicolò, S., and Gardini, A. (2024). The R Package tipsae: Tools
    for Mapping Proportions and Indicators on the Unit Interval.
    *Journal of Statistical Software*, 108(1), 1-36.

17. Phan, D., Pradhan, N., and Jankowiak, M. (2019). Composable effects
    for flexible and accelerated probabilistic programming in NumPyro.
    *arXiv:1912.11554*.

18. Piironen, J., and Vehtari, A. (2017). Sparsity information and
    regularization in the horseshoe and other shrinkage priors.
    *Electronic Journal of Statistics*, 11(2), 5018-5051.

19. Rue, H., Martino, S., and Chopin, N. (2009). Approximate Bayesian
    inference for latent Gaussian models by using integrated nested
    Laplace approximations. *Journal of the Royal Statistical Society:
    Series B*, 71(2), 319-392.

20. Knorr-Held, L. (2000). Bayesian modelling of inseparable space-time
    variation in disease risk. *Statistics in Medicine*, 19(17-18),
    2555-2567.

21. van Niekerk, J., Krainski, E., Rustand, D., and Rue, H. (2023). A
    new avenue for Bayesian inference with INLA. *Computational
    Statistics & Data Analysis*, 181, 107692.

22. Ybarra, L. M. R., and Lohr, S. L. (2008). Small area estimation when
    auxiliary information is measured with error. *Biometrika*, 95(4),
    919-931.

23. Arima, S., Datta, G. S., and Liseo, B. (2015). Bayesian estimators
    for small area models when auxiliary information is measured with
    error. *Scandinavian Journal of Statistics*, 42(2), 518-529.

24. Bell, W. R., Chung, H. C., Datta, G. S., and Franco, C. (2019).
    Measurement error in small area estimation: Functional versus
    structural versus naive models. *Survey Methodology*, 45(1), 61-80.

25. Muff, S., Riebler, A., Held, L., Rue, H., and Saner, P. (2015).
    Bayesian analysis of measurement error models using integrated
    nested Laplace approximations. *Journal of the Royal Statistical
    Society: Series C (Applied Statistics)*, 64(2), 231-252.

## Examples

``` r
# \donttest{
if (requireNamespace("INLA", quietly = TRUE)) {
  library(fastsae)

  # 1. Non-spatial Gaussian Fay-Herriot with INLA
  m_norm <- hb_area(
    y ~ x1 + x2 + x3,
    data = mys,
    vardir = "vardir",
    family = "gaussian"
  )

  # 2. Self-benchmarking Fay-Herriot with INLA (benchmarked posterior draws); the
  #    sample sizes n are used only for illustration (normally population shares)
  m_bench <- hb_area(
    y ~ x1 + x2 + x3,
    data = mys,
    vardir = "vardir",
    self_benchmark = TRUE,
    benchmark_weight = "n"
  )

  # 3. Spatial BYM2 Gaussian Fay-Herriot with INLA, faster approximation;
  #    the CAR model needs a neighbourhood graph (4 nearest centroids)
  W_knn <- create_weights(cbind(sim_area$x_coord, sim_area$y_coord), method = "knn", k = 4)
  m_bym2 <- hb_area(
    y ~ x1 + x2 + x3,
    data = mys,
    vardir = "vardir",
    family = "gaussian",
    spatial = "bym2",
    W = W_knn,
    engine = inla_engine(strategy = "simplified.laplace")
  )
}
#> 
#> ── Fast Small Area Estimation (fastsae) ────────────────────────────────────────
#> Call:
#> hb_area(formula = y ~ x1 + x2 + x3, data = mys, family = "gaussian", vardir =
#> "vardir")
#> 
#> ✔ Convergence: Yes (INLA mode status 0)
#> Model: HB-GAUSSIAN (Non-spatial)
#> Engine: inla
#> Random effect variance (sigma2_u): 2.880242 
#> 
#> Fixed Effects Coefficients:
#>                    beta   std.error      zvalue      pvalue    ci_lower
#> (Intercept)  3.1102e+00  7.9790e-01  3.8980e+00  9.7005e-05  1.5558e+00
#> x1          -1.9820e-03  1.0287e-02 -1.9267e-01  8.4721e-01 -2.2591e-02
#> x2           5.5684e-02  6.3472e-02  8.7729e-01  3.8033e-01 -6.8322e-02
#> x3           3.3466e-02  5.9921e-02  5.5850e-01  5.7650e-01 -8.5867e-02
#>             ci_upper
#> (Intercept)   4.7053
#> x1            0.0181
#> x2            0.1821
#> x3            0.1504
#> 
#> HB Estimates (First 6 domains):
#>   domain        y       hb linear_pred        sd       mse      rse ci_lower
#> 1      1 8.359527 7.607995    7.607995 0.7646623 0.5847085 10.05077 6.123731
#> 2      2 7.599650 6.779488    6.779488 0.8360757 0.6990226 12.33243 5.161139
#> 3      3 5.514137 5.183024    5.183024 0.8343291 0.6961050 16.09734 3.557387
#> 4      4 3.869326 4.201231    4.201231 0.7385880 0.5455122 17.58028 2.744944
#> 5      5 6.305063 6.322884    6.322884 0.9420926 0.8875385 14.89973 4.473107
#> 6      6 3.926807 4.048398    4.048398 0.5872564 0.3448701 14.50590 2.894949
#>   ci_upper random_effect    vardir
#> 1 9.121567    2.93883980 0.6618838
#> 2 8.439262    2.54237588 0.8374691
#> 3 6.830902    0.96062259 0.8822257
#> 4 5.642484   -1.31938391 0.6581716
#> 5 8.172647   -0.03980191 1.2788021
#> 6 5.198408   -0.82103367 0.3878004
#> ... and 36 more rows.
#> 
#> 
#> ── Fast Small Area Estimation (fastsae) ────────────────────────────────────────
#> Call:
#> hb_area(formula = y ~ x1 + x2 + x3, data = mys, vardir = "vardir",
#> self_benchmark = TRUE, benchmark_weight = "n")
#> 
#> ✔ Convergence: Yes (INLA mode status 0)
#> Model: HB-GAUSSIAN (Non-spatial)
#> Engine: inla
#> Self-Benchmarking: Active (benchmarked posterior draws)
#> Random effect variance (sigma2_u): 2.880241 
#> 
#> Fixed Effects Coefficients:
#>                    beta   std.error      zvalue      pvalue    ci_lower
#> (Intercept)  3.1102e+00  7.9790e-01  3.8980e+00  9.7005e-05  1.5558e+00
#> x1          -1.9820e-03  1.0287e-02 -1.9267e-01  8.4721e-01 -2.2591e-02
#> x2           5.5684e-02  6.3472e-02  8.7729e-01  3.8033e-01 -6.8322e-02
#> x3           3.3466e-02  5.9921e-02  5.5850e-01  5.7650e-01 -8.5867e-02
#>             ci_upper
#> (Intercept)   4.7053
#> x1            0.0181
#> x2            0.1821
#> x3            0.1504
#> 
#> HB Estimates (First 6 domains):
#>   domain        y       hb linear_pred        sd       mse      rse ci_lower
#> 1      1 8.359527 7.560944    7.607995 0.7997098 0.6395358 10.57685 5.952695
#> 2      2 7.599650 6.744995    6.779488 0.8574840 0.7352789 12.71289 5.075467
#> 3      3 5.514137 5.143152    5.183024 0.8595819 0.7388811 16.71314 3.488301
#> 4      4 3.869326 4.129797    4.201231 0.7694051 0.5919841 18.63058 2.648629
#> 5      5 6.305063 6.331832    6.322884 0.9210467 0.8483270 14.54629 4.475763
#> 6      6 3.926807 4.018785    4.048398 0.6820317 0.4651672 16.97109 2.718390
#>   ci_upper random_effect    vardir hb_unbenchmarked
#> 1 9.109230    2.93883985 0.6618838         7.607995
#> 2 8.372003    2.54237593 0.8374691         6.779488
#> 3 6.889777    0.96062262 0.8822257         5.183024
#> 4 5.627342   -1.31938393 0.6581716         4.201231
#> 5 8.100173   -0.03980191 1.2788021         6.322884
#> 6 5.353176   -0.82103368 0.3878004         4.048398
#> ... and 36 more rows.
#> 
#> 
#> ── Fast Small Area Estimation (fastsae) ────────────────────────────────────────
#> Call:
#> hb_area(formula = y ~ x1 + x2 + x3, data = mys, family = "gaussian", spatial =
#> "bym2", W = W_knn, vardir = "vardir", engine = inla_engine(strategy =
#> "simplified.laplace"))
#> 
#> ✔ Convergence: Yes (INLA mode status 0)
#> Model: HB-GAUSSIAN (BYM2)
#> Engine: inla
#> Random effect variance (sigma2_u): 3.01114 
#> Spatial autocorrelation (rho): 0.1574 
#> Spatial mixing fraction (phi): 0.1574 
#> 
#> Fixed Effects Coefficients:
#>                    beta   std.error      zvalue      pvalue    ci_lower
#> (Intercept)  3.08491442  0.79921200  3.85994507  0.00011341  1.52643922
#> x1          -0.00112255  0.01043112 -0.10761523  0.91430091 -0.02194841
#> x2           0.05042269  0.06429363  0.78425635  0.43288971 -0.07553231
#> x3           0.03819848  0.06062865  0.63004012  0.52866833 -0.08230718
#>             ci_upper
#> (Intercept)   4.6809
#> x1            0.0193
#> x2            0.1781
#> x3            0.1568
#> 
#> HB Estimates (First 6 domains):
#>   domain        y       hb linear_pred        sd       mse      rse ci_lower
#> 1      1 8.359527 7.579147    7.579147 0.7695982 0.5922813 10.15415 6.083924
#> 2      2 7.599650 6.777517    6.777517 0.8383888 0.7028958 12.37015 5.153504
#> 3      3 5.514137 5.158613    5.158613 0.8352473 0.6976380 16.19132 3.531732
#> 4      4 3.869326 4.201852    4.201852 0.7376364 0.5441074 17.55503 2.747455
#> 5      5 6.305063 6.286966    6.286966 0.9470599 0.8969224 15.06386 4.428510
#> 6      6 3.926807 4.070577    4.070577 0.5896742 0.3477156 14.48626 2.912409
#>   ci_upper random_effect    vardir
#> 1 9.101111    2.88871559 0.6618838
#> 2 8.440706    2.54128994 0.8374691
#> 3 6.808719    0.98878374 0.8822257
#> 4 5.641264   -1.27491600 0.6581716
#> 5 8.147258   -0.06686159 1.2788021
#> 6 5.225307   -0.75086088 0.3878004
#> ... and 36 more rows.
#> 

# 4. The same Fay-Herriot model by MCMC (NumPyro NUTS on JAX)
if (setup_numpyro_env(check_only = TRUE)) {
  m_jax <- hb_area(
    y ~ x1 + x2 + x3,
    data = mys,
    vardir = "vardir",
    engine = jax_engine(samples = 500, chains = 2)
  )

  # 5. Extended Beta model (JAX only): proportions with direct estimates of 0 and 1,
  #    effective sample sizes n_eff and sampled households m (simulated here)
  set.seed(1)
  m <- sample(4:12, 40, replace = TRUE)
  d_eb <- data.frame(x = rnorm(40), n_eff = 2 * m, m = m)
  mu <- plogis(-1 + 0.8 * d_eb$x)
  d_eb$y <- ifelse(runif(40) < (1 - mu)^m, 0, rbeta(40, mu * (2 * m - 1), (1 - mu) * (2 * m - 1)))
  m_eb <- hb_area(
    y ~ x,
    data = d_eb,
    family = "extbeta",
    trials = "n_eff",
    households = "m",
    engine = jax_engine(samples = 500, chains = 2)
  )

  # 6. Zero-inflated binomial (JAX only): many direct estimates of 0, some of them
  #    structural zeros whose probability depends on z (simulated here)
  set.seed(2)
  d_zi <- data.frame(x = rnorm(60), z = rbinom(60, 1, 0.5), n_eff = runif(60, 10, 60))
  struct <- rbinom(60, 1, plogis(-1.5 + 1.5 * d_zi$z))
  d_zi$y <- ifelse(struct == 1, 0, rbinom(60, round(d_zi$n_eff), plogis(-2.5 + 0.6 * d_zi$x)) /
    round(d_zi$n_eff))
  m_zi <- hb_area(
    y ~ x,
    data = d_zi,
    family = "zib",
    trials = "n_eff",
    zi_formula = ~z,
    engine = jax_engine(samples = 500, chains = 2)
  )
  m_zi$zi_estcoef
}
# }
```
