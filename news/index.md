# Changelog

## fastsae (development version)

### New models

- [`hb_ratio()`](https://ridsonap.is-a.dev/fastsae/reference/hb_ratio.md):
  estimates an indicator that is a subset of a parent indicator (extreme
  poverty within poverty, severe within all stunting) as a given parent
  estimate times a sub-proportion with a binomial
  [`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
  model, so the estimates never exceed the parent. Optional benchmarking
  on the logit scale of the sub-proportion (per posterior draw, per
  group) keeps that property, and `parent_se` adds the uncertainty of
  the parent. Returns the posterior draws for
  [`add_reliability_flags()`](https://ridsonap.is-a.dev/fastsae/reference/add_reliability_flags.md)-style
  summaries and the sub-proportion fit for
  [`diagnose()`](https://ridsonap.is-a.dev/fastsae/reference/diagnose.md).
  It takes `engine` as
  [`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
  does:
  [`inla_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  (default), where `n_draws` draws are sampled from the fit, or
  [`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md),
  where the MCMC draws of the sub-proportion are used as they are and
  the fit reports their convergence (R-hat, ESS, divergences, E-BFMI;
  `autoplot(type = "trace")`). On simulated data the two engines agreed
  within 0.25 posterior SD (`tests/testthat/test_hb_ratio_engine.R`).
- `hb_area(family = "extbeta")`: the Extended Beta model of De Nicolò,
  Fabrizi and Gardini (2024, *Annals of Applied Statistics*,
  <doi:10.1214/24-AOAS1934>), the `likelihood = "ExtBeta"` model of
  tipsae, for proportions whose direct estimates may be 0 or 1. Such
  estimates are treated as censored, with probabilities set by the mean,
  the number of sampled households (new argument `households`) and one
  dependence parameter `lambda` (reported in `fit$lambda` and printed).
  The Beta part takes its precision from the effective sample sizes in
  `trials` (`trials - 1`); `vardir` is not accepted. The area estimate
  is the expectation `(1 - p0 - p1) mu + p1` in sampled areas and `mu`
  elsewhere, as in the paper; `df_hb` also holds `mu`, `p0` and `p1`.
  Available with
  [`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  only: INLA has no such likelihood, and the support of `lambda` depends
  on the means of all sampled areas, so
  [`inla_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  stops with an error. The prior on `lambda` is uniform on its support,
  as in the paper; tipsae puts a truncated lognormal(0, 1) on the
  rescaled `lambda`. In a simulation the two priors gave the same area
  estimates (RMSE within 0.001, same 95% coverage) and neither estimated
  `lambda` better in every scenario
  (`benchmarks/validation/extbeta_lambda_prior.R`). With the tipsae
  prior, the posterior means agreed with tipsae within 0.006 (0.06
  posterior SD) and `lambda` within 0.001; with the uniform prior,
  within 0.008 (0.18 SD) (`benchmarks/validation/extbeta_tipsae.R`).
  Covariates measured with error (`var_x`) work with it as with the
  other families: on three simulated data sets of 150 areas with error
  variances of 30-80% of the covariate variance, the structural model
  gave coefficients of 0.69-0.85 (95% intervals covering the true 0.8)
  where the naive fit gave 0.42-0.52, and `lambda` was unchanged.
- `hb_area(family = "zib")`: a zero-inflated binomial model (Lambert,
  1992; Hall, 2000, *Biometrics*,
  <doi:10.1111/j.0006-341X.2000.01030.x>) for proportions with many
  direct estimates of 0, with
  [`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  only. An area is a structural zero with probability `pi`, otherwise
  its (effective, possibly non-integer) number of cases `y * trials` is
  binomial, extended to real values with the gamma function as INLA’s
  `"xbinomial"`. `logit(p)` takes the model formula and all the random
  effects; the new argument `zi_formula` (default `~ 1`) gives
  `logit(pi)`, with a Logistic(0, 1) prior on its intercept (uniform
  `pi`) and N(0, 2.5^2) on the other coefficients. The area estimate is
  `theta = (1 - s) p`, with the structural-zero indicator `s` drawn in
  each posterior draw from its distribution given the data
  (`pi / P(y = 0)` for an estimate of 0, 0 for a positive one, `pi` for
  unsampled areas). `df_hb` also holds `p`, `pi` and `prob_struct`; the
  coefficients of `zi_formula` are in `fit$zi_estcoef`, printed, and in
  the MCMC diagnostics as `zi_<term>`. Works with the spatial and
  temporal effects and posterior self-benchmarking (logit scale). INLA’s
  zero-inflated binomial likelihoods take whole numbers of cases and
  trials and a constant `pi` only, so
  [`inla_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  stops with an error. The linear predictor of `p` is bounded to \[-20,
  20\] instead of the \[-8, 8\] of the binomial and beta families, which
  held `p` at 0.03% or more: on simulated data with `logit(p)` near -9
  the bound kept every draw at -8 and let the intercept drift to about
  -40. Against the same model in Stan, on 5 simulated data sets of 80
  areas, the posterior means of `theta` agreed within 0.05 posterior SD,
  the posterior SDs within 2% and the coefficients of `logit(pi)` within
  0.02 (`benchmarks/validation/zib_stan.R`). With small samples the
  model tells structural and sampling zeros apart only weakly: on data
  without structural zeros it put the posterior mean of `pi` at
  0.04-0.19, lowered the zero areas by 3-20% and had up to 22% higher
  RMSE and coverage down to 0.79 against 0.91-0.97 for `"binomial"`
  (`benchmarks/validation/zib_sampling_zeros.R`); compare the two fits.

### New features

- `jax_engine(fixed_sd = )` holds random-effect standard deviations
  fixed instead of estimating them, as
  `inla_engine(prior_prec = list(initial = log(1 / sd^2), fixed = TRUE))`
  does with INLA. Names: `"area"`, `"area_iid"` (iid part of
  `spatial = "bym"`), `"time"`, `"st"` and `"subarea"`
  ([`hb_twofold()`](https://ridsonap.is-a.dev/fastsae/reference/hb_twofold.md));
  values on the scale of the linear predictor (the response for Gaussian
  models, the link scale otherwise). It works for every family,
  including `"extbeta"`, which has no INLA engine. A name the model does
  not have is ignored with a warning. The fixed SD is reported in
  `random_effect_var` and has no R-hat or ESS. On a simulated binomial
  model the area estimates agreed with INLA at the same fixed precision
  within 0.25 posterior SD (`tests/testthat/test_hb_area_engine.R`). A
  fixed SD is an assumption, not an estimate: a value below what the
  data support shrinks the estimates more and understates their
  uncertainty.

- `autoplot(type = "divergence")` shows where the divergent transitions
  of a
  [`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  fit are (Gabry et al., 2019): the draws of two parameters with the
  divergent ones in red. By default the area with the largest R-hat
  against the log of the first variance, the funnel of a hierarchical
  model; `pars` and `log` choose others. Fits keep which draws were
  divergent in `fit$divergent_draws` (iterations x chains, as
  `fit$trace`); before, only their number was returned. Applies to
  [`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md),
  [`hb_unit()`](https://ridsonap.is-a.dev/fastsae/reference/hb_unit.md)
  and
  [`hb_twofold()`](https://ridsonap.is-a.dev/fastsae/reference/hb_twofold.md).

- [`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  fits report the E-BFMI of each chain (Betancourt, 2016) in
  `fit$ebfmi`, computed as rstan and cmdstanr do.
  [`print()`](https://rdrr.io/r/base/print.html) and
  [`summary()`](https://rdrr.io/r/base/summary.html) show the smallest
  value, and a chain below 0.3 (the threshold of cmdstanr) gives a
  `fastsae_mcmc_warning`. `convergence` still depends on R-hat only.
  Applies to
  [`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md),
  [`hb_unit()`](https://ridsonap.is-a.dev/fastsae/reference/hb_unit.md)
  and
  [`hb_twofold()`](https://ridsonap.is-a.dev/fastsae/reference/hb_twofold.md);
  INLA fits have no E-BFMI. On the same models, the values agreed with
  those of CmdStan within Monte Carlo error for the fits that converged
  (`benchmarks/validation/ebfmi_stan.R`).

- [`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  gains `target_accept`, the target acceptance probability of the NUTS
  step-size adaptation (NumPyro’s `target_accept_prob`; default 0.85,
  the value that was fixed before). Raising it (e.g. to 0.95) removes
  divergent transitions from funnel-shaped posteriors, such as a
  time-effect variance estimated from three periods. Applies to
  [`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md),
  [`hb_unit()`](https://ridsonap.is-a.dev/fastsae/reference/hb_unit.md)
  and
  [`hb_twofold()`](https://ridsonap.is-a.dev/fastsae/reference/hb_twofold.md);
  fits store it in `fit$fit$target_accept_prob`.

- [`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
  reports the variance of a space-time interaction as
  `random_effect_var_st`, printed by
  [`print()`](https://rdrr.io/r/base/print.html) and
  [`summary()`](https://rdrr.io/r/base/summary.html), for both engines
  (`"type1"` to `"type4"`; NULL without an interaction). With the JAX
  engine, `sigma2_st` is now also in `hyperpar`, `mcmc_diagnostics` and
  `trace`, so its convergence can be checked; before, the interaction SD
  was sampled but never reported.

- [`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
  gains `var_x` and `me_model` for covariates measured with error, such
  as survey estimates with known sampling variances (Ybarra and Lohr,
  2008). The true values of these covariates replace the observed ones
  in the linear predictor: `me_model = "structural"` (default) gives
  them a normal distribution (Bell et al., 2019), so their coefficient
  is that of the true covariate; `"functional"` a flat prior (Arima,
  Datta and Liseo, 2015), whose area estimates agree with the
  Ybarra-Lohr EBLUP of `emdi::fh(method = "me")` but whose coefficient
  stays close to the naive one. A variance of 0 marks a value without
  error. Both engines; with INLA through its `mec` latent model (Muff et
  al., 2015) in classic mode, with the mean and variance of the true
  values of the structural model at their posterior mode given the
  observed values (against Stan, which integrates them out, the area
  means were within 0.03 posterior SD with one such covariate;
  `benchmarks/validation/me_area.R`). Fits report `measurement_error`.
  [`step_sae()`](https://ridsonap.is-a.dev/fastsae/reference/step_sae.md)
  keeps `var_x` to the covariates of each candidate model.

- [`effective_trials()`](https://ridsonap.is-a.dev/fastsae/reference/effective_trials.md):
  effective sample sizes $`n_d / \mathrm{deff}_d`$ for binomial models
  (`trials` of
  [`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
  and
  [`hb_twofold()`](https://ridsonap.is-a.dev/fastsae/reference/hb_twofold.md))
  from direct proportions, design variances and sample sizes. Design
  effects are pooled per group (the method validated in
  `benchmarks/validation/binomial_neff.R`) or taken per area where
  defined; areas with a direct proportion of 0 or 1, whose design effect
  is undefined, take a supplied fallback (such as the design effect of a
  related indicator) or the pooled one.

- [`add_reliability_flags()`](https://ridsonap.is-a.dev/fastsae/reference/add_reliability_flags.md)
  gains `classes` and `draws`: the class of each estimate (`est_class`)
  and the probability that the true value lies in it (`p_class`, from
  posterior or bootstrap draws, or a normal approximation). For rare
  characteristics the RSE of estimates near 0 is large even when their
  absolute error is small; a class with its probability can then be
  published instead of the point estimate.

### Documentation

- The site has an Indonesian version of the home page and of every
  article (`articles/id/`), with a glossary of the terms used; the
  language switcher opens the translation of the current page. The home
  page and README now describe the MCMC engine,
  [`hb_ratio()`](https://ridsonap.is-a.dev/fastsae/reference/hb_ratio.md),
  the tools around the models and the installation of INLA and of the
  Python side, and say that CRAN still has version 0.1.0.
- The vignettes now show every exported function and plot type:
  [`hb_ratio()`](https://ridsonap.is-a.dev/fastsae/reference/hb_ratio.md)
  with
  [`effective_trials()`](https://ridsonap.is-a.dev/fastsae/reference/effective_trials.md)
  and `add_reliability_flags(classes =, draws =)`, the E-BFMI,
  `type = "divergence"` and `target_accept` of
  [`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  fits (`hb-area-inla`); `transform = "log"` and `type = "ribbon"`
  (`getting-started`);
  [`sim_series_data()`](https://ridsonap.is-a.dev/fastsae/reference/sim_series_data.md),
  `random_effect_var_st` and the `"scatter"`/`"mse"` plots of several
  fits (`spatial-temporal`); the PIT and CPO plots of
  [`diagnose()`](https://ridsonap.is-a.dev/fastsae/reference/diagnose.md)
  (`model-diagnostics`). The examples of
  [`autoplot.fastsae()`](https://ridsonap.is-a.dev/fastsae/reference/autoplot.fastsae.md)
  include the MCMC convergence plots.

### Dependencies

- `fastsae` now requires R 4.5.0 or later, the oldest version tested on
  CI (previously R 4.1.0, which was never tested).

### Bug fixes

- [`setup_numpyro_env()`](https://ridsonap.is-a.dev/fastsae/reference/setup_numpyro_env.md)
  failed on several common setups; it now:

  - builds the virtualenv on a Python 3.10 to 3.13
    (`reticulate::virtualenv_starter(">=3.10,<3.14")`) and the conda
    environment on Python 3.12, since the pinned `jaxlib` has no build
    for other versions (reticulate picked the newest Python, e.g. 3.14,
    and pip found no `jaxlib==0.5.0`). Without such a Python it stops
    and suggests `reticulate::install_python(version = "3.12")`;
  - stops, with the command to remove it, when an existing environment
    of the same name runs an unsupported Python, instead of reusing it
    (reticulate skips creating an environment that exists);
  - chooses CUDA with `device = "auto"` only on Linux, and stops for
    `device = "cuda"` elsewhere (JAX has CUDA builds for Linux only; on
    Windows, a GPU used to select an install that cannot work, and now a
    message says the CPU is used and points to WSL2);
  - installs `jax`/`jaxlib` 0.4.34 on the CPU of an Intel Mac, which
    `jaxlib` 0.5.0 has no build for;
  - names the Python version and platform when pip fails, and warns
    (asking for a restart of R) instead of failing when Python was
    already initialised in the session with another interpreter. It
    needs `reticulate` 1.31 or later.

- [`eblup_sfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_sfh.md):
  when the (RE)ML iterations end at a zero random effect variance, the
  spatial correlation is unidentified there, and the fit used to stop at
  whatever `rho` it had reached (often the bound -0.999) although a
  positive variance at another `rho` gave a larger likelihood. The fit
  now checks the variance score at zero over a grid of `rho` and
  restarts from the most promising one, keeping the restart when it
  converges to a larger likelihood. The result previously depended on
  rounding, and could differ between platforms.

- [`eblup_stfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_stfh.md):
  the same problem for a spatial (`sigma21`) or temporal (`sigma22`,
  model `"ST"`) variance estimated at 0 by the constrained fallback: its
  autocorrelation stayed where it was, although a positive variance at
  another autocorrelation could have a larger REML likelihood. The same
  grid check and restart are applied, also in the bootstrap replicates.

- [`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
  and
  [`hb_twofold()`](https://ridsonap.is-a.dev/fastsae/reference/hb_twofold.md):
  the direct estimate `y` of `df_hb` is now on the scale of `hb`. For
  the binomial family it held the numbers of cases while `hb` is a
  proportion, and for counts with `exposure` the counts while `hb` is a
  rate, so [`residuals()`](https://rdrr.io/r/stats/residuals.html),
  [`diagnose()`](https://ridsonap.is-a.dev/fastsae/reference/diagnose.md)
  (residuals, bias regression), the calibration plots of
  [`autoplot()`](https://ggplot2.tidyverse.org/reference/autoplot.html),
  [`map_sae()`](https://ridsonap.is-a.dev/fastsae/reference/map_sae.md)
  and
  [`export_sae()`](https://ridsonap.is-a.dev/fastsae/reference/export_sae.md)
  compared different scales (e.g. 7 cases against a proportion of 0.18).
  The fitted numbers of cases and counts are kept in the new columns
  `cases` and `count`.

- [`diagnose()`](https://ridsonap.is-a.dev/fastsae/reference/diagnose.md):
  the PIT check of Bayesian fits with a count likelihood (binomial,
  Poisson, negative binomial) rejected correct models. It tested INLA’s
  `cpo$pit`, which for a count is $`P(Y_d \le y_d \mid y_{-d})`$ and is
  not uniform even under the true model, against the uniform (KS
  rejection in 20 of 20 replicates of a correct binomial model and 19 of
  20 of a Poisson one). The PIT of a count is now randomized (Czado,
  Gneiting and Held, 2009). Moreover, INLA’s CPO of count likelihoods
  can be far from the leave-one-out predictive when the hyperparameters
  are integrated over (0.03 against 0.71 by refitting, no failure
  flagged; randomized, it still rejected 45% and 90% of the replicates),
  so binomial and Poisson
  [`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
  fits with independent area effects now use the mixed predictive of
  Marshall and Spiegelhalter (2003) from posterior draws
  (`pit_method = "auto"`; no rejection in the replicates, central 90%
  share 0.90 on average); other count fits use INLA’s CPO with a warning
  (`benchmarks/validation/pit_discrete.R`).

- [`diagnose()`](https://ridsonap.is-a.dev/fastsae/reference/diagnose.md)
  gains `pit_method`, `n_draws` and `seed`, and `pit_test` gains
  `method`, `randomized`, `central90` (share of PIT values in the
  central 90% band), its expected range `central90_range` and `n`;
  [`print()`](https://rdrr.io/r/base/print.html) reports the central 90%
  share.

## fastsae 1.0.0

fastsae 1.0.0 adds hierarchical Bayes (HB) models, the two-fold sub-area
model and post-estimation tools to the frequentist EBLUP functions of
0.1.0, and corrects several estimators of 0.1.0. The changes below are
relative to fastsae 0.1.0 on CRAN.

### Breaking changes for users of 0.1.0

- All EBLUP functions choose the MSE with `mse_type`, which includes
  `"none"` (no MSE; `mse` and `rse` are `NA`):
  [`eblup_fh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_fh.md)
  (`"analytical"`, `"none"`),
  [`eblup_sfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_sfh.md)
  (`"analytical"`, `"pbmse"`, `"npbmse"`, `"none"`),
  [`eblup_stfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_stfh.md)
  and
  [`eblup_twofold()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_twofold.md)
  (`"analytical"`, `"bootstrap"`, `"none"`) and
  [`eblup_bhf()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_bhf.md)
  (`"bootstrap"`, `"none"`). The chosen value is returned in `mse_type`.
  - `eblup_sfh(mse_method = )` and `compute_mse =` of
    [`eblup_stfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_stfh.md)
    and
    [`eblup_bhf()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_bhf.md)
    are deprecated and still work with a warning (`compute_mse = FALSE`
    is `mse_type = "none"`).
  - The MSE is now computed by default:
    [`eblup_stfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_stfh.md)
    gives the analytical MSE and
    [`eblup_bhf()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_bhf.md)
    the bootstrap MSE (both gave none before). Use `mse_type = "none"`
    for the previous output.
  - New arguments were inserted before existing ones (`transform` and
    `mse_type` in
    [`eblup_fh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_fh.md),
    `mse_type` in
    [`eblup_sfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_sfh.md)),
    so calls that pass the later arguments by position change meaning;
    calls by name are unaffected.
- [`eblup_bhf()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_bhf.md):
  `fit$lme` (the `lmerMod` object) is replaced by `fit$residuals`
  (unit-level conditional residuals, used by
  [`residuals()`](https://rdrr.io/r/stats/residuals.html)), since the
  model is now fitted in C++ (see below); the standard errors in
  `estcoef` are $`(X'\hat V^{-1}X)^{-1}`$ as in ‘lme4’.
- `goodness` of
  [`eblup_fh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_fh.md),
  [`eblup_sfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_sfh.md)
  and
  [`eblup_stfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_stfh.md)
  follows one convention: `loglikelihood` is the full Gaussian
  log-likelihood at the estimates, and `AIC`/`BIC` are computed from it
  for ML and REML fits, as in ‘sae’ and Marhuenda, Morales and Pardo
  (2014). In
  [`eblup_stfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_stfh.md)
  the element `loglike` is renamed `loglikelihood`.
- Convergence problems are reported as a warning that can be caught.
  Before,
  [`eblup_fh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_fh.md),
  [`eblup_sfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_sfh.md)
  and
  [`eblup_stfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_stfh.md)
  only printed a message and
  [`eblup_bhf()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_bhf.md)
  said nothing.
- Inputs are checked before fitting, so some calls that ran before now
  stop with a clear message: `vardir` must be finite and positive in
  every sampled area; linearly dependent covariates stop the fit and
  name the aliased column (the compiled code used an approximate
  solution of a singular system); there must be more sampled areas than
  coefficients (all MSEs were `NA`); `W` of
  [`eblup_sfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_sfh.md)
  and
  [`eblup_stfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_stfh.md)
  must be non-negative (a zero row or rows that do not sum to 1 give a
  warning, since the SAR model with `rho` in (-1, 1) assumes a
  row-standardised `W`, as ‘sae’ requires); a missing population mean in
  [`eblup_bhf()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_bhf.md)
  names the domain. Duplicated `domain` values give a warning.
- A fixed `seed` of
  [`eblup_sfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_sfh.md),
  [`eblup_stfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_stfh.md)
  and
  [`eblup_bhf()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_bhf.md)
  no longer changes the random number stream of the session; the
  bootstrap MSEs are unchanged.
- `mys_proxmat` is now the row-standardised 4-nearest-neighbour graph of
  the 42 areas (symmetric, 4 to 8 neighbours per area, built by
  `data-raw/mys_proxmat.R`). It was a dense distance-decay matrix with
  almost equal weights, which a CAR model reads as a complete graph, and
  its documentation wrongly said it was based on contiguous boundaries.
  Results that use `mys_proxmat` change.
- Several estimators of 0.1.0 were corrected, which changes their
  results (see “Changes to the models of 0.1.0”); the most visible are
  the spatio-temporal model on unsorted panels such as `mys_panel`, its
  analytical and bootstrap MSE, and the spatial model with unsampled
  domains.

### New models

#### Hierarchical Bayes models

- [`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md):
  area-level HB models with Gaussian, beta, binomial, Poisson, negative
  binomial and gamma likelihoods; iid, Besag (ICAR), BYM, BYM2, Leroux
  (`"leroux"`/`"generic1"`), SAR (`"sar"`, the Bayesian counterpart of
  [`eblup_sfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_sfh.md))
  and spatial lag (`"slm"`) area effects; RW1, RW2, AR(1) and iid time
  effects; and the four space-time interactions of Knorr-Held (2000),
  area-specific trends and separable fields. Areas without a direct
  estimate are predicted. With `vardir`, the dispersion of each area
  follows from its sampling variance:
  - beta: the precision $`\phi_d = \hat\mu_d(1 - \hat\mu_d)/V_d - 1`$ at
    the posterior mean of a first fit (two stages). At the direct
    estimate, the model variance was
    $`V_d \mu_d(1 - \mu_d)/(y_d(1 - y_d))`$, not $`V_d`$, and the 95%
    intervals covered 81-84% of true proportions near 0.08, against
    90-94% (`benchmarks/validation/beta_vardir_phi.R`);
  - negative binomial: the size $`n = \hat\mu^2/(V - \hat\mu)`$ at the
    posterior mean of a first fit (a near-Poisson size when
    $`V \le \hat\mu`$); the 95% intervals covered 90-95%
    (`benchmarks/validation/dispersion_vardir.R`, `nb_size_prior.R`);
  - gamma: the shape $`y^2/V`$ of each area.

  Without `vardir`, the gamma, negative binomial and Gaussian
  dispersions are only weakly identified with one observation per area,
  and
  [`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
  warns. `inla_engine(link = )` sets the link (`"probit"`, `"cloglog"`
  and `"loglog"` for binomial and beta).
- [`hb_unit()`](https://ridsonap.is-a.dev/fastsae/reference/hb_unit.md):
  unit-level HB models (Gaussian, Bernoulli or Poisson units; iid, Besag
  or BYM2 domain effects), with finite population means when
  `popsize_var` is given: the non-sampled part is predicted at the
  non-sampled covariate mean
  $`\bar x_{d,r} = (N_d \bar X_d - n_d \bar x_{d,s})/(N_d - n_d)`$, and
  its posterior SD includes $`\sigma_e^2/(N_d - n_d)`$. For binomial and
  Poisson units the domain means are approximate (the non-sampled part
  is predicted at the mean covariates; -8% and -16% bias in a
  simulation) and
  [`hb_unit()`](https://ridsonap.is-a.dev/fastsae/reference/hb_unit.md)
  warns; unbiased estimation needs unit-level population covariates
  (Molina and Rao, 2010). The responses are checked (0/1 for binomial,
  non-negative integers for Poisson).
- [`hb_twofold()`](https://ridsonap.is-a.dev/fastsae/reference/hb_twofold.md):
  the two-fold sub-area model with an iid, Besag or BYM2 area effect and
  an iid sub-area effect (Gaussian, binomial, Poisson), with weighted
  area aggregates in `df_area` (Gaussian: exact INLA linear
  combinations; binomial and Poisson: draws from the Gaussian
  approximation of the latent field at INLA’s configurations,
  `inla_engine(draws = 2000)` by default). Missing or negative weights
  give a warning.
- Binomial models of
  [`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
  and
  [`hb_twofold()`](https://ridsonap.is-a.dev/fastsae/reference/hb_twofold.md)
  take survey-weighted proportions with effective sample sizes
  $`n^* = n/\mathrm{deff}`$ in `trials` (the binomial/logit-normal model
  of Chen, Wakefield and Lumley, 2014, and Franco and Bell, 2015):
  proportions become the effective numbers of cases $`n^* \hat p`$,
  which are not rounded, and direct estimates of 0 stay sampling zeros.
  Non-integer cases or trials use INLA’s `"xbinomial"` likelihood (equal
  to the binomial one on whole numbers, which keep `"binomial"`);
  [`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  accepts them too. A response outside $`[0, n]`$ is an error.
- Estimation engines:
  [`inla_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  (default) and
  [`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  hold all settings of an engine, so the model functions only describe
  the model; `engine = "inla"` or `"jax"` take the defaults.
  `inla_engine(strategy, link, scale_model, prior_*, draws, seed, ...)`
  passes `...` to
  [`INLA::inla()`](https://rdrr.io/pkg/INLA/man/inla.html) and merges
  `control.*` lists with the package defaults.
  [`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  fits the same models by NumPyro NUTS on JAX (CPU, NVIDIA GPU, or the
  Apple GPU with `device = "metal"`) through ‘reticulate’, with
  `prior_beta = "horseshoe"` and `robust = TRUE` (Student-t random
  effects) as options. MCMC fits report the rank-normalized split R-hat
  and bulk/tail ESS of every parameter (Vehtari et al., 2021; identical
  to ‘posterior’), divergences and tree-depth hits, warn for R-hat \>=
  1.05, ESS below 100 per chain and divergent transitions, and
  `autoplot(type = "trace")` / `"rank"` plot the chains. The engine
  settings are returned in `engine_spec`.
- [`setup_numpyro_env()`](https://ridsonap.is-a.dev/fastsae/reference/setup_numpyro_env.md)
  installs the Python side, and `setup_numpyro_env(check_only = TRUE)`
  checks it without installing or searching the system for Python (about
  one second).

#### Default priors and INLA settings of the HB models

- The random-effect standard deviations get a half-normal prior with the
  scale of the response, sd(y), for Gaussian models and half-normal(1)
  on the link scale otherwise, instead of INLA’s PC prior
  $`P(\sigma > 1) = 0.01`$, which depends on the unit of the response
  (on `mys` with the response in tenths it moved the estimates by up to
  4.1 posterior SD). In simulations the 95% intervals covered 93-97%
  with the half-normal prior (EBLUP: 93-96%) and 85-95% with PC priors
  scaled to sd(y) (`benchmarks/validation/default_sd_prior*.R`).
- The Gaussian residual SD without `vardir` gets the half-normal(sd y)
  prior (INLA’s default put it near zero, with 0-4% coverage); the
  negative binomial size and the gamma precision a half-normal(10) prior
  (INLA’s defaults put them at 110-180 and 76-84 whatever the truth);
  the beta precision without `vardir` or `trials` INLA’s log-gamma(1,
  0.1); Leroux’s $`\lambda`$ and the SAR/SLM $`\rho`$ a uniform prior.
  `jax_engine(priors = "inla")`, the default, uses the same priors, so
  the two engines agree within Monte Carlo error and the INLA
  approximation; `priors = "weakly_informative"` keeps the earlier
  NumPyro priors.
- Gaussian models, and the Leroux and SLM effects for any family, are
  fitted in INLA’s `"classic"` mode, the other models in its `"compact"`
  mode; Gaussian models with a type I-IV interaction and three
  hyperparameters integrate over a grid. In comparisons with exact
  posteriors and long Stan runs (`benchmarks/validation`), the compact
  mode overstated the posterior SDs of Gaussian models by up to 18%,
  while the classic mode was within 0.07 posterior SD (means) and
  0.91-1.03 times (SDs); for the other families both modes matched Stan
  and compact was much faster.
  `inla_engine(inla.mode = , control.inla = )` overrides this.
- Space-time interactions with a random walk in time carry all the
  constraints of Knorr-Held (2000), so domains without direct estimates
  are identified; the `"separable"` field with a random walk and the
  `"domain-specific"` RW2 stop with an error.
- CAR models (`"besag"`, `"bym"`, `"bym2"`, `"leroux"`) use only the
  pattern `W > 0`; a dense `W` such as distance-decay weights gives a
  warning.
- Variance components are reported as posterior means of the variance,
  $`E[1/\tau \mid y]`$.
- Posterior draws of the INLA engine are reproducible:
  `inla_engine(seed = 1L)` is the default and the seed is also set on
  the R side; the session’s random number stream is restored.
- The new vignette “Default Priors of the Hierarchical Bayes Models”
  documents the priors of both engines and the simulations behind them.

#### Frequentist models and options

- [`eblup_twofold()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_twofold.md):
  the two-fold sub-area model of Torabi and Rao (2014) by REML or ML,
  with the analytical MSE $`g_1 + g_2 + 2g_3`$ (minus the ML bias term)
  or a parametric bootstrap, and the area means
  $`\theta_i = \sum_j w_{ij}\theta_{ij}`$ in `df_area` with an MSE that
  includes the covariances of the sub-area errors (`weight`,
  `compute_area`). With one sub-area per area, Fisher scoring uses the
  pseudo-inverse of the singular information; a negative second-order
  MSE is set to `NA` with a warning.
- `eblup_fh(transform = "log")`: Fay-Herriot model on the log scale,
  back-transformed with the conditional-mean correction
  $`\exp(\tilde\mu + g_1/2)`$ and a delta-method MSE (not the full
  Slud-Maiti second-order correction); unsampled domains get
  $`\exp(x'\hat\beta + \hat\sigma^2_u/2)`$.
- Self-benchmarking (`self_benchmark`, `benchmark_weight`,
  `benchmark_target`, `benchmark_group`) in the EBLUP functions
  (augmented model of Wang, Fuller and Qu, 2008) and in
  [`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
  (every posterior draw is benchmarked by default,
  `benchmark_method = "posterior"`, so the constraint is exact and the
  intervals refer to the benchmarked estimator; `"wfq"` uses the
  augmented model). With `transform = "log"`,
  [`eblup_fh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_fh.md)
  ratio-benchmarks on the original scale.

### New post-estimation tools and utilities

- [`benchmark_sae()`](https://ridsonap.is-a.dev/fastsae/reference/benchmark_sae.md):
  ratio, difference, MSE-weighted (“optimal”) and logit benchmarking to
  one or two levels of targets (Datta et al., 2011; Bell, Datta and
  Ghosh, 2013; two-stage benchmarking in the spirit of Ghosh and
  Steorts, 2013). The optimal adjustment is proportional to
  $`w_i\,\mathrm{MSE}_i`$ and uses the full MSE matrix of FH, SFH, STFH
  and area-level HB fits; `mse_benchmarked` is a first-order MSE of the
  benchmarked estimates. Missing or non-finite targets and missing
  weights stop with an error.
- [`diagnose()`](https://ridsonap.is-a.dev/fastsae/reference/diagnose.md):
  the goodness-of-fit statistic of Brown et al. (2001) with an
  upper-tail $`\chi^2`$ decision (as
  [`emdi::compare.fh`](https://rdrr.io/pkg/emdi/man/compare.html)), a
  descriptive bias regression, standardised residuals
  $`(y - \hat\theta)/\sqrt{vardir - MSE}`$, Moran’s I of the residuals,
  DIC, WAIC and CPO/PIT for HB fits, and simulation metrics when the
  truth is known.
- [`compare_sae()`](https://ridsonap.is-a.dev/fastsae/reference/compare_sae.md):
  agreement of two models by the mean difference and 95% limits of
  agreement (Bland and Altman, 1986), Lin’s (1989) concordance
  correlation, differences relative to the RMSE, rank changes and the
  overlap of the highest and lowest domains (`top`). Pearson’s
  correlation is not reported, since it measures association, not
  agreement. Between an HB and an EBLUP fit it reports which has the
  lower reported uncertainty and notes that a posterior variance and an
  MSE are not the same quantity. `autoplot(type = "difference")` is a
  Bland-Altman plot.
- [`step_sae()`](https://ridsonap.is-a.dev/fastsae/reference/step_sae.md):
  stepwise covariate selection for every model, refitting with the same
  settings: AIC, BIC (default) or KIC from the full log-likelihood for
  EBLUP models (Marhuenda, Morales and Pardo, 2014; models with a
  `method` are searched by ML and refitted with the original method; on
  `mys` the path equals `emdi::step()`), and LCPO, WAIC or DIC for HB
  models (`benchmarks/validation/step_sae.R`).
- [`add_reliability_flags()`](https://ridsonap.is-a.dev/fastsae/reference/add_reliability_flags.md),
  [`export_sae()`](https://ridsonap.is-a.dev/fastsae/reference/export_sae.md),
  [`map_sae()`](https://ridsonap.is-a.dev/fastsae/reference/map_sae.md):
  reliability tiers by RSE (default cut-offs of BPS-Statistics
  Indonesia: RSE \<= 25% reliable, 25-50% use with caution, \> 50%
  unreliable), export of estimates and model summaries to Excel or CSV,
  and choropleth maps of estimates, RSE, reliability, differences and
  benchmarking (any `sf` geometry column).
- [`create_weights()`](https://ridsonap.is-a.dev/fastsae/reference/create_weights.md)
  builds spatial weights (queen, rook, k-nearest neighbours, distance
  bands, inverse distance) from `sf` objects, coordinates or neighbour
  lists, computing distances in blocks of rows (peak memory at 10,000
  domains about the size of the returned matrix);
  [`spatial_test()`](https://ridsonap.is-a.dev/fastsae/reference/spatial_test.md)
  gives Moran’s I, LM-error and LM-lag tests (as ‘spdep’) and a
  recommendation from a single test at level `alpha` (likelihood ratio
  test of FH against spatial FH, both fitted by ML, when `vardir` is
  given);
  [`gvf_smooth()`](https://ridsonap.is-a.dev/fastsae/reference/gvf_smooth.md)
  smooths sampling variances by a generalized variance function.
- [`sim_area_data()`](https://ridsonap.is-a.dev/fastsae/reference/sim_area_data.md)
  and
  [`sim_series_data()`](https://ridsonap.is-a.dev/fastsae/reference/sim_series_data.md)
  simulate area-level and panel data for all six families with spatial
  (and AR(1)) effects, returning the spatial weights; the random number
  stream of the session is restored after `seed`. New datasets
  `sim_area` and `sim_panel`.
- [`eblup_bhf()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_bhf.md)
  returns `goodness` (full log-likelihood, AIC and BIC); with
  `method = "ML"` they equal those of `lme4::lmer(REML = FALSE)`.
- [`print()`](https://rdrr.io/r/base/print.html)/[`summary()`](https://rdrr.io/r/base/summary.html)
  show the estimation method and engine, and
  [`autoplot()`](https://ggplot2.tidyverse.org/reference/autoplot.html)
  labels panel and sub-area rows uniquely.

### Changes to the models of 0.1.0

#### `eblup_stfh()`

- The panel is sorted internally into the domain-major order the model
  requires and results are returned in the caller’s row order. Before,
  unsorted input was silently mis-specified, including the time-major
  `mys_panel` of the examples (where
  [`sae::eblupSTFH()`](https://rdrr.io/pkg/sae/man/eblupSTFH.html),
  which assumes domain-major data, gives the same wrong fit).
- Unsampled domains and missing periods: cells whose response is `NA`
  stay in the data and are predicted. The model is defined on the full
  domain x time grid, the variance components are estimated by REML from
  the sampled cells, and every cell gets the best linear unbiased
  predictor given the sampled data (Saei and Chambers, 2005; Benedetti
  et al., 2024), with the analytical MSE $`g_1 + g_2 + g_3`$ for the
  predicted cells and a parametric bootstrap that covers every cell.
  `df_eblup` gains a `sampled` column; `W` must include the unsampled
  domains. Results on complete panels are unchanged.
- Analytical MSE: $`g_3`$ used the wrong matrix orientation (wrong
  whenever `vardir` is heterogeneous); it now uses the exact derivative
  of the EBLUP and the REML information at the final estimates, and the
  second-derivative term $`g_4`$ is included:
  `mse = g1 + g2 + 2 g3 - g4` (relative bias -1.7% in a simulation;
  +2.4% without $`g_4`$).
- Bootstrap MSE: the variance components are re-estimated in every
  replicate (they were held fixed, so $`g_3`$ was missed), the SAR
  effects are generated with the lower Cholesky factor, and
  non-converged replicates are replaced.
- When the classical Fisher scoring fails or converges to a negative
  variance, the fit switches to constrained REML (convergence in a
  simulation went from 63% to 99%; interior fits are identical to
  [`sae::eblupSTFH()`](https://rdrr.io/pkg/sae/man/eblupSTFH.html));
  `convergence = FALSE` is reported when the fit ends at invalid
  variance components. Correlations on the boundary are treated as fixed
  in the MSE.
- The model is fitted by REML only, as in Marhuenda, Molina and Morales
  (2013); `tvalue` is a z-statistic.

#### `eblup_sfh()`

- With unsampled domains, the SAR process is defined on all domains of
  `W`, so the sampled domains are fitted with the marginal covariance
  (before: the SAR built from `W[s, s]`), consistent with the kriging of
  the unsampled domains and with the bootstrap. Their analytical MSE
  includes $`g_3`$ (exact derivative of the kriging predictor) and the
  second-order bias of the plug-in $`g_1`$ (relative bias -3.8%, was
  -7.5%).
- When the classical Fisher scoring fails or ends with
  $`\hat\sigma^2 < 0`$, the (RE)ML likelihood is maximised under the
  constraints, also inside the bootstrap. A boundary
  $`\hat\rho = 0.999`$ is no longer mapped to 1, and $`-0.999`$ is
  reported as $`-1`$ only when $`I + W`$ is non-singular.
- A correlation on the boundary ($`|\hat\rho| \ge 0.999`$) is treated as
  fixed in the analytical MSE, where the Prasad-Rao expansion is not
  valid; for ML fits, $`g_3`$ and the bias term use the ML information
  (the REML information made the MSE explode for
  $`\hat\sigma^2 \approx 0`$ and $`\hat\rho \approx 1`$). These are the
  only cases where the MSE differs from
  [`sae::mseSFH()`](https://rdrr.io/pkg/sae/man/mseSFH.html).
- Bootstrap replicates are no longer rejected when estimates exceed
  `1e6`, and `npbmse` no longer fails when $`\hat\sigma^2_u = 0`$.

#### `eblup_fh()` and `eblup_sfh()`

- A random effect variance estimated as 0 (truncated, as in ‘sae’) is
  reported with a message: the EBLUPs are then synthetic estimates and
  the MSE estimates can understate their error (Li and Lahiri, 2010).

#### `eblup_bhf()`

- The REML/ML fit and the bootstrap MSE run in C++, with the likelihood
  profiled to $`\gamma = \sigma_u^2/\sigma_e^2 \ge 0`$ and evaluated
  from within-domain cross-products, so $`\sigma_u^2 = 0`$ is handled
  exactly. Estimates agree with ‘lme4’ and ‘sae’ up to their optimiser
  tolerance; the bootstrap uses the same random draws as before,
  `n_threads` runs replicates in parallel (results do not depend on it),
  and it uses the same population means (`popnmean_xpop`) as the
  estimate. Rank-deficient designs give an explicit error.

### Performance

- [`eblup_sfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_sfh.md)
  (fit, analytical MSE, kriging and the bootstrap refits) forms no
  $`D \times D`$ inverse: all terms follow from sparse Cholesky solves
  with $`(I - \rho W')(I - \rho W)`$ and
  $`M = A + \sigma^2 E'\Psi^{-1}E`$ (`RcppEigen` added to `LinkingTo`).
  Analytical MSE: $`D = 1600`$ 80 s -\> 2.5 s; results unchanged
  (relative differences below 2e-10).
- [`eblup_stfh()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_stfh.md)
  computes the REML scores, the Fisher information and the analytical
  MSE from the block structure of $`V`$, without $`M \times M`$ matrices
  ($`M = DT`$): `mys_panel` 7.7 s -\> 0.4 s; $`T = 5`$, $`D = 500`$
  about 4 min -\> 10 s; results unchanged.
- [`eblup_bhf()`](https://ridsonap.is-a.dev/fastsae/reference/eblup_bhf.md)
  bootstrap: `cornsoybean` with $`B = 200`$ 0.64 s -\> 0.005 s.

### Documentation

- New vignettes on the HB area-level models, default priors, unit-level
  and two-fold models, model diagnostics, the
  [`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
  engines, finite population validation and benchmarks; every exported
  function and S3 method has examples.
- The website moved to <https://ridsonap.is-a.dev/fastsae/>.

## fastsae 0.1.0

CRAN release: 2026-09-30

- Initial CRAN release.
- High-performance area-level Fay-Herriot (FH), spatial FH (SFH) and
  spatio-temporal FH (STFH) models.
- Unit-level Battese-Harter-Fuller (BHF) models via Henderson III and
  REML.
