# hb_area(engine = ...): engine selection, validation, and the NumPyro/JAX engine.
# The R side of the JAX engine is tested against a fake Python backend, so these
# tests run without Python; the end-to-end fits at the bottom need jax + numpyro.

sim_engine_df <- function(D = 12, seed = 1) {
  set.seed(seed)
  x <- rnorm(D)
  data.frame(
    area = paste0("a", seq_len(D)),
    x = x,
    y = 1 + 0.5 * x + rnorm(D, sd = 0.4),
    vardir = 0.1,
    w = seq_len(D),
    prov = rep(c("P1", "P2", "P3"), length.out = D)
  )
}

chain_W <- function(D) {
  W <- matrix(0, D, D)
  W[cbind(1:(D - 1), 2:D)] <- 1
  W + t(W)
}

# Stand-in for hb_area_numpyro.fit_numpyro_hb(): draws centred on 1 + 0.5 * x
fake_backend <- function(env, hyper = list(sigma2_u = 0.2, phi = 0.4)) {
  list(fit_numpyro_hb = function(y, X, domain_idx, ...) {
    args <- list(...)
    env$args <- c(list(y = y, X = X, domain_idx = domain_idx), args)
    n <- nrow(X)
    S <- 200
    set.seed(3)
    centre <- if (args$family %in% c("binomial", "beta", "extbeta", "zib")) stats::plogis(drop(X %*% rep(0.3, ncol(X)))) else 1 + 0.5 * X[, ncol(X)]
    draws <- matrix(rep(centre, each = S), S, n) * exp(matrix(stats::rnorm(S * n, sd = 0.05), S, n))
    list(
      beta_mean = rep(0.5, ncol(X)), beta_sd = rep(0.1, ncol(X)),
      beta_ci_lower = rep(0.3, ncol(X)), beta_ci_upper = rep(0.7, ncol(X)),
      hb_mean = colMeans(draws), hb_sd = apply(draws, 2, stats::sd),
      hb_ci_lower = apply(draws, 2, stats::quantile, 0.025, names = FALSE),
      hb_ci_upper = apply(draws, 2, stats::quantile, 0.975, names = FALSE),
      linpred_mean = colMeans(draws), rand_eff_mean = rep(0, n),
      hyperparameters = hyper,
      dic = 10, p_dic = 3, waic = 11, p_waic = 3.5,
      device_used = "cpu", rhat_max = 1.01, shrinkage_weights = NULL,
      extbeta = if (args$family == "extbeta") {
        list(mu = colMeans(draws), p0 = ifelse(is.na(y), NaN, 0.2), p1 = ifelse(is.na(y), NaN, 0.05))
      },
      zib = if (args$family == "zib") {
        q <- ncol(args$zi_X)
        list(
          p = colMeans(draws), pi = rep(0.1, n), prob_struct = ifelse(is.na(y), 0.1, ifelse(y == 0, 0.3, 0)),
          zi_mean = seq(-2, by = 0.5, length.out = q), zi_sd = rep(0.4, q),
          zi_ci_lower = seq(-2.8, by = 0.5, length.out = q), zi_ci_upper = seq(-1.2, by = 0.5, length.out = q)
        )
      },
      hb_draws = draws
    )
  })
}

local_fake_backend <- function(env, frame = parent.frame(), hyper = list(sigma2_u = 0.2, phi = 0.4)) {
  local_mocked_bindings(.get_numpyro_backend = function(...) fake_backend(env, hyper), .env = frame)
}

# print() writes through cli (messages) and cat (stdout)
printed <- function(x) {
  out <- NULL
  msgs <- capture_messages(out <- utils::capture.output(print(x)))
  paste(c(msgs, out), collapse = "\n")
}

skip_if_no_numpyro <- function() {
  skip_on_cran()
  skip_if_not_installed("reticulate")
  if (!suppressMessages(check_numpyro_available())) skip("NumPyro / JAX not available")
}

# ---------------------------------------------------------------------------
# Engine selection and validation (no Python needed)
# ---------------------------------------------------------------------------

test_that("engine constructors validate their settings", {
  expect_error(jax_engine(chains = 0), "whole number")
  expect_error(jax_engine(warmup = 1.5), "whole number")
  expect_error(jax_engine(seed = NA), "whole number")
  expect_error(jax_engine(keep_draws = "yes"), "TRUE")
  expect_error(jax_engine(robust = NA), "TRUE")
  expect_error(jax_engine(device = "tpu"))
  expect_error(jax_engine(prior_beta = "lasso"))
  for (bad in list(0, 1, 1.2, NA_real_, "0.9", c(0.8, 0.9))) {
    expect_error(jax_engine(target_accept = bad), "between 0 and 1")
  }
  expect_identical(jax_engine()$target_accept, 0.85)
  expect_identical(jax_engine(target_accept = 0.95)$target_accept, 0.95)
  expect_match(printed(jax_engine(target_accept = 0.95)), "0.95")
  eng <- jax_engine(samples = 10, device = "CPU", prior_beta = "horseshoe")
  expect_s3_class(eng, c("fastsae_engine_jax", "fastsae_engine"))
  expect_identical(eng$samples, 10L)
  expect_identical(eng$device, "cpu")
  expect_identical(eng$prior_beta, "horseshoe")

  expect_error(inla_engine(strategy = "exact"))
  expect_error(inla_engine(link = 1), "single string")
  expect_error(inla_engine(prior_prec = "pc.prec"), "INLA prior syntax")
  expect_error(inla_engine(draws = -1), "whole number")
  eng <- inla_engine(strategy = "simplified.laplace", control.compute = list(cpo = TRUE))
  expect_s3_class(eng, c("fastsae_engine_inla", "fastsae_engine"))
  expect_identical(eng$strategy, "simplified.laplace")
  expect_identical(eng$inla_args, list(control.compute = list(cpo = TRUE)))

  expect_match(printed(jax_engine()), "JAX engine")
  expect_match(printed(eng), "control.compute")
})

# Extended Beta data (De Nicolo, Fabrizi & Gardini, 2024, Eqs. 4-7): direct estimates
# with zeros and ones, effective sample size n and m sampled households
sim_extbeta_df <- function(D = 40, lambda_star = 0.5, n_oos = 4, seed = 5) {
  set.seed(seed)
  x <- rnorm(D)
  mu <- plogis(-1 + 0.8 * x + rnorm(D, 0, 0.3))
  m <- sample(4:12, D, replace = TRUE)
  obs <- seq_len(D) > n_oos
  lam_low <- max(0, max((2 * mu[obs] - 1) / mu[obs]))
  lambda <- lam_low + (1 - lam_low) * lambda_star
  p1 <- mu * lambda^(m - 1)
  p0 <- (1 + mu * (lambda - 2))^(m - 1) / (1 - mu)^(m - 2)
  phi <- 2 * m - 1
  u <- runif(D)
  y <- ifelse(u < p0, 0, ifelse(u < p0 + p1, 1, stats::rbeta(D, mu * phi, (1 - mu) * phi)))
  y[!obs] <- NA
  data.frame(area = seq_len(D), y = y, x = x, n = 2 * m, m = m, lambda = lambda)
}

test_that("family = 'extbeta' validates its inputs before fitting", {
  d <- sim_extbeta_df()
  eb <- function(data = d, ...) {
    args <- utils::modifyList(
      list(formula = y ~ x, data = data, family = "extbeta", trials = "n", households = "m",
           engine = "jax", print_result = FALSE),
      list(...)
    )
    do.call(hb_area, args)
  }
  expect_error(eb(engine = "inla"), "jax_engine")
  expect_error(eb(engine = inla_engine()), "jax_engine")
  expect_error(
    hb_area(y ~ x, data = d, family = "beta", trials = "n", households = "m", print_result = FALSE),
    "extbeta"
  )
  d$v <- 0.01
  expect_error(eb(vardir = "v"), "cannot be used")
  expect_error(eb(trials = NULL), "needs .*trials")
  expect_error(eb(households = NULL), "needs .*households")
  expect_error(eb(data = transform(d, m = as.character(m))), "numeric")
  expect_error(eb(data = transform(d, y = NA_real_)), "at least one")
  expect_error(eb(data = transform(d, y = ifelse(area == 10, 1.2, y))), "\\[0, 1\\]")
  expect_error(eb(data = transform(d, n = ifelse(area == 10, 0, n))), "trials.*1 invalid")
  expect_error(eb(data = transform(d, m = ifelse(area == 10, 2.5, m))), "whole numbers.*1 invalid")
  expect_error(eb(data = transform(d, m = ifelse(area == 10, 0, m))), "whole numbers")
  one <- transform(d, m = ifelse(area == 10, 1, m), y = ifelse(area == 10, 0.4, y))
  expect_error(eb(data = one), "one household")
})

test_that("engine = 'jax' passes the households of an extbeta model and reports lambda", {
  env <- new.env()
  local_fake_backend(env, hyper = list(sigma2_u = 0.2, lambda = 0.62))
  d <- sim_extbeta_df()
  # domains without a direct estimate need neither trials nor households
  d$n[1] <- NA
  d$m[1] <- NA
  obs <- !is.na(d$y)
  fit <- hb_area(y ~ x,
    data = d, domain = "area", family = "ExtBeta", trials = "n", households = "m",
    engine = "jax", print_result = FALSE
  )
  expect_equal(env$args$family, "extbeta")
  expect_equal(env$args$households, d$m)
  expect_equal(env$args$trials, d$n)
  expect_equal(env$args$extbeta_lambda_prior, "uniform")
  expect_equal(fit$family, "extbeta")
  expect_equal(fit$lambda, 0.62)
  h <- fit$df_hb
  expect_true(all(c("trials", "precision", "households", "mu", "p0", "p1") %in% names(h)))
  expect_equal(h$precision[obs], d$n[obs] - 1)
  expect_equal(h$households, d$m)
  expect_true(all(is.na(h$p0[!obs]) & is.na(h$p1[!obs])))
  expect_equal(h$p0[obs], rep(0.2, sum(obs)))
  expect_match(printed(fit), "Extended Beta dependence \\(lambda\\): 0.62")
  expect_match(fit$model, "HB-EXTBETA")

  # developer option for the prior study (benchmarks/validation/extbeta_lambda_prior.R)
  op <- options(fastsae.extbeta_lambda_prior = "lognormal")
  on.exit(options(op), add = TRUE)
  hb_area(y ~ x, data = d, family = "extbeta", trials = "n", households = "m", engine = "jax", print_result = FALSE)
  expect_equal(env$args$extbeta_lambda_prior, "lognormal")
  options(fastsae.extbeta_lambda_prior = "gamma")
  expect_error(
    hb_area(y ~ x, data = d, family = "extbeta", trials = "n", households = "m", engine = "jax", print_result = FALSE),
    "should be one of"
  )
})

test_that("engine strings map to default engine objects", {
  expect_identical(.as_hb_engine("inla"), inla_engine())
  expect_identical(.as_hb_engine("JAX"), jax_engine())
  eng <- jax_engine(samples = 5)
  expect_identical(.as_hb_engine(eng), eng)
  expect_error(.as_hb_engine("laplace"), "removed")
  expect_error(.as_hb_engine("stan"), "must be")
  expect_error(.as_hb_engine(list(name = "inla")), "must be")
  df <- sim_engine_df()
  expect_error(hb_area(y ~ x, data = df, vardir = "vardir", engine = "laplace", print_result = FALSE), "removed")
})

test_that("jax_engine() rejects unsupported models and INLA arguments before fitting", {
  df <- sim_engine_df()
  fit_jax <- function(...) hb_area(y ~ x, data = df, vardir = "vardir", engine = "jax", print_result = FALSE, ...)
  expect_error(fit_jax(spatial = "slm", W = chain_W(12)), "not available")
  expect_error(fit_jax(time = rep(1:2, 6), domain = rep(1:6, 2), temporal = "rw2"), "not available")
  expect_error(fit_jax(strategy = "gaussian"), "cannot be used with")
  expect_error(fit_jax(control.compute = list(cpo = TRUE)), "cannot be used with")
  df$yc <- rpois(12, 5)
  expect_error(
    hb_area(yc ~ x,
      data = df, family = "poisson", engine = "jax", self_benchmark = TRUE,
      benchmark_method = "wfq", print_result = FALSE
    ),
    "gaussian"
  )
})

test_that("MCMC settings given to hb_area() point to jax_engine()", {
  df <- sim_engine_df()
  for (bad in list(list(robust = TRUE), list(prior_beta = "horseshoe"), list(control = list(samples = 10)))) {
    expect_error(
      do.call(hb_area, c(list(y ~ x, data = df, vardir = "vardir", print_result = FALSE), bad)),
      "jax_engine"
    )
  }
})

test_that("deprecated method and INLA arguments of hb_area() map onto inla_engine()", {
  expect_warning(eng <- .legacy_engine_args("inla", TRUE, "laplace", list()), "deprecated")
  expect_identical(eng, inla_engine(strategy = "laplace"))
  expect_warning(eng <- .legacy_engine_args("inla", TRUE, "inla", list()), "deprecated")
  expect_identical(eng, inla_engine())
  expect_error(.legacy_engine_args("jax", FALSE, "laplace", list()), "deprecated")

  expect_warning(
    eng <- .legacy_engine_args("inla", TRUE, NULL, list(
      strategy = "gaussian", benchmark_draws = 50, benchmark_seed = 3,
      prior_rho = list(prior = "normal", param = c(0, 1)), num.threads = "1:1"
    )),
    "deprecated"
  )
  expect_identical(eng, inla_engine(
    strategy = "gaussian", draws = 50, seed = 3,
    prior_rho = list(prior = "normal", param = c(0, 1)), num.threads = "1:1"
  ))

  # merged into an explicit inla_engine(), unless the same setting is given twice
  expect_warning(
    eng <- .legacy_engine_args(inla_engine(draws = 10), FALSE, NULL, list(strategy = "gaussian")),
    "deprecated"
  )
  expect_identical(eng, inla_engine(draws = 10, strategy = "gaussian"))
  expect_error(
    suppressWarnings(.legacy_engine_args(inla_engine(strategy = "gaussian"), FALSE, NULL, list(strategy = "laplace"))),
    "both"
  )
  expect_error(
    suppressWarnings(.legacy_engine_args(inla_engine(num.threads = 1), FALSE, NULL, list(num.threads = 2))),
    "both"
  )
  expect_identical(.legacy_engine_args(jax_engine(), FALSE, NULL, list()), jax_engine())
})

test_that("hb_unit() and hb_twofold() take inla_engine() with their own defaults", {
  pc <- list(prior = "pc.prec", param = c(1, 0.01))
  unit_defaults <- list(
    prior_prec = list(prior = "loggamma", param = c(0.01, 0.01)),
    prior_phi = list(prior = "pc", param = c(0.5, 0.5))
  )
  eng <- .resolve_inla_engine("inla", TRUE, list(), "hb_unit",
    defaults = unit_defaults,
    used = c("scale_model", "prior_prec", "prior_phi")
  )
  expect_identical(eng$prior_prec, unit_defaults$prior_prec)
  eng <- .resolve_inla_engine(inla_engine(prior_prec = pc), FALSE, list(), "hb_unit",
    defaults = unit_defaults, used = c("scale_model", "prior_prec", "prior_phi")
  )
  expect_identical(eng$prior_prec, pc)

  # settings the function does not use are ignored with a warning
  expect_warning(
    .resolve_inla_engine(inla_engine(prior_rho_time = pc, link = "log"), FALSE, list(), "hb_unit",
      defaults = unit_defaults, used = c("scale_model", "prior_prec", "prior_phi")
    ),
    "not used by"
  )

  # the old hb_twofold() arguments are renamed
  expect_warning(
    eng <- .resolve_inla_engine("inla", TRUE, list(n_samples = 50, prior_prec_area = pc, strategy = "gaussian"),
      "hb_twofold",
      defaults = list(draws = 200L),
      used = c("scale_model", "prior_prec", "prior_prec_subarea", "prior_phi", "draws")
    ),
    "deprecated"
  )
  expect_identical(eng$draws, 50L)
  expect_identical(eng$prior_prec, pc)
  expect_identical(eng$strategy, "gaussian")
  eng <- .resolve_inla_engine("inla", TRUE, list(), "hb_twofold",
    defaults = list(draws = 200L),
    used = c("scale_model", "prior_prec", "prior_prec_subarea", "prior_phi", "draws")
  )
  expect_identical(eng$draws, 200L)

  # hb_unit() and hb_twofold() also take jax_engine(); see test_hb_unit_engine.R and
  # test_hb_twofold_engine.R
  expect_error(hb_unit(y ~ x, data.frame(), data.frame(), "d", engine = "laplace"), "removed")
})

test_that(".icar_spectral matches the Riebler scaling of a chain graph", {
  W <- chain_W(5)
  sp <- .icar_spectral(W)
  Q <- diag(rowSums(W)) - W
  Q_inv <- MASS::ginv(Q)
  expect_equal(sp$scale_factor, exp(mean(log(diag(Q_inv)))), tolerance = 1e-8)
  expect_length(sp$eig_values, 5)
  expect_equal(.icar_spectral(matrix(0, 2, 2))$scale_factor, 1)
})

# ---------------------------------------------------------------------------
# R side of engine = "jax" with a fake backend
# ---------------------------------------------------------------------------

test_that("engine = 'jax' maps arguments to the backend and returns the fastsae structure", {
  env <- new.env()
  local_fake_backend(env)
  df <- sim_engine_df()
  df$y[3] <- NA

  fit <- hb_area(y ~ x,
    data = df, domain = "area", vardir = "vardir", spatial = "leroux",
    W = chain_W(12), engine = jax_engine(samples = 50, device = "cpu", prior_beta = "horseshoe"),
    print_result = FALSE
  )

  a <- env$args
  expect_equal(a$spatial, "leroux")
  expect_equal(a$domain_idx, 0:11)
  expect_true(is.na(a$y[3]))
  expect_equal(a$num_samples, 50L)
  expect_equal(a$device, "cpu")
  expect_equal(a$prior_beta, "horseshoe")
  expect_false(a$robust)
  expect_true(a$return_draws)
  expect_false(a$benchmark)
  expect_equal(a$scale_factor, .icar_spectral(chain_W(12))$scale_factor)
  expect_equal(dim(a$eig_vectors), c(12, 12))

  expect_s3_class(fit, c("fastsae_hb_area", "fastsae_hb", "fastsae"))
  expect_equal(fit$engine, "jax")
  expect_identical(fit$engine_spec, jax_engine(samples = 50, device = "cpu", prior_beta = "horseshoe"))
  expect_equal(fit$spatial, "generic1")
  expect_equal(
    names(fit$df_hb),
    c("domain", "y", "hb", "linear_pred", "sd", "mse", "rse", "ci_lower", "ci_upper", "random_effect", "vardir")
  )
  expect_equal(fit$df_hb$domain, df$area)
  expect_equal(rownames(fit$estcoef), c("(Intercept)", "x"))
  expect_equal(fit$random_effect_var, 0.2)
  expect_equal(fit$phi, 0.4)
  expect_true(fit$convergence)
  expect_equal(dim(fit$draws), c(12, 200))
  expect_named(fit$goodness, c("DIC", "pD", "WAIC", "pWAIC"))

  expect_match(printed(fit), "Engine: jax")
  expect_match(printed(fit), "max R-hat = 1.010")
  expect_match(printed(summary(fit)), "Engine: jax")
  expect_length(coef(fit), 2)
})

test_that("engine = 'jax' posterior self-benchmarking holds per group", {
  env <- new.env()
  local_fake_backend(env)
  df <- sim_engine_df()
  fit <- hb_area(y ~ x,
    data = df, domain = "area", vardir = "vardir", engine = "jax",
    self_benchmark = TRUE, benchmark_weight = "w", benchmark_group = "prov",
    print_result = FALSE
  )
  expect_true(fit$self_benchmark)
  expect_equal(fit$benchmark_method, "posterior")
  expect_true("hb_unbenchmarked" %in% names(fit$df_hb))
  expect_equal(fit$benchmark_summary$discrepancy, rep(0, 3), tolerance = 1e-8)
  # every draw satisfies the constraint
  for (g in unique(df$prov)) {
    idx <- df$prov == g
    w <- df$w[idx] / sum(df$w[idx])
    target <- sum(w * df$y[idx])
    expect_equal(colSums(w * fit$draws[idx, ]), rep(target, ncol(fit$draws)), tolerance = 1e-8)
  }
  expect_match(printed(fit), "benchmarked posterior draws")
})

test_that("engine = 'jax' wfq self-benchmarking reports the direct estimates as y", {
  env <- new.env()
  local_fake_backend(env)
  df <- sim_engine_df()
  fit <- hb_area(y ~ x,
    data = df, domain = "area", vardir = "vardir", engine = "jax",
    self_benchmark = TRUE, benchmark_method = "wfq", benchmark_weight = "w",
    benchmark_group = "prov", print_result = FALSE
  )
  expect_equal(fit$benchmark_method, "wfq")
  expect_equal(fit$df_hb$y, df$y)
  expect_identical(fit$hb, fit$df_hb)
  expect_identical(fit$df_eblup, fit$df_hb)
})

test_that("engine = 'jax' converts binomial proportions and keeps draws optional", {
  env <- new.env()
  local_fake_backend(env)
  set.seed(1)
  df <- data.frame(id = 1:15, x = rnorm(15), n = 40)
  df$p <- rbinom(15, df$n, 0.3) / df$n
  expect_message(
    fit <- hb_area(p ~ x,
      data = df, domain = "id", family = "binomial", trials = "n",
      engine = jax_engine(keep_draws = FALSE), print_result = FALSE
    ),
    "proportions"
  )
  expect_equal(env$args$y, round(df$p * df$n))
  expect_equal(env$args$family, "binomial")
  expect_null(fit$draws)
  expect_true(all(c("trials", "estimated_total") %in% names(fit$df_hb)))
})

test_that("engine = 'jax' takes non-integer effective numbers of cases", {
  env <- new.env()
  local_fake_backend(env)
  set.seed(2)
  n <- sample(30:120, 15, replace = TRUE)
  df <- data.frame(id = 1:15, x = rnorm(15), n_eff = n / runif(15, 1.2, 2.5))
  df$p <- rbinom(15, n, 0.3) / n
  expect_message(
    hb_area(p ~ x, data = df, domain = "id", family = "binomial", trials = "n_eff", engine = "jax", print_result = FALSE),
    "not rounded"
  )
  expect_equal(env$args$y, df$p * df$n_eff)
  expect_equal(env$args$trials, df$n_eff)
  df$cnt <- round(df$p * df$n_eff)
  df$cnt[1] <- df$n_eff[1] + 2
  expect_error(
    hb_area(cnt ~ x, data = df, domain = "id", family = "binomial", trials = "n_eff", engine = "jax", print_result = FALSE),
    "between 0 and"
  )
})

test_that("benchmark_sae() uses the stored draws of engine = 'jax'", {
  env <- new.env()
  local_fake_backend(env)
  df <- sim_engine_df()
  fit <- hb_area(y ~ x, data = df, domain = "area", vardir = "vardir", engine = "jax", print_result = FALSE)
  M <- .mse_matrix(fit)
  expect_equal(dim(M), c(12, 12))
  expect_equal(diag(M), fit$df_hb$mse, tolerance = 1e-6)
  bm <- benchmark_sae(fit, target = 2, weight = df$w, method = "ratio")
  expect_s3_class(bm, "fastsae_benchmark")
})

test_that("engine = 'jax' validates sampling variances and counts", {
  env <- new.env()
  local_fake_backend(env)
  df <- sim_engine_df()
  df$vardir[2] <- NA
  expect_error(
    hb_area(y ~ x, data = df, vardir = "vardir", engine = "jax", print_result = FALSE),
    "strictly positive"
  )
  df <- sim_engine_df()
  expect_error(
    hb_area(y ~ x, data = df, family = "poisson", engine = "jax", print_result = FALSE),
    "non-negative integer"
  )
})

# ---------------------------------------------------------------------------
# End-to-end fits (need Python with jax and numpyro)
# ---------------------------------------------------------------------------

test_that("engine = 'jax' passes target_accept to NUTS and reports the interaction variance", {
  data("sim_panel", package = "fastsae")
  env <- new.env()
  local_fake_backend(env, hyper = list(sigma2_u = 0.2, sigma2_t = 0.1, sigma2_st = 0.3))
  fit <- suppressMessages(hb_area(y_gaussian ~ x1,
    data = sim_panel, domain = "area", time = "year", vardir = "vardir",
    temporal = "iid", st_interaction = "type1",
    engine = jax_engine(target_accept = 0.95), print_result = FALSE
  ))
  expect_identical(env$args$target_accept_prob, 0.95)
  expect_identical(fit$random_effect_var_st, 0.3)
  expect_match(printed(fit), "sigma2_st")
  expect_match(paste(utils::capture.output(summary(fit)), collapse = "\n"), "sigma2_st")

  # engine objects saved before target_accept existed keep the old fixed value
  old <- jax_engine()
  old$target_accept <- NULL
  suppressMessages(hb_area(y_gaussian ~ x1,
    data = sim_panel, domain = "area", time = "year", vardir = "vardir",
    temporal = "iid", engine = old, print_result = FALSE
  ))
  expect_identical(env$args$target_accept_prob, 0.85)
})

test_that("INLA reports the variance of each Knorr-Held interaction", {
  skip_if_not_installed("INLA")
  data("sim_panel", package = "fastsae")
  W <- chain_W(length(unique(sim_panel$area)))
  rows <- c(type1 = "..obs_id..", type2 = "..time_id2..", type3 = "..domain_id2..")
  for (st in names(rows)) {
    fit <- suppressWarnings(hb_area(y_gaussian ~ x1,
      data = sim_panel, domain = "area", time = "year", vardir = "vardir",
      spatial = if (st == "type3") "besag" else "none", W = if (st == "type3") W,
      temporal = "ar1", st_interaction = st, print_result = FALSE
    ))
    marg <- fit$fit$marginals.hyperpar[[paste("Precision for", rows[[st]])]]
    expect_false(is.null(marg), label = st)
    expect_equal(fit$random_effect_var_st, INLA::inla.emarginal(function(x) 1 / x, marg),
      label = st
    )
  }
  fit <- suppressWarnings(hb_area(y_gaussian ~ x1,
    data = sim_panel, domain = "area", time = "year", vardir = "vardir",
    temporal = "ar1", print_result = FALSE
  ))
  expect_true("random_effect_var_st" %in% names(fit))
  expect_null(fit$random_effect_var_st)
})

jax_eng <- jax_engine(warmup = 300, samples = 300, chains = 2, device = "cpu", progress = FALSE)

test_that("the Metal replacement of NUTS' checkpoint index matches NumPyro", {
  skip_if_no_numpyro()
  backend <- fastsae:::.get_numpyro_backend(device = "cpu")
  hmc_util <- reticulate::import("numpyro.infer.hmc_util")
  jnp <- reticulate::import("jax.numpy")
  n <- jnp$arange(0L, 4096L, dtype = jnp$int32)
  ours <- backend$`_leaf_idx_to_ckpt_idxs`(n)
  ref <- hmc_util$`_leaf_idx_to_ckpt_idxs`(n)
  expect_identical(
    as.integer(reticulate::py_to_r(jnp$asarray(ours[[1]])$tolist())),
    as.integer(reticulate::py_to_r(jnp$asarray(ref[[1]])$tolist()))
  )
  expect_identical(
    as.integer(reticulate::py_to_r(jnp$asarray(ours[[2]])$tolist())),
    as.integer(reticulate::py_to_r(jnp$asarray(ref[[2]])$tolist()))
  )
})

test_that("engine = 'jax' Fay-Herriot agrees with INLA", {
  skip_if_no_numpyro()
  skip_if_not_installed("INLA")
  data("mys", package = "fastsae")
  fit_jax <- quiet_mcmc(hb_area(y ~ x1 + x2 + x3,
    data = mys, vardir = "vardir",
    engine = jax_eng, print_result = FALSE
  ))
  fit_inla <- hb_area(y ~ x1 + x2 + x3, data = mys, vardir = "vardir", print_result = FALSE)
  expect_identical(names(fit_jax$df_hb), names(fit_inla$df_hb))
  expect_gt(cor(fit_jax$df_hb$hb, fit_inla$df_hb$hb), 0.99)
  expect_lt(median(abs(fit_jax$df_hb$hb / fit_inla$df_hb$hb - 1)), 0.05)
  expect_true(fit_jax$convergence)
  expect_equal(dim(fit_jax$draws), c(nrow(mys), 600))
})

test_that("engine = 'jax' WAIC of a Gaussian model uses the residual SD of each draw", {
  skip_if_no_numpyro()
  data("mys", package = "fastsae")
  # one observation per area leaves the area and residual variances weakly identified (the
  # chains may not mix), which does not matter for the WAIC identity checked here
  fit <- suppressWarnings(suppressMessages(
    hb_area(y ~ x1 + x2 + x3, data = mys, engine = jax_eng, print_result = FALSE)
  ))
  s2e <- as.numeric(fit$fit$sigma2_e_draws)
  expect_length(s2e, 600)
  expect_equal(fit$residual_var %||% mean(s2e), mean(s2e))
  # lppd and p_WAIC from the pointwise log-likelihood, S x n (Gelman et al., 2014)
  sd_e <- sqrt(s2e)
  obs <- !is.na(mys$y)
  ll <- stats::dnorm(matrix(mys$y[obs], 600, sum(obs), byrow = TRUE), t(fit$draws[obs, ]), sd_e, log = TRUE)
  lppd <- sum(log(colMeans(exp(ll))))
  p_waic <- sum(apply(ll, 2, stats::var))
  # the backend works in single precision
  expect_equal(unname(fit$goodness["WAIC"]), -2 * (lppd - p_waic), tolerance = 1e-4)
})

test_that("engine = 'jax' fits count, spatial, and temporal models end to end", {
  skip_if_no_numpyro()
  data("mys", package = "fastsae")
  data("sim_panel", package = "fastsae")
  data("mys_proxmat", package = "fastsae")

  fit_bym2 <- quiet_mcmc(hb_area(y ~ x1 + x2 + x3,
    data = mys, vardir = "vardir", spatial = "bym2",
    W = mys_knn, engine = jax_eng, print_result = FALSE
  ))
  expect_false(is.null(fit_bym2$phi))
  expect_true(all(is.finite(fit_bym2$df_hb$hb)))

  fit_pois <- quiet_mcmc(hb_area(y_poisson ~ x1 + x2,
    data = sim_panel, domain = "area", time = "year",
    family = "poisson", exposure = "exposure", temporal = "ar1",
    engine = jax_eng, print_result = FALSE
  ))
  expect_true(all(c("time", "rate", "estimated_count") %in% names(fit_pois$df_hb)))
  expect_true(all(is.finite(fit_pois$df_hb$hb) & fit_pois$df_hb$hb > 0))
  expect_false(is.null(fit_pois$rho_time))

  fit_bm <- quiet_mcmc(hb_area(y ~ x1 + x2 + x3,
    data = mys, vardir = "vardir", engine = jax_eng,
    self_benchmark = TRUE, benchmark_weight = "n",
    print_result = FALSE
  ))
  expect_equal(fit_bm$benchmark_summary$discrepancy, 0, tolerance = 1e-8)
})

test_that("engine = 'jax' samples an AR(1) time effect without divergent transitions", {
  skip_if_no_numpyro()
  data("sim_panel", package = "fastsae")
  # With 5 periods the level of a stationary AR(1) effect trades off against the
  # intercept along a ridge whose width depends on rho: NUTS used to report 30-200
  # divergent transitions of 4000 here (R-hat up to 1.04, 0.2 posterior SD from INLA)
  eng <- jax_engine(warmup = 500, samples = 1000, chains = 4, seed = 42, device = "cpu", progress = FALSE)
  fit <- quiet_mcmc(hb_area(y_gaussian ~ x1 + x2,
    vardir = "vardir", data = sim_panel,
    domain = "area", time = "year", temporal = "ar1",
    engine = eng, print_result = FALSE
  ))
  expect_lte(fit$divergences, 20)
  # 1.01 is within Monte Carlo noise of the intercept at ESS ~ 500 (as for temporal = "iid")
  expect_lt(fit$rhat_max, 1.02)

  skip_if_not_installed("INLA")
  ref <- suppressWarnings(hb_area(y_gaussian ~ x1 + x2,
    vardir = "vardir", data = sim_panel,
    domain = "area", time = "year", temporal = "ar1",
    print_result = FALSE
  ))
  expect_lt(max(abs(fit$df_hb$hb - ref$df_hb$hb) / ref$df_hb$sd), 0.15)
})

test_that("engine = 'jax' passes vardir of a gamma model to the backend", {
  env <- new.env()
  local_fake_backend(env)
  df <- sim_engine_df()
  df$y <- exp(df$y)
  df$v <- (0.2 * df$y)^2
  fit <- hb_area(y ~ x,
    data = df, domain = "area", vardir = "v", family = "gamma",
    engine = jax_engine(samples = 50, device = "cpu"), print_result = FALSE
  )
  expect_equal(env$args$vardir, df$v)
})

test_that("engine = 'jax' reports the beta precision of the second stage", {
  env <- new.env()
  local_fake_backend(env)
  df <- sim_engine_df()
  df$y <- stats::plogis(df$y - 1)
  df$v <- 0.002
  fit <- hb_area(y ~ x,
    data = df, domain = "area", vardir = "v", family = "beta",
    engine = jax_engine(samples = 50, device = "cpu"), print_result = FALSE
  )
  expect_equal(fit$df_hb$precision, env$args$beta_phi)
})

test_that("engine = 'jax' gamma model without vardir warns as INLA does", {
  env <- new.env()
  local_fake_backend(env)
  df <- sim_engine_df()
  df$y <- exp(df$y)
  expect_warning(
    hb_area(y ~ x,
      data = df, domain = "area", family = "gamma",
      engine = jax_engine(samples = 50, device = "cpu"), print_result = FALSE
    ),
    "weakly identified"
  )
})

test_that("engine = 'jax' gamma model with vardir agrees with INLA", {
  skip_if_no_numpyro()
  skip_if_not_installed("INLA")
  set.seed(11)
  m <- 40
  d <- data.frame(x = rnorm(m))
  mu <- exp(0.5 + 0.4 * d$x + rnorm(m, sd = 0.5))
  d$y <- rgamma(m, shape = 20, rate = 20 / mu)
  d$v <- mu^2 / 20
  d$y[1:4] <- NA
  fj <- quiet_mcmc(hb_area(y ~ x,
    data = d, vardir = "v", family = "gamma",
    engine = jax_engine(warmup = 1000, samples = 1000, chains = 4, device = "cpu", seed = 1),
    print_result = FALSE
  ))
  fi <- hb_area(y ~ x, data = d, vardir = "v", family = "gamma", print_result = FALSE)
  z <- abs(fj$df_hb$hb - fi$df_hb$hb) / fi$df_hb$sd
  expect_lt(max(z), 0.15)
  expect_lt(max(abs(fj$df_hb$sd / fi$df_hb$sd - 1)), 0.15)
})

sim_nb_vardir <- function(m = 40, seed = 12) {
  set.seed(seed)
  d <- data.frame(x = rnorm(m), E = runif(m, 10, 100))
  mu <- d$E * exp(-0.5 + 0.4 * d$x + rnorm(m, sd = 0.5))
  d$y <- rnbinom(m, mu = mu, size = 10)
  d$v <- mu + mu^2 / 10
  d$y[1:4] <- NA
  d
}

test_that("a negative binomial model with vardir fixes the size of each area", {
  skip_if_not_installed("INLA")
  d <- sim_nb_vardir()
  w <- character(0)
  fit <- withCallingHandlers(
    hb_area(y ~ x, data = d, family = "nbinomial", exposure = "E", vardir = "v", print_result = FALSE),
    warning = function(cnd) {
      w <<- c(w, conditionMessage(cnd))
      invokeRestart("muffleWarning")
    }
  )
  expect_false(any(grepl("weakly identified", w)))
  expect_false(any(grepl("size", rownames(fit$fit$summary.hyperpar))))
  expect_warning(
    hb_area(y ~ x, data = d, family = "nbinomial", exposure = "E", print_result = FALSE),
    "weakly identified"
  )
})

test_that("engine = 'jax' passes vardir of a negative binomial model to the backend", {
  env <- new.env()
  local_fake_backend(env)
  d <- sim_nb_vardir(m = 12)
  d$y[1:4] <- 5
  d$area <- paste0("a", 1:12)
  hb_area(y ~ x,
    data = d, domain = "area", vardir = "v", exposure = "E", family = "nbinomial",
    engine = jax_engine(samples = 50, device = "cpu"), print_result = FALSE
  )
  expect_equal(env$args$vardir, d$v)
})

test_that("engine = 'jax' negative binomial model with vardir agrees with INLA", {
  skip_if_no_numpyro()
  skip_if_not_installed("INLA")
  d <- sim_nb_vardir()
  fj <- quiet_mcmc(hb_area(y ~ x,
    data = d, vardir = "v", exposure = "E", family = "nbinomial",
    engine = jax_engine(warmup = 1000, samples = 1000, chains = 4, device = "cpu", seed = 1),
    print_result = FALSE
  ))
  fi <- hb_area(y ~ x, data = d, vardir = "v", exposure = "E", family = "nbinomial", print_result = FALSE)
  # The first stage (one estimated size) already differs by up to 0.25 posterior SD:
  # INLA's approximation of the weakly identified NB model (see hb_area()); locally the
  # two stages differed by at most 0.17 SD, with a median of 0.03
  z <- abs(fj$df_hb$hb - fi$df_hb$hb) / fi$df_hb$sd
  expect_lt(max(z), 0.25)
  expect_lt(median(z), 0.1)
  expect_lt(max(abs(fj$df_hb$sd / fi$df_hb$sd - 1)), 0.15)
})

test_that("the INLA negative binomial size gets the half-normal(10) prior of jax_engine()", {
  skip_if_not_installed("INLA")
  d <- sim_nb_vardir()
  fit <- suppressWarnings(hb_area(y ~ x, data = d, family = "nbinomial", exposure = "E", print_result = FALSE))
  prior <- fit$fit$.args$control.family[[1]]$hyper$theta$prior
  expect_match(prior, "^expression: s = 10; size = exp\\(theta\\)")
  # a prior given by the user is kept
  own <- list(prior = "pc.mgamma", param = 7)
  fit_own <- suppressWarnings(hb_area(y ~ x,
    data = d, family = "nbinomial", exposure = "E", print_result = FALSE,
    engine = inla_engine(control.family = list(hyper = list(theta = own)))
  ))
  expect_match(fit_own$fit$.args$control.family[[1]]$hyper$theta$prior, "^pc.mgamma$")
})

sim_beta_vardir <- function(m = 30, b0 = -2.5) {
  set.seed(12)
  d <- data.frame(x = rnorm(m), n = sample(10:80, m, replace = TRUE))
  p <- plogis(b0 + 0.5 * d$x + rnorm(m, sd = 0.5))
  d$y <- pmin(pmax(rbeta(m, p * (d$n - 1), (1 - p) * (d$n - 1)), 1e-4), 1 - 1e-4)
  d$v <- p * (1 - p) / d$n
  d$y[1:3] <- NA
  d$v[1:3] <- NA
  d
}

test_that("INLA beta model with vardir takes the precision at the model mean (two stages)", {
  skip_if_not_installed("INLA")
  d <- sim_beta_vardir()
  fit <- hb_area(y ~ x, data = d, vardir = "v", family = "beta", print_result = FALSE)
  obs <- !is.na(d$y)
  phi <- fit$fit$.args$scale[obs]
  # not the plug-in of the direct estimate, which gives the model variance
  # V mu (1 - mu) / (y (1 - y)) instead of V (81-84% coverage for p near 0.08)
  plug_in <- pmax(d$y * (1 - d$y) / d$v - 1, 1)[obs]
  expect_gt(max(abs(phi / plug_in - 1)), 0.2)
  # but the precision at a model mean (the first-stage posterior mean): the beta variance
  # mu (1 - mu) / (phi + 1) is then vardir
  mu <- c(0.05, 0.3, 0.5, 0.9)
  v <- c(0.001, 0.01, 0.02, 0.002)
  expect_equal(mu * (1 - mu) / (.beta_phi_from_vardir(mu, v) + 1), v)
  expect_equal(.beta_phi_from_vardir(c(0.05, NA), c(0.04, 0.01)), c(1, 1))
})

test_that("engine = 'jax' beta model with vardir passes the two-stage precision", {
  env <- new.env()
  local_fake_backend(env)
  d <- sim_beta_vardir()
  d$area <- seq_len(nrow(d))
  hb_area(y ~ x,
    data = d, domain = "area", vardir = "v", family = "beta",
    engine = jax_engine(samples = 50, device = "cpu"), print_result = FALSE
  )
  expect_length(env$args$beta_phi, nrow(d))
  expect_true(all(env$args$beta_phi >= 1))
})

test_that("engine = 'jax' WAIC of a beta model with trials takes the precision n - 1", {
  skip_if_no_numpyro()
  d <- sim_beta_vardir()
  fit <- quiet_mcmc(hb_area(y ~ x,
    data = d, trials = "n", family = "beta", engine = jax_eng, print_result = FALSE
  ))
  obs <- !is.na(d$y)
  # the likelihood's precision phi_d = n_d - 1 (not a fixed 10)
  phi <- matrix(pmax(d$n[obs] - 1, 1), 600, sum(obs), byrow = TRUE)
  p <- pmin(pmax(t(fit$draws[obs, ]), 1e-5), 1 - 1e-5)
  y <- matrix(d$y[obs], 600, sum(obs), byrow = TRUE)
  ll <- stats::dbeta(y, p * phi, (1 - p) * phi, log = TRUE)
  lppd <- sum(log(colMeans(exp(ll))))
  p_waic <- sum(apply(ll, 2, stats::var))
  expect_equal(unname(fit$goodness["WAIC"]), -2 * (lppd - p_waic), tolerance = 1e-4)
})

test_that("engine = 'jax' beta model with vardir agrees with INLA", {
  skip_if_no_numpyro()
  skip_if_not_installed("INLA")
  d <- sim_beta_vardir()
  fj <- quiet_mcmc(hb_area(y ~ x,
    data = d, vardir = "v", family = "beta",
    engine = jax_engine(warmup = 1000, samples = 1000, chains = 4, device = "cpu", seed = 1),
    print_result = FALSE
  ))
  fi <- hb_area(y ~ x, data = d, vardir = "v", family = "beta", print_result = FALSE)
  z <- abs(fj$df_hb$hb - fi$df_hb$hb) / fi$df_hb$sd
  expect_lt(max(z), 0.25)
  expect_lt(max(abs(fj$df_hb$sd / fi$df_hb$sd - 1)), 0.2)
  expect_lt(fj$rhat_max, 1.05)
})

test_that("engine = 'jax' measurement error models agree with INLA", {
  skip_if_no_numpyro()
  skip_if_not_installed("INLA")
  d <- sim_me_df(D = 40, n_unsampled = 4)
  eng <- jax_engine(warmup = 500, samples = 500, chains = 2, device = "cpu", progress = FALSE)
  for (model in c("structural", "functional")) {
    fit_jax <- quiet_mcmc(hb_area(y ~ w,
      data = d, domain = "area", vardir = "vardir", var_x = c(w = "vx"), me_model = model,
      engine = eng, print_result = FALSE
    ))
    fit_inla <- hb_area(y ~ w,
      data = d, domain = "area", vardir = "vardir", var_x = c(w = "vx"), me_model = model,
      print_result = FALSE
    )
    expect_identical(names(fit_jax$df_hb), names(fit_inla$df_hb))
    expect_lt(max(abs(fit_jax$df_hb$hb - fit_inla$df_hb$hb) / fit_inla$df_hb$sd), 0.25)
    expect_lt(max(abs(fit_jax$df_hb$sd / fit_inla$df_hb$sd - 1)), 0.15)
    expect_lt(
      abs(fit_jax$estcoef["w", "beta"] - fit_inla$estcoef["w", "beta"]) / fit_inla$estcoef["w", "std.error"],
      0.25
    )
    expect_true(fit_jax$convergence)
  }
})

test_that("engine = 'jax' reports sigma2_st with its diagnostics and uses target_accept", {
  skip_if_no_numpyro()
  data("sim_panel", package = "fastsae")
  eng <- jax_engine(warmup = 300, samples = 300, chains = 2, device = "cpu", progress = FALSE,
                    target_accept = 0.95)
  fit <- quiet_mcmc(hb_area(y_gaussian ~ x1,
    data = sim_panel, domain = "area", time = "year", vardir = "vardir",
    temporal = "iid", st_interaction = "type1", engine = eng, print_result = FALSE
  ))
  expect_equal(fit$fit$target_accept_prob, 0.95)
  expect_true(is.numeric(fit$random_effect_var_st) && fit$random_effect_var_st > 0)
  expect_true("sigma2_st" %in% fit$hyperpar$Parameter)
  expect_true("sigma2_st" %in% fit$mcmc_diagnostics$parameter)
  expect_true("sigma2_st" %in% dimnames(fit$trace)$parameter)
})

test_that("the Extended Beta probabilities and log-likelihood follow De Nicolo et al. (2024)", {
  skip_if_no_numpyro()
  py <- reticulate::import_from_path("hb_area_numpyro", system.file("python", package = "fastsae"))
  np <- reticulate::import("numpy", convert = FALSE)
  mu <- c(0.1, 0.35, 0.6)
  m <- c(2, 5, 12)
  # lambda = mu: independent households, p0 = (1 - mu)^m and p1 = mu^m (Sec. 4.1)
  lp <- lapply(reticulate::py_to_r(py$extbeta_log_p01(np$array(mu), np$array(mu), np$array(m))), as.numeric)
  expect_equal(exp(lp[[1]]), (1 - mu)^m, tolerance = 1e-10)
  expect_equal(exp(lp[[2]]), mu^m, tolerance = 1e-10)
  # lambda on [lambda_L, 1], lambda_L = max(0, max (2 mu - 1) / mu)
  lam_low <- max(0, max((2 * mu - 1) / mu))
  expect_equal(py$extbeta_lambda(np$array(mu), 0), lam_low, tolerance = 1e-10)
  expect_equal(py$extbeta_lambda(np$array(mu), 1), 1, tolerance = 1e-10)
  lam <- py$extbeta_lambda(np$array(mu), 0.4)
  # point masses at 0 and 1, Beta(mu phi, (1 - mu) phi) in between
  p0 <- (1 + mu * (lam - 2))^(m - 1) / (1 - mu)^(m - 2)
  p1 <- mu * lam^(m - 1)
  phi <- c(3, 9, 23)
  y <- c(0, 1, 0.45)
  ref <- c(log(p0[1]), log(p1[2]), log(1 - p0[3] - p1[3]) + stats::dbeta(0.45, mu[3] * phi[3], (1 - mu[3]) * phi[3], log = TRUE))
  sp <- reticulate::import("scipy.special", convert = FALSE)
  ll <- as.numeric(reticulate::py_to_r(py$extbeta_loglik(np$array(y), np$array(mu), lam, np$array(m), np$array(phi), sp$betaln)))
  expect_equal(ll, ref, tolerance = 1e-8)
})

test_that("engine = 'jax' fits the Extended Beta model end to end", {
  skip_if_no_numpyro()
  d <- sim_extbeta_df(D = 60)
  expect_true(any(d$y == 0, na.rm = TRUE) && any(d$y > 0 & d$y < 1, na.rm = TRUE))
  fit <- quiet_mcmc(hb_area(y ~ x,
    data = d, domain = "area", family = "extbeta", trials = "n", households = "m",
    engine = jax_eng, print_result = FALSE
  ))
  h <- fit$df_hb
  obs <- !is.na(d$y)
  expect_true(all(h$hb > 0 & h$hb < 1))
  # areas without a direct estimate: theta = mu (Sec. 4.1.3)
  expect_equal(h$hb[!obs], h$mu[!obs], tolerance = 1e-5)
  expect_true(all(h$p0[obs] > 0 & h$p0[obs] + h$p1[obs] < 1))
  expect_true(fit$lambda >= max(0, max((2 * h$mu[obs] - 1) / h$mu[obs])) - 0.05 && fit$lambda <= 1)
  expect_lt(abs(fit$lambda - d$lambda[1]), 0.1)
  expect_true("lambda" %in% fit$mcmc_diagnostics$parameter)
  expect_true(all(is.finite(fit$goodness)))

  # posterior self-benchmarking on the logit scale
  fit_bm <- quiet_mcmc(hb_area(y ~ x,
    data = d, domain = "area", family = "extbeta", trials = "n", households = "m",
    engine = jax_eng, self_benchmark = TRUE, benchmark_weight = "n", print_result = FALSE
  ))
  expect_equal(fit_bm$benchmark_summary$discrepancy, 0, tolerance = 1e-6)
})

test_that("engine = 'jax' combines the Extended Beta likelihood with spatial and temporal effects", {
  skip_if_no_numpyro()
  d <- sim_extbeta_df(D = 30, n_oos = 2)
  fit_sp <- quiet_mcmc(hb_area(y ~ x,
    data = d, domain = "area", family = "extbeta", trials = "n", households = "m",
    spatial = "bym2", W = chain_W(30), engine = jax_eng, print_result = FALSE
  ))
  expect_false(is.null(fit_sp$phi))
  expect_true(all(fit_sp$df_hb$hb > 0 & fit_sp$df_hb$hb < 1))

  panel <- do.call(rbind, lapply(1:3, function(t) transform(sim_extbeta_df(D = 15, n_oos = 1, seed = t), year = t)))
  fit_t <- quiet_mcmc(hb_area(y ~ x,
    data = panel, domain = "area", time = "year", family = "extbeta", trials = "n",
    households = "m", temporal = "ar1", engine = jax_eng, print_result = FALSE
  ))
  expect_false(is.null(fit_t$rho_time))
  expect_true("time" %in% names(fit_t$df_hb))
  expect_true(all(is.finite(fit_t$df_hb$hb)))
})

test_that("engine = 'jax' passes covariates measured with error of an extbeta model with the households", {
  env <- new.env()
  local_fake_backend(env, hyper = list(sigma2_u = 0.2, lambda = 0.6, `mu_x[1]` = 0, `sigma2_x[1]` = 1))
  d <- sim_extbeta_df()
  d$vx <- 0.2
  fit <- hb_area(y ~ x,
    data = d, domain = "area", family = "extbeta", trials = "n", households = "m",
    var_x = c(x = "vx"), engine = "jax", print_result = FALSE
  )
  expect_equal(env$args$households, d$m)
  expect_equal(env$args$me_cols, list(1L))
  expect_equal(env$args$me_model, "structural")
  expect_equal(fit$measurement_error$covariates, "x")
  expect_equal(unname(fit$measurement_error$sigma2_x), 1)
  expect_equal(fit$lambda, 0.6)
})

test_that("engine = 'jax' corrects the attenuation of an Extended Beta coefficient", {
  skip_if_no_numpyro()
  set.seed(2)
  D <- 120
  x <- rnorm(D)
  vx <- runif(D, 0.3, 0.8)
  mu <- plogis(-1 + 0.8 * x + rnorm(D, 0, 0.3))
  m <- sample(4:12, D, replace = TRUE)
  lam <- max(0, max((2 * mu - 1) / mu)) + 0.5 * (1 - max(0, max((2 * mu - 1) / mu)))
  p1 <- mu * lam^(m - 1)
  p0 <- (1 + mu * (lam - 2))^(m - 1) / (1 - mu)^(m - 2)
  u <- runif(D)
  y <- ifelse(u < p0, 0, ifelse(u < p0 + p1, 1, stats::rbeta(D, mu * (2 * m - 1), (1 - mu) * (2 * m - 1))))
  d <- data.frame(area = seq_len(D), y = y, w = x + rnorm(D, 0, sqrt(vx)), vx = vx, n = 2 * m, m = m)
  d$y[1:6] <- NA
  fit_eb <- function(...) {
    quiet_mcmc(hb_area(y ~ w,
      data = d, domain = "area", family = "extbeta", trials = "n", households = "m",
      engine = jax_eng, print_result = FALSE, ...
    ))
  }
  fit_s <- fit_eb(var_x = c(w = "vx"))
  fit_f <- fit_eb(var_x = c(w = "vx"), me_model = "functional")
  fit_n <- fit_eb()
  b <- function(fit) fit$estcoef["w", "beta"]
  expect_lt(abs(b(fit_s) - 0.8), abs(b(fit_n) - 0.8))
  expect_lt(fit_s$estcoef["w", "ci_lower"], 0.8)
  expect_gt(fit_s$estcoef["w", "ci_upper"], 0.8)
  # the flat prior on the true values gives about the naive coefficient
  expect_lt(abs(b(fit_f) - b(fit_n)), abs(b(fit_s) - b(fit_n)))
  expect_equal(unname(fit_s$measurement_error$sigma2_x), 1, tolerance = 0.4)
  # lambda describes the households, not the covariate
  expect_lt(abs(fit_s$lambda - fit_n$lambda), 0.05)
  expect_identical(names(fit_s$df_hb), names(fit_n$df_hb))
  oos <- is.na(d$y)
  expect_equal(fit_s$df_hb$hb[oos], fit_s$df_hb$mu[oos], tolerance = 1e-5)
  expect_true(all(fit_s$df_hb$hb > 0 & fit_s$df_hb$hb < 1))
  expect_true(all(c("mu_x[w]", "sigma2_x[w]", "lambda") %in% fit_s$mcmc_diagnostics$parameter))
})

# ---------------------------------------------------------------------------
# jax_engine(fixed_sd = ): random-effect SDs held fixed
# ---------------------------------------------------------------------------

test_that("jax_engine() validates fixed_sd", {
  expect_null(jax_engine()$fixed_sd)
  expect_identical(jax_engine(fixed_sd = c(area = 0.3))$fixed_sd, c(area = 0.3))
  expect_identical(jax_engine(fixed_sd = list(area = 0.3, time = 0.1))$fixed_sd, c(area = 0.3, time = 0.1))
  expect_error(jax_engine(fixed_sd = 0.3), "named numeric")
  expect_error(jax_engine(fixed_sd = c(area = -1)), "positive")
  expect_error(jax_engine(fixed_sd = c(area = NA_real_)), "positive")
  expect_error(jax_engine(fixed_sd = c(area = 0.3, area = 0.2)), "named numeric")
  expect_error(jax_engine(fixed_sd = c(region = 0.3)), "Unknown")
  expect_error(jax_engine(fixed_sd = "0.3"), "named numeric")
  expect_match(printed(jax_engine(fixed_sd = c(area = 0.3))), "Fixed random-effect SD: area = 0.3")
})

test_that("fixed_sd reaches the backend as site names, unused names are dropped with a warning", {
  env <- new.env()
  local_fake_backend(env)
  d <- sim_engine_df()
  hb_area(y ~ x, data = d, domain = "area", vardir = "vardir", engine = "jax", print_result = FALSE)
  expect_null(env$args$fixed_sd)
  hb_area(y ~ x,
    data = d, domain = "area", vardir = "vardir",
    engine = jax_engine(fixed_sd = c(area = 0.3)), print_result = FALSE
  )
  expect_identical(env$args$fixed_sd, list(sigma_s = 0.3))
  expect_warning(
    hb_area(y ~ x,
      data = d, domain = "area", vardir = "vardir",
      engine = jax_engine(fixed_sd = c(area = 0.3, time = 0.1)), print_result = FALSE
    ),
    "\"time\" is not part of this model"
  )
  expect_identical(env$args$fixed_sd, list(sigma_s = 0.3))
  expect_warning(
    hb_area(y ~ x,
      data = d, domain = "area", vardir = "vardir",
      engine = jax_engine(fixed_sd = c(subarea = 0.1)), print_result = FALSE
    ),
    "not part of this model"
  )
  expect_null(env$args$fixed_sd)

  sites <- fastsae:::.jax_fixed_sd_sites
  all_sd <- c(area = 0.3, area_iid = 0.2, time = 0.1, st = 0.05, subarea = 0.4)
  expect_identical(
    sites(all_sd, list(spatial = "bym", temporal = "ar1", st_interaction = "type1", subarea_idx = 0:3)),
    list(sigma_s = 0.3, sigma_iid = 0.2, sigma_t = 0.1, sigma_st = 0.05, sigma_subarea = 0.4)
  )
  expect_warning(
    out <- sites(all_sd, list(spatial = "bym2", temporal = "none", st_interaction = "none")),
    "are not part of this model"
  )
  expect_identical(out, list(sigma_s = 0.3))
  expect_null(sites(NULL, list()))
})

test_that("engine = 'jax' with a fixed area SD reports it and agrees with INLA", {
  skip_if_no_numpyro()
  skip_if_not_installed("INLA")
  set.seed(11)
  D <- 60
  x <- rnorm(D)
  n <- sample(20:80, D, replace = TRUE)
  p <- plogis(-1 + 0.6 * x + rnorm(D, 0, 0.4))
  d <- data.frame(area = seq_len(D), x = x, n = n, y = rbinom(D, n, p) / n)
  sd_fix <- 0.25
  eng <- jax_engine(warmup = 500, samples = 1000, chains = 2, device = "cpu", progress = FALSE, fixed_sd = c(area = sd_fix))
  fit_j <- quiet_mcmc(hb_area(y ~ x, data = d, domain = "area", family = "binomial", trials = "n", engine = eng, print_result = FALSE))
  fit_i <- hb_area(y ~ x,
    data = d, domain = "area", family = "binomial", trials = "n",
    engine = inla_engine(prior_prec = list(initial = log(1 / sd_fix^2), fixed = TRUE)), print_result = FALSE
  )
  expect_equal(fit_j$random_effect_var, sd_fix^2, tolerance = 1e-6)
  expect_true(fit_j$convergence)
  expect_false("sigma2_u" %in% fit_j$mcmc_diagnostics$parameter[is.finite(fit_j$mcmc_diagnostics$rhat)])
  # same model: area estimates within a fraction of their posterior SD
  z <- (fit_j$df_hb$hb - fit_i$df_hb$hb) / fit_i$df_hb$sd
  expect_lt(max(abs(z)), 0.25)
  expect_equal(fit_j$df_hb$sd, fit_i$df_hb$sd, tolerance = 0.1)
  expect_equal(fit_j$estcoef["x", "beta"], fit_i$estcoef["x", "beta"], tolerance = 0.05)

  # Gaussian: the fixed SD is on the response scale, not on the standardised scale
  data("mys", package = "fastsae")
  fit_g <- quiet_mcmc(hb_area(y ~ x1 + x2 + x3,
    data = mys, vardir = "vardir",
    engine = jax_engine(warmup = 300, samples = 300, chains = 2, device = "cpu", progress = FALSE, fixed_sd = c(area = 2)),
    print_result = FALSE
  ))
  expect_equal(fit_g$random_effect_var, 4, tolerance = 1e-5)
})

test_that("engine = 'jax' fixes the area SD of an extbeta model", {
  skip_if_no_numpyro()
  d <- sim_extbeta_df()
  fit <- quiet_mcmc(hb_area(y ~ x,
    data = d, domain = "area", family = "extbeta", trials = "n", households = "m",
    engine = jax_engine(warmup = 300, samples = 300, chains = 2, device = "cpu", progress = FALSE, fixed_sd = c(area = 0.2)),
    print_result = FALSE
  ))
  expect_equal(fit$random_effect_var, 0.04, tolerance = 1e-6)
  expect_true(fit$convergence)
  expect_true(is.finite(fit$lambda))
})

# ---------------------------------------------------------------------------
# family = "zib": zero-inflated binomial (JAX only)
# ---------------------------------------------------------------------------

# Zero-inflated binomial data: a structural zero with probability plogis(g0 + g1 z),
# otherwise binomial with real-valued effective trials n and cases y n (not rounded)
sim_zib_df <- function(D = 60, b = c(-2.5, 0.6), g = c(-1.5, 1.5), n_oos = 5, seed = 7) {
  set.seed(seed)
  x <- rnorm(D)
  z <- rbinom(D, 1, 0.5)
  n <- runif(D, 10, 60)
  p <- plogis(b[1] + b[2] * x + rnorm(D, 0, 0.3))
  s <- rbinom(D, 1, plogis(g[1] + g[2] * z))
  cases <- ifelse(s == 1, 0, rbinom(D, round(n), p) * n / round(n))
  y <- cases / n
  y[seq_len(n_oos)] <- NA
  data.frame(area = seq_len(D), y = y, n = n, x = x, z = z, s = s, theta = (1 - s) * p)
}

test_that("family = 'zib' validates its inputs before fitting", {
  d <- sim_zib_df()
  zib <- function(data = d, ...) {
    args <- utils::modifyList(
      list(formula = y ~ x, data = data, family = "zib", trials = "n", engine = "jax", print_result = FALSE),
      list(...)
    )
    do.call(hb_area, args)
  }
  expect_error(zib(engine = "inla"), "jax_engine")
  expect_error(zib(engine = inla_engine()), "jax_engine")
  expect_error(
    hb_area(y ~ x, data = d, family = "binomial", trials = "n", zi_formula = ~z, print_result = FALSE),
    "zib"
  )
  expect_error(zib(trials = NULL), "trials")
  d$v <- 0.01
  expect_error(zib(data = d, vardir = "v"), "cannot be used")
  expect_error(zib(zi_formula = y ~ z), "one-sided")
  expect_error(zib(zi_formula = ~ 0), "no terms")
  expect_error(zib(data = transform(d, z = ifelse(area == 1, NA, z)), zi_formula = ~z), "complete")
  expect_error(zib(data = transform(d, z = 1), zi_formula = ~z), "linearly dependent")
  expect_error(zib(data = transform(d, y = ifelse(area == 10, -0.2, y))), "between 0")
})

test_that("engine = 'jax' passes the zero-inflation design of a zib model and reports its coefficients", {
  env <- new.env()
  local_fake_backend(env, hyper = list(sigma2_u = 0.2))
  d <- sim_zib_df()
  obs <- !is.na(d$y)
  fit <- hb_area(y ~ x,
    data = d, domain = "area", family = "ZIB", trials = "n", zi_formula = ~z,
    engine = "jax", print_result = FALSE
  )
  expect_equal(env$args$family, "zib")
  expect_equal(unname(env$args$zi_X), unname(cbind(1, d$z)), ignore_attr = TRUE)
  expect_equal(colnames(env$args$zi_X), c("(Intercept)", "z"))
  # proportions become effective numbers of cases, not rounded
  expect_equal(env$args$y[obs], d$y[obs] * d$n[obs])
  expect_equal(fit$family, "zib")
  expect_match(fit$model, "HB-ZIB")
  h <- fit$df_hb
  expect_true(all(c("trials", "cases", "p", "pi", "prob_struct") %in% names(h)))
  # direct estimates on the scale of hb (proportions)
  expect_equal(h$y, d$y)
  expect_equal(h$prob_struct[obs & d$y > 0], rep(0, sum(obs & d$y > 0)))
  expect_equal(rownames(fit$zi_estcoef), c("(Intercept)", "z"))
  expect_equal(fit$zi_estcoef$beta, c(-2, -1.5))
  expect_equal(names(fit$zi_estcoef), names(fit$estcoef))
  out <- printed(fit)
  expect_match(out, "Zero-Inflation Coefficients")
  expect_match(out, "HB-ZIB")

  # default zi_formula: one constant probability
  hb_area(y ~ x, data = d, family = "zib", trials = "n", engine = "jax", print_result = FALSE)
  expect_equal(unname(env$args$zi_X), matrix(1, nrow(d), 1), ignore_attr = TRUE)

  # other families have no zero-inflation table
  fit_b <- hb_area(y ~ x, data = d, family = "binomial", trials = "n", engine = "jax", print_result = FALSE)
  expect_null(fit_b$zi_estcoef)
  expect_null(env$args$zi_X)
})

test_that("family = 'zib' warns when no direct estimate is 0", {
  env <- new.env()
  local_fake_backend(env)
  d <- sim_zib_df()
  d$y[!is.na(d$y) & d$y == 0] <- 0.01
  expect_warning(
    hb_area(y ~ x, data = d, family = "zib", trials = "n", engine = "jax", print_result = FALSE),
    "prior only"
  )
})

test_that("the MCMC summary names the zero-inflation coefficients after zi_formula", {
  fit_py <- list(diagnostics = list(
    parameter = list("sigma2_u", "zi[1]", "zi[2]", "beta[1]", "beta[2]", "hb[1]"),
    mean = 1:6, sd = 1:6, rhat = rep(1, 6), ess_bulk = rep(400, 6), ess_tail = rep(400, 6)
  ))
  tab <- .mcmc_summary(fit_py, c("(Intercept)", "x"), 2, zi_names = c("(Intercept)", "z"))$table
  expect_equal(tab$parameter, c("sigma2_u", "zi_(Intercept)", "zi_z", "(Intercept)", "x", "hb[1]"))
  # without zi_names (other families) zi[k] is left as it is
  expect_equal(.mcmc_summary(fit_py, c("(Intercept)", "x"), 2)$table$parameter[2], "zi[1]")
  expect_identical(.benchmark_type_for_family("zib"), "logit")
})

test_that("the zero-inflated binomial log-likelihood and theta draws follow the model", {
  skip_if_no_numpyro()
  py <- reticulate::import_from_path("hb_area_numpyro", system.file("python", package = "fastsae"))
  np <- reticulate::import("numpy", convert = FALSE)
  sp <- reticulate::import("scipy.special", convert = FALSE)
  y <- c(0, 0, 3, 2.7, 0)
  n <- c(10, 25.5, 12, 8.3, 40)
  eta_p <- c(-2, -4, -1, 0.5, -9)
  eta_pi <- c(-1, 2, -3, -0.2, -11)
  p <- plogis(eta_p)
  pz <- plogis(eta_pi)
  # binomial density extended to real y and n with lgamma, as INLA's xbinomial
  xb <- lgamma(n + 1) - lgamma(y + 1) - lgamma(n - y + 1) + y * log(p) + (n - y) * log1p(-p)
  p0 <- pz + (1 - pz) * (1 - p)^n
  ref_ll <- ifelse(y == 0, log(p0), log1p(-pz) + xb)
  terms <- reticulate::py_to_r(py$zib_log_terms(np$array(y), np$array(n), np$array(eta_p), np$array(eta_pi), sp$gammaln))
  expect_equal(as.numeric(reticulate::py_to_r(terms[[1]])), ref_ll, tolerance = 1e-10)
  # P(structural zero | y) = pi / P(y = 0) at 0, impossible above 0
  ps <- exp(as.numeric(reticulate::py_to_r(terms[[2]])))
  expect_equal(ps, ifelse(y == 0, pz / p0, 0), tolerance = 1e-10)

  # theta = (1 - s) p: s drawn with P(s = 1 | y) for sampled rows, pi for the others
  S <- 20000
  pm <- matrix(c(0.1, 0.2, 0.3), S, 3, byrow = TRUE)
  pim <- matrix(c(0.4, 0.4, 0.25), S, 3, byrow = TRUE)
  out <- reticulate::py_to_r(py$zib_theta_draws(
    np$array(pm), np$array(pim), np$array(c(0, 4)), np$array(c(10, 10)), np$array(c(0L, 1L)),
    np$random$default_rng(1L), sp$gammaln
  ))
  th <- as.matrix(reticulate::py_to_r(out[[1]]))
  prob <- as.matrix(reticulate::py_to_r(out[[2]]))
  ps1 <- 0.4 / (0.4 + 0.6 * 0.9^10)
  expect_equal(prob[1, ], c(ps1, 0, 0.25), tolerance = 1e-10)
  expect_true(all(th[, 2] == 0.2))
  expect_true(all(th %in% c(0, 0.1, 0.2, 0.3)))
  expect_equal(colMeans(th == 0)[c(1, 3)], c(ps1, 0.25), tolerance = 0.02)
})

test_that("engine = 'jax' fits the zero-inflated binomial model end to end", {
  skip_if_no_numpyro()
  d <- sim_zib_df(D = 150)
  obs <- !is.na(d$y)
  fit <- quiet_mcmc(hb_area(y ~ x,
    data = d, domain = "area", family = "zib", trials = "n", zi_formula = ~z,
    engine = jax_eng, print_result = FALSE
  ))
  h <- fit$df_hb
  zc <- fit$zi_estcoef
  # the coefficients of logit(pi) are recovered (truth -1.5, 1.5)
  expect_true(zc["(Intercept)", "ci_lower"] < -1.5 && -1.5 < zc["(Intercept)", "ci_upper"])
  expect_true(zc["z", "ci_lower"] < 1.5 && 1.5 < zc["z", "ci_upper"])
  expect_true(all(h$hb >= 0 & h$hb <= 1))
  expect_true(all(h$prob_struct[obs & d$y > 0] == 0))
  expect_true(all(h$prob_struct[obs & d$y == 0] > 0))
  # unsampled rows: P(s = 1) = pi, and E(theta) = E((1 - pi) p) is below p
  expect_equal(h$prob_struct[!obs], h$pi[!obs], tolerance = 1e-6)
  expect_true(all(h$hb[!obs] < h$p[!obs]))
  expect_equal(h$hb[!obs], (1 - h$pi[!obs]) * h$p[!obs], tolerance = 0.15)
  # structural zeros have a higher posterior probability than sampling zeros
  zero <- obs & d$y == 0
  expect_gt(mean(h$prob_struct[zero & d$s == 1]), mean(h$prob_struct[zero & d$s == 0]))
  expect_true(all(c("zi_(Intercept)", "zi_z") %in% fit$mcmc_diagnostics$parameter))
  expect_true(all(c("zi_(Intercept)", "zi_z") %in% dimnames(fit$trace)$parameter))
  expect_true(all(is.finite(fit$goodness)))
  expect_lt(fit$estcoef["x", "ci_lower"], 0.6)
  expect_gt(fit$estcoef["x", "ci_upper"], 0.6)

  # same seed, same draws of s
  fit2 <- quiet_mcmc(hb_area(y ~ x,
    data = d, domain = "area", family = "zib", trials = "n", zi_formula = ~z,
    engine = jax_eng, print_result = FALSE
  ))
  expect_equal(fit2$df_hb$hb, h$hb)

  # posterior self-benchmarking on the logit scale
  fit_bm <- quiet_mcmc(hb_area(y ~ x,
    data = d, domain = "area", family = "zib", trials = "n",
    engine = jax_eng, self_benchmark = TRUE, benchmark_weight = "n", print_result = FALSE
  ))
  expect_equal(fit_bm$benchmark_summary$discrepancy, 0, tolerance = 1e-6)
})

test_that("engine = 'jax' fits a zib model with a BYM2 effect", {
  skip_if_no_numpyro()
  d <- sim_zib_df(D = 40, n_oos = 3)
  fit <- quiet_mcmc(hb_area(y ~ x,
    data = d, domain = "area", family = "zib", trials = "n",
    spatial = "bym2", W = chain_W(40), engine = jax_eng, print_result = FALSE
  ))
  expect_false(is.null(fit$phi))
  expect_true(all(fit$df_hb$hb >= 0 & fit$df_hb$hb <= 1))
  expect_equal(rownames(fit$zi_estcoef), "(Intercept)")
})

test_that("the zib linear predictor is not cut off at -8 for rare outcomes", {
  # logit(p) near -9 (p = 0.01%, e.g. extreme poverty): the [-8, 8] bound of the
  # binomial and beta families held every draw at p >= plogis(-8)
  skip_if_no_numpyro()
  set.seed(4)
  D <- 80
  n <- runif(D, 3000, 6000)
  x <- rnorm(D)
  p <- plogis(-9.2 + 0.3 * x)
  d <- data.frame(area = seq_len(D), x = x, n = n, y = rbinom(D, round(n), p) / round(n))
  fit <- quiet_mcmc(hb_area(y ~ x,
    data = d, domain = "area", family = "zib", trials = "n", engine = jax_eng, print_result = FALSE
  ))
  # with the bound, logit(p) sat at -8 in every draw and the intercept drifted to about -40
  b0 <- fit$estcoef["(Intercept)", "beta"]
  expect_true(b0 > -10.5 && b0 < -8.5)
  expect_lt(mean(fit$df_hb$linear_pred), -8.5)
  expect_lt(stats::median(fit$df_hb$p), stats::plogis(-8))
})
