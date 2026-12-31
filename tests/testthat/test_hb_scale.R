# scale = TRUE (default) of hb_area(), hb_unit() and hb_twofold(): the estimates do not
# depend on the units of the response and of the covariates. The jax_engine() counterpart is
# test_hb_scale_engine.R.

# Fay-Herriot data in thousands of a currency, with a covariate of SD about 1 (x), a
# proportion with a small SD (p), a dummy (g) and three unsampled areas
scale_area_data <- function(m = 40, seed = 11) {
  set.seed(seed)
  d <- data.frame(
    area = seq_len(m), x = rnorm(m, 2), p = 0.2 + 0.01 * rnorm(m),
    g = factor(rep(c("rural", "urban"), length.out = m)), vardir = runif(m, 0.2, 0.8)
  )
  d$y <- 10 + 1.5 * d$x + 80 * (d$p - 0.2) + 0.5 * (d$g == "urban") + rnorm(m, 0, 0.8) +
    rnorm(m, 0, sqrt(d$vardir))
  d$y[1:3] <- NA
  d
}

# the same data with the response in 1/k of its unit
rescale_y <- function(d, k) transform(d, y = k * y, vardir = k^2 * vardir)

# df_hb of a fit to the response k * y, back in the unit of y
in_unit <- function(df, k) {
  lin <- intersect(c(
    "y", "hb", "linear_pred", "sd", "ci_lower", "ci_upper", "sample_mean", "random_effect",
    "random_effect_area", "random_effect_subarea", "estimated_total", "hb_area", "sd_area",
    "ci_lower_area", "ci_upper_area"
  ), names(df))
  sq <- intersect(c("mse", "vardir", "mse_area"), names(df))
  df[lin] <- df[lin] / k
  df[sq] <- df[sq] / k^2
  df
}

test_that("hb_area() gives the same results in any unit of the response", {
  skip_if_no_inla()
  d <- scale_area_data()
  fit <- function(k) {
    hb_area(y ~ x + g, data = rescale_y(d, k), vardir = "vardir", domain = "area", print_result = FALSE)
  }
  ref <- fit(1)
  for (k in c(1e-3, 1e6)) {
    expect_no_warning(big <- fit(k))
    expect_true(big$convergence)
    expect_equal(in_unit(big$df_hb, k), ref$df_hb, tolerance = 1e-3)
    expect_equal(big$estcoef$beta / k, ref$estcoef$beta, tolerance = 1e-3)
    expect_equal(big$estcoef$std.error / k, ref$estcoef$std.error, tolerance = 1e-3)
    expect_equal(big$random_effect_var / k^2, ref$random_effect_var, tolerance = 1e-3)
    # the criteria change by the Jacobian of the unit only
    n <- sum(!is.na(d$y))
    expect_equal(big$goodness[["DIC"]] - 2 * n * log(k), ref$goodness[["DIC"]], tolerance = 1e-3)
    expect_equal(big$goodness[["WAIC"]] - 2 * n * log(k), ref$goodness[["WAIC"]], tolerance = 1e-3)
    expect_equal(big$goodness[["pD"]], ref$goodness[["pD"]], tolerance = 1e-3)
    expect_equal(big$fit$cpo$cpo * k, ref$fit$cpo$cpo, tolerance = 1e-3)
    # the INLA object is in the unit of the data as well
    expect_equal(big$fit$summary.fixed$mean / k, ref$fit$summary.fixed$mean, tolerance = 1e-3)
    expect_equal(big$fit$summary.hyperpar$mean * k^2, ref$fit$summary.hyperpar$mean, tolerance = 1e-3)
  }
  expect_gt(ref$random_effect_var, 0.1)
  expect_equal(ref$scaling$y, sd(d$y, na.rm = TRUE))
  expect_equal(ref$scaling$x, c(x = sd(d$x[-(1:3)]), gurban = 1))
})

test_that("hb_area() gives the same results in any unit of a covariate", {
  skip_if_no_inla()
  d <- scale_area_data()
  d$n <- 60
  d$cases <- c(NA, NA, NA, stats::rbinom(37, 60, stats::plogis(-1 + 0.5 * (d$x[-(1:3)] - 2))))
  gauss <- function(k) hb_area(y ~ p + g, data = transform(d, p = k * p), vardir = "vardir", print_result = FALSE)
  # INLA's mode search was up to 0.16 posterior SD off for these families with SD(x) of 1e4
  binom <- function(k) {
    hb_area(cases ~ x, data = transform(d, x = k * x), family = "binomial", trials = "n", print_result = FALSE)
  }
  for (fit in list(gauss, binom)) {
    ref <- fit(1)
    for (k in c(1e-3, 1e5)) {
      other <- fit(k)
      expect_equal(other$df_hb$hb, ref$df_hb$hb, tolerance = 1e-3)
      expect_equal(other$df_hb$sd, ref$df_hb$sd, tolerance = 2e-3)
      expect_equal(other$estcoef$beta[2] * k, ref$estcoef$beta[2], tolerance = 1e-3)
      expect_equal(other$random_effect_var, ref$random_effect_var, tolerance = 2e-3)
    }
  }
  # the slope of the proportion is not shrunk to 0: close to the EBLUP
  fh <- eblup_fh(y ~ p + g, data = d, vardir = "vardir", print_result = FALSE)
  expect_equal(gauss(1)$estcoef$beta[2], fh$estcoef$beta[2], tolerance = 0.02)
})

test_that("the residual variance, measurement error and BYM2 terms are back in the unit of the data", {
  skip_if_no_inla()
  d <- sim_me_df(D = 40, seed = 2)
  k <- 1e5
  d_k <- transform(d, y = k * y, vardir = k^2 * vardir, w = 1e-3 * w, vx = 1e-6 * vx)

  # no vardir: the residual SD is estimated. One observation per area hardly tells it from
  # the area SD, and even identical calls of INLA differ by up to 0.4 posterior SD
  f1 <- hb_area(y ~ z, data = d, print_result = FALSE)
  f2 <- hb_area(y ~ z, data = d_k, print_result = FALSE)
  expect_equal(f2$hyperpar$mean * k^2, f1$hyperpar$mean, tolerance = 0.15)
  expect_equal(f2$df_hb$hb / k, f1$df_hb$hb, tolerance = 0.05)

  # covariate with measurement error
  m1 <- hb_area(y ~ w + z, data = d, vardir = "vardir", var_x = c(w = "vx"), print_result = FALSE)
  m2 <- hb_area(y ~ w + z, data = d_k, vardir = "vardir", var_x = c(w = "vx"), print_result = FALSE)
  expect_equal(m2$df_hb$hb / k, m1$df_hb$hb, tolerance = 1e-3)
  expect_equal(m2$estcoef["w", "beta"] / k * 1e-3, m1$estcoef["w", "beta"], tolerance = 1e-3)
  expect_equal(m2$measurement_error$mu_x * 1e3, m1$measurement_error$mu_x, tolerance = 1e-3)
  expect_equal(m2$hyperpar["MEC beta for w", "mean"], m2$estcoef["w", "beta"])

  # BYM2: the second half of the field is the unit-variance spatial part, without a unit
  data("mys", package = "fastsae")
  data("mys_proxmat", package = "fastsae")
  bym2 <- function(k) {
    hb_area(y ~ x1, data = rescale_y(mys, k), vardir = "vardir", spatial = "bym2", W = mys_proxmat, print_result = FALSE)
  }
  b1 <- bym2(1)
  b2 <- bym2(1e4)
  expect_equal(in_unit(b2$df_hb, 1e4), b1$df_hb, tolerance = 5e-3)
  expect_equal(b2$phi, b1$phi, tolerance = 0.01)
  n <- nrow(mys)
  r1 <- b1$fit$summary.random[[1]]$sd
  r2 <- b2$fit$summary.random[[1]]$sd
  expect_equal(r2[1:n] / 1e4, r1[1:n], tolerance = 0.01)
  expect_equal(r2[n + 1:n], r1[n + 1:n], tolerance = 0.01)
})

test_that("hb_unit() and hb_twofold() give the same results in any unit", {
  skip_if_no_inla()
  data("cornsoybean", package = "fastsae")
  data("cornsoybeanmeans", package = "fastsae")
  pop <- stats::setNames(
    cornsoybeanmeans[c("CountyIndex", "PopnSegments", "MeanCornPixPerSeg", "MeanSoyBeansPixPerSeg")],
    c("County", "N", "CornPix", "SoyBeansPix")
  )
  unit <- function(k, kx) {
    hb_unit(CornHec ~ CornPix + SoyBeansPix,
      unit_data = transform(cornsoybean, CornHec = k * CornHec, CornPix = kx * CornPix),
      Xpop = transform(pop, CornPix = kx * CornPix), domain_var = "County", popsize_var = "N",
      print_result = FALSE
    )
  }
  u1 <- unit(1, 1)
  u2 <- unit(1e4, 1e-5)
  # REML starting values and INLA's classic mode: small numerical differences
  expect_equal(in_unit(u2$df_hb, 1e4), u1$df_hb, tolerance = 0.01)
  expect_equal(u2$residual_var / 1e8, u1$residual_var, tolerance = 0.01)
  expect_equal(u2$random_effect_var / 1e8, u1$random_effect_var, tolerance = 0.02)
  expect_equal(u2$estcoef$beta * c(1, 1e-5, 1) / 1e4, u1$estcoef$beta, tolerance = 0.01)
  expect_named(u1$scaling$x, c("CornPix", "SoyBeansPix"))

  set.seed(5)
  s <- data.frame(area = rep(1:12, each = 3), sub = 1:36, x = rnorm(36), vardir = runif(36, 0.2, 0.6))
  s$y <- 5 + 1.2 * s$x + rnorm(12)[s$area] + rnorm(36, 0, 0.6) + rnorm(36, 0, sqrt(s$vardir))
  two <- function(k, kx) {
    hb_twofold(y ~ x,
      data = transform(rescale_y(s, k), x = kx * x), vardir = "vardir", domain = "area", subarea = "sub",
      print_result = FALSE
    )
  }
  t1 <- two(1, 1)
  t2 <- two(1e6, 1e-3)
  expect_equal(in_unit(t2$df_hb, 1e6), t1$df_hb, tolerance = 2e-3)
  expect_equal(in_unit(t2$df_area, 1e6), t1$df_area, tolerance = 2e-3)
  expect_equal(t2$random_effect_var / 1e12, t1$random_effect_var, tolerance = 5e-3)
})

test_that("benchmarking works in any unit", {
  skip_if_no_inla()
  skip_if_not_installed("sn")
  d <- scale_area_data()
  k <- 1e6
  for (method in c("posterior", "wfq")) {
    fit <- function(k) {
      hb_area(y ~ x,
        data = rescale_y(d, k), vardir = "vardir", self_benchmark = TRUE, benchmark_method = method,
        engine = inla_engine(draws = 300), print_result = FALSE
      )
    }
    f1 <- fit(1)
    f2 <- fit(k)
    expect_equal(f2$df_hb$hb / k, f1$df_hb$hb, tolerance = 1e-3)
    # "posterior" takes the SD from 300 draws
    expect_equal(f2$df_hb$sd / k, f1$df_hb$sd, tolerance = if (method == "posterior") 0.05 else 5e-3)
    expect_lt(max(abs(f2$benchmark_summary$discrepancy)) / k, 1e-3)
  }
  # benchmark_sae() draws from the INLA fit
  post <- function(k) {
    f <- hb_area(y ~ x, data = rescale_y(d, k), vardir = "vardir", print_result = FALSE)
    benchmark_sae(f, target = 13 * k, method = "optimal", print_result = FALSE)
  }
  expect_equal(in_unit(post(k)$df_hb, k)$hb, post(1)$df_hb$hb, tolerance = 5e-3)
})

test_that("priors given by the user stay in the unit of the data", {
  skip_if_no_inla()
  d <- scale_area_data()
  own <- list(
    list(prior = "pc.prec", param = c(1.5, 0.05)),
    list(prior = "loggamma", param = c(2, 1)),
    list(prior = "gaussian", param = c(1, 2)),
    list(prior = "logtnormal", param = c(0, 1)),
    list(prior = paste0("expression: a = 2; b = 1; prec = exp(theta); return(a * theta - b * prec);")),
    list(prior = {
      th <- seq(-10, 10, length.out = 101)
      paste("table:", paste(c(th, stats::dnorm(th, 1, 1, log = TRUE)), collapse = " "))
    }),
    list(initial = log(1 / 0.5^2), fixed = TRUE)
  )
  beta_prior <- list(mean = list(x = 1, default = 0), prec = 4, mean.intercept = 8, prec.intercept = 0.01)
  for (pr in own) {
    fit <- function(scale) {
      hb_area(y ~ x + g,
        data = d, vardir = "vardir", scale = scale, print_result = FALSE,
        engine = inla_engine(prior_prec = pr, control.fixed = beta_prior)
      )
    }
    on <- fit(TRUE)
    off <- fit(FALSE)
    expect_equal(on$df_hb$hb, off$df_hb$hb, tolerance = 1e-3)
    expect_equal(on$df_hb$sd, off$df_hb$sd, tolerance = 5e-3)
    expect_equal(on$estcoef$beta, off$estcoef$beta, tolerance = 5e-3)
    if (!isTRUE(pr$fixed)) expect_equal(on$random_effect_var, off$random_effect_var, tolerance = 0.01)
    # same model, so the same marginal likelihood
    expect_equal(on$fit$mlik[1], off$fit$mlik[1], tolerance = 1e-3)
  }
  # the residual precision
  fit <- function(scale) {
    hb_area(y ~ x,
      data = d, scale = scale, print_result = FALSE,
      engine = inla_engine(
        prior_prec = own[[2]], control.fixed = beta_prior,
        control.family = list(hyper = list(prec = list(prior = "loggamma", param = c(3, 2))))
      )
    )
  }
  expect_equal(fit(TRUE)$hyperpar$mean, fit(FALSE)$hyperpar$mean, tolerance = 0.01)
})

test_that("a fit without marginals is converted as well", {
  skip_if_no_inla()
  d <- scale_area_data()
  fit <- function(k) {
    hb_area(y ~ x,
      data = rescale_y(d, k), vardir = "vardir", print_result = FALSE,
      engine = inla_engine(control.compute = list(return.marginals = FALSE))
    )
  }
  expect_equal(in_unit(fit(1e5)$df_hb, 1e5), fit(1)$df_hb, tolerance = 1e-3)
})

test_that("an offset of inla_engine() is in the unit of the response", {
  skip_if_no_inla()
  d <- scale_area_data()
  fit <- function(k, scale = TRUE) {
    hb_area(y ~ x,
      data = rescale_y(d, k), vardir = "vardir", scale = scale, print_result = FALSE,
      engine = inla_engine(offset = k * d$area / 10)
    )
  }
  ref <- fit(1, scale = FALSE)
  expect_equal(fit(1)$df_hb$hb, ref$df_hb$hb, tolerance = 1e-3)
  expect_equal(fit(1e5)$df_hb$hb / 1e5, ref$df_hb$hb, tolerance = 1e-3)
  expect_equal(fit(1e5)$estcoef$beta / 1e5, ref$estcoef$beta, tolerance = 5e-3)
})

test_that("a prior that cannot be put in the unit of the scaled response stops with a hint", {
  skip_if_not_installed("INLA")
  d <- scale_area_data()
  fit <- function(prior, ...) {
    hb_area(y ~ x, data = d, vardir = "vardir", engine = inla_engine(prior_prec = prior), print_result = FALSE, ...)
  }
  expect_error(fit(list(prior = "pc.gamma", param = 7)), "scale = FALSE")
  expect_error(fit(list(prior = "loggamma")), "scale = FALSE")
  expect_error(fit(list(initial = 2)), "scale = FALSE")
  expect_error(
    hb_area(y ~ x, data = d, vardir = "vardir", engine = inla_engine(control.mode = list(theta = 1)), print_result = FALSE),
    "scale = FALSE"
  )
  expect_error(hb_area(y ~ x, data = d, vardir = "vardir", scale = NA), "scale")
  expect_error(hb_unit(y ~ x, d, d, "area", scale = "yes"), "scale")
  expect_error(hb_twofold(y ~ x, data = d, vardir = "vardir", domain = "area", scale = 1), "scale")
})

test_that("precision priors move with the unit of the response", {
  # density of theta = log(precision) from INLA's own definitions
  s <- 250
  same <- function(prior, logdens) {
    out <- .scale_prec_prior(prior, s, "prior_prec")
    theta <- seq(-6, 6, by = 0.5)
    expect_equal(logdens(out, theta + 2 * log(s)), logdens(prior, theta))
  }
  same(list(prior = "loggamma", param = c(2, 3)), function(p, th) {
    stats::dgamma(exp(th), p$param[1], p$param[2], log = TRUE) + th
  })
  same(list(prior = "pc.prec", param = c(2, 0.05)), function(p, th) {
    stats::dexp(exp(-th / 2), -log(p$param[2]) / p$param[1], log = TRUE) - th / 2
  })
  same(list(prior = "normal", param = c(1, 2)), function(p, th) stats::dnorm(th, p$param[1], 1 / sqrt(p$param[2]), log = TRUE))
  same(list(prior = "logtgaussian", param = c(0.5, 2)), function(p, th) {
    stats::dnorm(exp(-th / 2), p$param[1], 1 / sqrt(p$param[2]), log = TRUE) - th / 2 -
      stats::pnorm(p$param[1] * sqrt(p$param[2]), log.p = TRUE)
  })
  same(.half_normal_prec(40), function(p, theta) {
    body <- sub("^expression:", "", p$prior)
    body <- sub("return\\((.*)\\)$", "\\1", body)
    eval(parse(text = body), list(theta = theta))
  })
  flat <- list(prior = "flat", param = numeric())
  expect_identical(.scale_prec_prior(flat, s, "prior_prec"), flat)
  expect_equal(.scale_prec_prior(list(initial = 1, fixed = TRUE), s, "prior_prec")$initial, 1 + 2 * log(s))
  init <- .scale_prec_prior(list(prior = "loggamma", param = c(1, 1), initial = 2), s, "prior_prec")
  expect_equal(init$initial, 2 + 2 * log(s))
  # INLA's default initial value of a fixed precision
  expect_equal(.scale_prec_prior(list(fixed = TRUE), s, "prior_prec")$initial, 4 + 2 * log(s))
  expect_null(.scale_prec_prior(NULL, s, "prior_prec"))
  expect_identical(.scale_prec_prior(list(prior = "pc.gamma", param = 7), 1, "prior_prec")$prior, "pc.gamma")
})

test_that("covariate scales: SD of numeric columns, range of two-valued ones", {
  d <- data.frame(
    y = c(3, 1, 4, 1, 5, NA), x = c(1, 2, 4, 8, 16, 1000), pct = c(0, 100, 0, 100, 0, 0),
    g = factor(c("a", "b", "c", "a", "b", "c")), one = 7
  )
  sc <- function(f, ...) {
    mf <- stats::model.frame(f, d, na.action = stats::na.pass)
    .hb_scaling(TRUE, stats::model.response(mf), stats::model.matrix(f, mf), ...)
  }
  out <- sc(y ~ x + pct + g + x:pct + one, family = "gaussian")
  expect_equal(out$y, sd(d$y, na.rm = TRUE))
  # sampled rows only: the 1000 of the unsampled area does not count
  expect_equal(out$x, c(x = sd(d$x[1:5]), pct = 100, gb = 1, gc = 1, one = 1, `x:pct` = sd((d$x * d$pct)[1:5])))
  expect_equal(sc(y ~ x, family = "poisson")$y, 1)
  off <- .hb_scaling(FALSE, d$y, stats::model.matrix(~x, d), "gaussian")
  expect_identical(off, list(y = 1, x = c(x = 1)))
  expect_null(.inla_design(FALSE, stats::model.matrix(~x, d), off))
})

test_that("scale = FALSE is INLA's default prior on the coefficients in the unit of the data", {
  skip_if_no_inla()
  d <- scale_area_data()
  fit <- hb_area(y ~ p, data = d, vardir = "vardir", scale = FALSE, print_result = FALSE)
  ref <- INLA::inla(y ~ p + f(area, model = "iid", hyper = list(prec = fit$engine_spec$prior_prec)),
    data = d, scale = 1 / d$vardir, control.family = list(hyper = list(prec = list(initial = 0, fixed = TRUE))),
    control.predictor = list(compute = TRUE), control.inla = list(strategy = "laplace"), inla.mode = "classic"
  )
  expect_equal(fit$df_hb$hb, ref$summary.fitted.values$mean, tolerance = 1e-3)
  expect_equal(fit$estcoef$beta, ref$summary.fixed$mean, tolerance = 1e-3)
  expect_identical(fit$scaling, list(y = 1, x = c(p = 1)))
})

test_that("a transformed response is the response of the INLA model", {
  skip_if_no_inla()
  d <- scale_area_data()
  d$ly <- d$y / 5
  d$ey <- exp(d$ly)
  a <- hb_area(ly ~ x, data = d, vardir = "vardir", print_result = FALSE)
  b <- hb_area(log(ey) ~ x, data = d, vardir = "vardir", print_result = FALSE)
  expect_equal(b$df_hb$y, a$df_hb$y)
  expect_equal(b$df_hb$hb, a$df_hb$hb, tolerance = 1e-3)
  expect_equal(b$df_hb$sd, a$df_hb$sd, tolerance = 1e-3)
  w <- function(f) hb_area(f, data = d, vardir = "vardir", self_benchmark = TRUE, benchmark_target = 3, benchmark_method = "wfq", print_result = FALSE)
  expect_equal(w(log(ey) ~ x)$df_hb$hb, w(ly ~ x)$df_hb$hb, tolerance = 1e-4)
})

test_that("the fixed effects are those of the formula: no intercept, transformations, interactions", {
  skip_if_no_inla()
  d <- scale_area_data()
  d$z <- 1 + (d$area * 7) %% 11
  d$sub <- d$area
  d$reg <- rep(1:10, 4)
  for (sc in c(TRUE, FALSE)) {
    # `0 + x` had an intercept with inla_engine()
    expect_named(coef(hb_area(y ~ 0 + x, data = d, vardir = "vardir", scale = sc, print_result = FALSE)), "x")
    expect_named(
      coef(hb_twofold(y ~ 0 + g, data = d, vardir = "vardir", domain = "reg", subarea = "sub", scale = sc, print_result = FALSE)),
      c("grural", "gurban")
    )
  }
  fit <- hb_area(y ~ poly(x, 2) + log(z):g, data = d, vardir = "vardir", print_result = FALSE)
  expect_named(coef(fit), c("(Intercept)", "poly(x, 2)1", "poly(x, 2)2", "log(z):grural", "log(z):gurban"))
  # hb_twofold() stopped inside INLA on these
  two <- hb_twofold(y ~ log(z) * g, data = d, vardir = "vardir", domain = "reg", subarea = "sub", print_result = FALSE)
  eb <- eblup_twofold(y ~ log(z) * g, data = d, vardir = "vardir", domain = "reg", subarea = "sub", print_result = FALSE)
  expect_named(coef(two), c("(Intercept)", "log(z)", "gurban", "log(z):gurban"))
  expect_equal(unname(coef(two)), eb$estcoef$beta, tolerance = 0.05)
  expect_identical(names(two$fit$marginals.fixed), rownames(two$fit$summary.fixed))
})
