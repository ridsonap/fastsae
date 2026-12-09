library(testthat)
library(fastsae)

test_that("hb_twofold works for Gaussian two-fold model and matches eblup_twofold", {
  skip_if_not_installed("INLA")

  set.seed(42)
  m <- 12
  dat <- do.call(rbind, lapply(seq_len(m), function(d) {
    nd <- sample(2:4, 1)
    data.frame(
      area = paste0("Area_", d),
      subarea = paste0("Area_", d, "_sub", seq_len(nd)),
      x1 = stats::rnorm(nd),
      vardir = stats::runif(nd, 0.2, 0.8)
    )
  }))
  dat$y <- 1 + 1.5 * dat$x1 + stats::rnorm(m)[as.integer(factor(dat$area))] +
    stats::rnorm(nrow(dat), sd = 0.4) + stats::rnorm(nrow(dat), sd = sqrt(dat$vardir))

  # Fit EBLUP Twofold
  fit_eblup <- eblup_twofold(y ~ x1,
    vardir = "vardir", domain = "area", subarea = "subarea",
    data = dat, print_result = FALSE
  )

  # Fit HB Twofold
  fit_hb <- hb_twofold(y ~ x1,
    vardir = "vardir", domain = "area", subarea = "subarea",
    data = dat, print_result = FALSE
  )

  expect_s3_class(fit_hb, "fastsae_hb_twofold")
  expect_s3_class(fit_hb, "fastsae_hb")
  expect_s3_class(fit_hb, "fastsae")

  # Sub-area columns
  expected_cols_sub <- c(
    "domain", "subarea", "y", "hb", "linear_pred", "vardir", "sd", "mse",
    "rse", "ci_lower", "ci_upper", "random_effect_area", "random_effect_subarea"
  )
  expect_true(all(expected_cols_sub %in% names(fit_hb$df_hb)))
  expect_equal(nrow(fit_hb$df_hb), nrow(dat))

  # Area columns
  expected_cols_area <- c(
    "domain", "hb_area", "sd_area", "mse_area", "rse_area",
    "ci_lower_area", "ci_upper_area", "n_subareas"
  )
  expect_true(all(expected_cols_area %in% names(fit_hb$df_area)))
  expect_equal(nrow(fit_hb$df_area), m)

  # High correlation with frequentist EBLUP
  r_val <- stats::cor(fit_eblup$df_eblup$eblup, fit_hb$df_hb$hb)
  expect_gt(r_val, 0.90)

  # Fixed effect coefficients consistent
  expect_equal(nrow(fit_hb$estcoef), 2)
  expect_lt(abs(fit_hb$estcoef["x1", "beta"] - fit_eblup$estcoef["x1", "beta"]), 0.15)

  # Variance components
  s2 <- fit_hb$random_effect_var
  expect_named(s2, c("sigma2_v", "sigma2_u"))
  expect_true(!is.na(s2[["sigma2_v"]]))
  expect_gt(s2[["sigma2_v"]], 0)

  # Methods
  expect_length(coef(fit_hb), 2)
  expect_equal(fitted(fit_hb), fit_hb$df_hb$hb)
  expect_equal(residuals(fit_hb), fit_hb$df_hb$y - fit_hb$df_hb$hb)
  expect_s3_class(summary(fit_hb), "summary.fastsae")
})

test_that("hb_twofold handles unsampled subareas with synthetic prediction", {
  skip_if_not_installed("INLA")

  set.seed(11)
  m <- 8
  dat <- do.call(rbind, lapply(seq_len(m), function(d) {
    nd <- sample(2:4, 1)
    data.frame(
      area = d,
      subarea = paste0(d, "-", seq_len(nd)),
      x1 = stats::rnorm(nd),
      vardir = stats::runif(nd, 0.2, 0.8)
    )
  }))
  dat$y <- 1 + 1.2 * dat$x1 + stats::rnorm(m)[dat$area] +
    stats::rnorm(nrow(dat), sd = sqrt(dat$vardir))
  dat$y[c(3, 8)] <- NA_real_

  fit_sub <- hb_twofold(y ~ x1,
    vardir = "vardir", domain = "area", subarea = "subarea",
    data = dat, print_result = FALSE
  )

  expect_true(all(is.finite(fit_sub$df_hb$hb)))
  expect_true(all(is.finite(fit_sub$df_hb$sd)))
  expect_false(is.na(fit_sub$df_hb$hb[3]))
  expect_false(is.na(fit_sub$df_hb$hb[8]))
  expect_true(is.na(fit_sub$df_hb$y[3]))
  expect_true(is.na(fit_sub$df_hb$y[8]))
})

test_that("hb_twofold computes area-level aggregates correctly", {
  skip_if_not_installed("INLA")

  set.seed(42)
  m <- 5
  dat <- do.call(rbind, lapply(seq_len(m), function(d) {
    nd <- 3
    data.frame(
      area = d,
      subarea = seq_len(nd),
      x1 = stats::rnorm(nd),
      vardir = rep(0.5, nd),
      w = c(0.2, 0.3, 0.5)
    )
  }))
  dat$y <- 2 + dat$x1 + stats::rnorm(nrow(dat), sd = sqrt(dat$vardir))

  fit_agg <- hb_twofold(y ~ x1,
    vardir = "vardir", domain = "area", subarea = "subarea",
    weight = "w", data = dat, print_result = FALSE
  )

  expect_equal(nrow(fit_agg$df_area), m)
  for (d in 1:m) {
    sub_hb <- fit_agg$df_hb$hb[fit_agg$df_hb$domain == d]
    sub_w <- dat$w[dat$area == d]
    expected_area_hb <- sum(sub_w * sub_hb) / sum(sub_w)
    expect_equal(fit_agg$df_area$hb_area[d], expected_area_hb, tolerance = 1e-6)
  }
})

test_that("hb_twofold works with spatial BYM2 structure on area level", {
  skip_if_not_installed("INLA")

  set.seed(42)
  m <- 6
  W <- matrix(0, m, m)
  for (i in 1:(m - 1)) {
    W[i, i + 1] <- 1
    W[i + 1, i] <- 1
  }
  rownames(W) <- colnames(W) <- paste0("Area_", 1:m)

  dat <- do.call(rbind, lapply(seq_len(m), function(d) {
    nd <- sample(2:4, 1)
    data.frame(
      area = paste0("Area_", d),
      subarea = seq_len(nd),
      x1 = stats::rnorm(nd),
      vardir = stats::runif(nd, 0.2, 0.8)
    )
  }))
  dat$y <- 1 + dat$x1 + stats::rnorm(nrow(dat), sd = sqrt(dat$vardir))

  fit_sp <- hb_twofold(y ~ x1,
    vardir = "vardir", domain = "area", subarea = "subarea",
    spatial = "bym2", W = W, data = dat, print_result = FALSE
  )

  expect_s3_class(fit_sp, "fastsae_hb_twofold")
  expect_equal(fit_sp$spatial, "bym2")
  expect_false(is.na(fit_sp$phi))
  expect_true(fit_sp$phi >= 0 && fit_sp$phi <= 1)
})

test_that("hb_twofold works for Binomial and Poisson response models", {
  skip_if_not_installed("INLA")

  set.seed(123)
  m <- 6
  dat <- do.call(rbind, lapply(seq_len(m), function(d) {
    nd <- 3
    data.frame(
      area = d,
      subarea = seq_len(nd),
      x1 = stats::rnorm(nd),
      n_trials = sample(50:100, nd, replace = TRUE),
      exposure = sample(100:200, nd, replace = TRUE)
    )
  }))

  # 1. Binomial
  p <- 1 / (1 + exp(-(-0.5 + 0.8 * dat$x1)))
  dat$y_bin <- stats::rbinom(nrow(dat), size = dat$n_trials, prob = p)

  fit_bin <- hb_twofold(y_bin ~ x1,
    domain = "area", subarea = "subarea",
    trials = "n_trials", family = "binomial", data = dat,
    print_result = FALSE
  )

  expect_s3_class(fit_bin, "fastsae_hb_twofold")
  expect_equal(fit_bin$family, "binomial")
  expect_true(all(fit_bin$df_hb$hb >= 0 & fit_bin$df_hb$hb <= 1))
  # direct estimates on the scale of hb (proportions), cases kept
  expect_equal(fit_bin$df_hb$y, dat$y_bin / dat$n_trials)
  expect_equal(fit_bin$df_hb$cases, dat$y_bin)

  # 2. Poisson
  lambda <- exp(0.2 + 0.5 * dat$x1)
  dat$y_pois <- stats::rpois(nrow(dat), lambda = dat$exposure * lambda)

  fit_pois <- hb_twofold(y_pois ~ x1,
    domain = "area", subarea = "subarea",
    exposure = "exposure", family = "poisson", data = dat,
    print_result = FALSE
  )

  expect_s3_class(fit_pois, "fastsae_hb_twofold")
  expect_equal(fit_pois$family, "poisson")
  expect_true(all(fit_pois$df_hb$hb >= 0))
  expect_equal(fit_pois$df_hb$y, dat$y_pois / dat$exposure)
  expect_equal(fit_pois$df_hb$count, dat$y_pois)
})

test_that("hb_twofold input validation throws informative errors", {
  skip_if_not_installed("INLA")

  dat <- data.frame(area = c(1, 1, 2), subarea = 1:3, y = 1:3, vardir = c(0.1, 0.2, 0.3))

  # Missing domain
  expect_error(hb_twofold(y ~ 1, vardir = "vardir", data = dat), "domain")

  # Missing vardir for Gaussian
  expect_error(hb_twofold(y ~ 1, domain = "area", data = dat), "vardir")

  # Spatial without W
  expect_error(hb_twofold(y ~ 1, vardir = "vardir", domain = "area", spatial = "bym2", data = dat), "Spatial weight")
})

test_that("hb_twofold agrees with eblup_twofold() and works with diagnose()", {
  skip_if_not_installed("INLA")

  set.seed(42)
  m <- 8
  dat <- do.call(rbind, lapply(seq_len(m), function(d) {
    nd <- sample(2:4, 1)
    data.frame(
      area = d,
      subarea = paste0(d, "-", seq_len(nd)),
      x1 = stats::rnorm(nd),
      vardir = stats::runif(nd, 0.2, 0.8)
    )
  }))
  dat$y <- 1 + 1.2 * dat$x1 + stats::rnorm(m)[dat$area] +
    stats::rnorm(nrow(dat), sd = sqrt(dat$vardir))

  fit_eblup <- eblup_twofold(y ~ x1,
    vardir = "vardir", domain = "area", subarea = "subarea",
    data = dat, print_result = FALSE
  )
  fit_hb <- hb_twofold(y ~ x1,
    vardir = "vardir", domain = "area", subarea = "subarea",
    data = dat, print_result = FALSE
  )

  # diagnose
  diag <- diagnose(fit_hb)
  expect_s3_class(diag, "fastsae_diagnose")

  # the HB and EBLUP estimates of the same subareas agree
  both <- merge(fit_eblup$df_eblup, fit_hb$df_hb, by = c("domain", "subarea"))
  expect_equal(nrow(both), nrow(dat))
  expect_gt(stats::cor(both$eblup, both$hb), 0.90)
})

test_that("hb_twofold handles besag spatial and subarea = NULL", {
  skip_if_not_installed("INLA")
  data("mys", package = "fastsae")
  data("mys_proxmat", package = "fastsae")

  # Create synthetic subarea data
  set.seed(42)
  dat <- do.call(rbind, lapply(seq_len(nrow(mys)), function(d) {
    nd <- 2
    data.frame(
      area = mys$area[d],
      x1 = mys$x1[d] + stats::rnorm(nd, 0, 0.1),
      vardir = stats::runif(nd, 0.2, 0.8),
      y = mys$y[d] + stats::rnorm(nd, 0, 0.2)
    )
  }))

  # 1. subarea = NULL and spatial = besag
  fit_besag <- hb_twofold(
    y ~ x1,
    vardir = "vardir",
    domain = "area",
    subarea = NULL,
    spatial = "besag",
    W = mys_knn,
    data = dat,
    print_result = FALSE
  )
  expect_s3_class(fit_besag, "fastsae_hb_twofold")
  expect_equal(fit_besag$spatial, "besag")
  expect_equal(nrow(fit_besag$df_hb), nrow(dat))
})

test_that("hb_twofold supports binomial, poisson, and fallback aggregation", {
  skip_if_not_installed("INLA")
  set.seed(42)
  dat_bin <- data.frame(
    area = rep(c("A1", "A2"), each = 3),
    subarea = paste0("sub_", 1:6),
    x = rnorm(6),
    n = c(50, 60, 40, 55, 65, 45),
    y = c(10, 15, 8, 12, 18, 9)
  )

  # Binomial with compute_area = TRUE
  fit_bin <- hb_twofold(
    y ~ x,
    domain = "area",
    subarea = "subarea",
    trials = "n",
    family = "binomial",
    data = dat_bin,
    compute_area = TRUE,
    engine = inla_engine(draws = 50),
    print_result = FALSE
  )
  expect_s3_class(fit_bin, "fastsae_hb_twofold")
  expect_true(!is.null(fit_bin$df_area))

  # Poisson with compute_area = TRUE
  dat_pois <- data.frame(
    area = rep(c("A1", "A2"), each = 3),
    subarea = paste0("sub_", 1:6),
    x = rnorm(6),
    y = c(3, 5, 2, 4, 6, 3)
  )
  fit_pois <- hb_twofold(
    y ~ x,
    domain = "area",
    subarea = "subarea",
    family = "poisson",
    data = dat_pois,
    compute_area = TRUE,
    engine = inla_engine(draws = 50),
    print_result = FALSE
  )
  expect_s3_class(fit_pois, "fastsae_hb_twofold")

  # Fallback aggregation when n_samples = 0
  dat_gauss <- data.frame(
    area = rep(c("A1", "A2"), each = 3),
    subarea = paste0("sub_", 1:6),
    x = rnorm(6),
    vardir = rep(0.5, 6),
    y = rnorm(6, 5, 1)
  )
  expect_output(
    fit_fallback <- hb_twofold(
      y ~ x,
      vardir = "vardir",
      domain = "area",
      subarea = "subarea",
      data = dat_gauss,
      compute_area = TRUE,
      engine = inla_engine(draws = 0),
      print_result = TRUE
    ),
    "Area-Level Aggregates"
  )
  expect_s3_class(fit_fallback, "fastsae_hb_twofold")
  expect_true(!is.null(fit_fallback$df_area))
})

test_that("hb_twofold handles INLA failure and fallback aggregation", {
  skip_if_not_installed("INLA")

  dat <- data.frame(
    area = rep(c("A1", "A2"), each = 3),
    subarea = paste0("sub_", 1:6),
    x = rnorm(6),
    vardir = rep(0.5, 6),
    y = exp(rnorm(6))
  )

  # 1. INLA error -> cli_abort (L296-299)
  testthat::with_mocked_bindings(
    inla = function(...) stop("Simulated INLA crash"),
    .package = "INLA",
    {
      expect_error(
        hb_twofold(
          y ~ x,
          vardir = "vardir",
          domain = "area",
          subarea = "subarea",
          data = dat,
          print_result = FALSE
        ),
        "Fitting two-fold model with INLA failed"
      )
    }
  )

  # 2. Fallback aggregation when n_samples=0 (L394 ps_ok=FALSE path)
  fit_fb <- hb_twofold(
    y ~ x,
    vardir = "vardir",
    domain = "area",
    subarea = "subarea",
    data = dat,
    engine = inla_engine(draws = 0),
    print_result = FALSE
  )
  expect_s3_class(fit_fb, "fastsae")
  expect_false(any(is.na(fit_fb$df_area$hb)))
})

test_that("Gaussian area aggregates are exact linear combinations, without posterior sampling", {
  skip_if_not_installed("INLA")
  set.seed(4)
  dat <- do.call(rbind, lapply(1:6, function(d) {
    data.frame(area = d, subarea = paste0(d, "_", 1:3), x = rnorm(3), w = runif(3, 1, 5))
  }))
  dat$vardir <- runif(nrow(dat), 0.5, 2)
  dat$y <- 5 + dat$x + rnorm(6)[dat$area] + rnorm(nrow(dat), sd = sqrt(dat$vardir))
  # inla.posterior.sample() runs once per hyperparameter configuration (143 here),
  # which made the default Gaussian fit take ~45 s
  local_mocked_bindings(.inla_draws = function(...) stop("no posterior sampling"))
  fit <- hb_twofold(y ~ x,
    vardir = "vardir", domain = "area", subarea = "subarea", weight = "w",
    data = dat, print_result = FALSE
  )
  lc <- fit$fit$summary.lincomb.derived
  expect_equal(nrow(lc), 6)
  expect_equal(fit$df_area$sd_area, lc$sd)
  expect_equal(fit$df_area$ci_lower_area, lc[["0.025quant"]])
  expect_equal(fit$df_area$ci_upper_area, lc[["0.975quant"]])
  # the area mean stays the weighted mean of the sub-area means, which INLA integrates
  # slightly differently from the linear combinations
  expect_equal(fit$df_area$hb_area, lc$mean, tolerance = 1e-4)
  # the area SD keeps the covariance the sub-areas share through the area effect: larger
  # than the SD of independent sub-areas
  w <- dat$w / ave(dat$w, dat$area, FUN = sum)
  sd_indep <- sqrt(tapply((w * fit$df_hb$sd)^2, dat$area, sum))
  expect_true(all(fit$df_area$sd_area > sd_indep))
})

sim_twofold_counts <- function() {
  set.seed(5)
  dat <- do.call(rbind, lapply(1:12, function(d) {
    data.frame(area = d, subarea = paste0(d, "_", 1:3), x = rnorm(3))
  }))
  dat$n <- 30L
  dat$y <- rbinom(nrow(dat), 30, plogis(-1 + 0.5 * dat$x + rnorm(12, sd = 0.6)[dat$area]))
  dat
}

test_that("binomial and Poisson area aggregates are sampled in R from INLA's configurations", {
  skip_if_not_installed("INLA")
  dat <- sim_twofold_counts()
  # inla.posterior.sample() ran the inla program once per configuration (~25 s)
  local_mocked_bindings(.inla_draws = function(...) stop("no inla.posterior.sample()"))
  fit <- hb_twofold(y ~ x,
    domain = "area", subarea = "subarea", trials = "n", family = "binomial",
    data = dat, print_result = FALSE
  )
  # draws keep the covariance the sub-areas share through the area effect
  sd_indep <- sqrt(tapply((fit$df_hb$sd / 3)^2, dat$area, sum))
  expect_true(all(fit$df_area$sd_area > 1.2 * sd_indep))
  expect_equal(fit$df_area$hb_area, as.numeric(tapply(fit$df_hb$hb, dat$area, mean)))
})

test_that(".inla_predictor_draws() matches inla.posterior.sample()", {
  skip_if_not_installed("INLA")
  dat <- sim_twofold_counts()
  W <- matrix(0, 12, 12)
  W[cbind(1:11, 2:12)] <- W[cbind(2:12, 1:11)] <- 1
  dat$v <- 0.5
  dat$yg <- 1 + dat$x + rnorm(12)[dat$area] + rnorm(nrow(dat), sd = sqrt(0.5))
  cfg <- list(config = TRUE)
  fits <- list(
    # compact mode (predictor = A x), several configurations (CCD keeps INLA's sampling short)
    compact = hb_twofold(y ~ x,
      domain = "area", subarea = "subarea", trials = "n", family = "binomial", data = dat,
      compute_area = FALSE, print_result = FALSE,
      engine = inla_engine(control.compute = cfg, control.inla = list(int.strategy = "ccd"))
    ),
    # classic mode (Predictor in the latent field) and the sum-to-zero constraint of Besag
    classic_besag = hb_twofold(yg ~ x,
      vardir = "v", domain = "area", subarea = "subarea", data = dat, spatial = "besag", W = W,
      compute_area = FALSE, print_result = FALSE,
      engine = inla_engine(control.compute = cfg, control.inla = list(int.strategy = "eb"))
    )
  )
  expect_gt(length(fits$compact$fit$misc$configs$config), 1)
  expect_false(is.null(fits$classic_besag$fit$misc$configs$constr))
  for (f in fits) {
    eta <- .inla_predictor_draws(f$fit, 4000, nrow(dat), seed = 1L)
    # serial configurations: R CMD check limits the number of forked processes
    ps <- INLA::inla.posterior.sample(4000, f$fit, seed = 0L, parallel.configs = FALSE)
    rows <- match(paste0("Predictor:", seq_len(nrow(dat))), rownames(ps[[1]]$latent))
    ref <- sapply(ps, function(s) s$latent[rows, 1])
    sd_ref <- apply(ref, 1, sd)
    expect_lt(max(abs(rowMeans(eta) - rowMeans(ref)) / sd_ref), 0.1)
    expect_lt(max(abs(apply(eta, 1, sd) / sd_ref - 1)), 0.08)
    # the covariance of the sub-areas of an area: their correlation
    expect_lt(max(abs(cor(eta[1, ], eta[2, ]) - cor(ref[1, ], ref[2, ]))), 0.06)
  }
  # reproducible, and the session's random numbers are left alone
  set.seed(9)
  a <- .inla_predictor_draws(fits$compact$fit, 5, nrow(dat), seed = 3L)
  u <- runif(1)
  set.seed(9)
  expect_identical(.inla_predictor_draws(fits$compact$fit, 5, nrow(dat), seed = 3L), a)
  expect_identical(runif(1), u)
  expect_null(.inla_predictor_draws(list(misc = list()), 5, 3))
})

test_that("hb_twofold binomial takes effective sample sizes (province + district model)", {
  skip_if_not_installed("INLA")
  set.seed(21)
  m <- 8
  dat <- do.call(rbind, lapply(seq_len(m), function(d) {
    nd <- sample(3:6, 1)
    data.frame(prov = d, kab = paste0(d, "-", seq_len(nd)), x1 = rnorm(nd), pop = runif(nd, 1e3, 1e4))
  }))
  n <- sample(40:200, nrow(dat), replace = TRUE)
  p <- stats::plogis(-1 + 0.5 * dat$x1 + rnorm(m, sd = 0.4)[dat$prov] + rnorm(nrow(dat), sd = 0.3))
  dat$n_eff <- n / runif(nrow(dat), 1.2, 2.5)
  dat$p_hat <- stats::rbinom(nrow(dat), n, p) / n
  dat$p_hat[1] <- 0

  expect_message(
    fit <- hb_twofold(p_hat ~ x1,
      domain = "prov", subarea = "kab", data = dat, family = "binomial",
      trials = "n_eff", weight = "pop", print_result = FALSE
    ),
    "not rounded"
  )
  expect_identical(fit$fit$.args$family, "xbinomial")
  expect_equal(fit$fit$.args$Ntrials, dat$n_eff)
  expect_equal(fit$df_hb$cases, dat$p_hat * dat$n_eff)
  expect_equal(fit$df_hb$y, dat$p_hat)
  expect_true(all(fit$df_hb$hb > 0 & fit$df_hb$hb < 1))
  expect_equal(nrow(fit$df_area), m)
  expect_false(anyNA(fit$df_area$sd_area))
  expect_true(all(fit$df_area$hb_area > 0 & fit$df_area$hb_area < 1))

  # integer counts keep the binomial likelihood
  dat$cnt <- round(dat$p_hat * n)
  dat$n <- n
  fit_int <- hb_twofold(cnt ~ x1,
    domain = "prov", subarea = "kab", data = dat, family = "binomial",
    trials = "n", print_result = FALSE
  )
  expect_identical(fit_int$fit$.args$family, "binomial")

  dat$cnt[2] <- dat$n[2] + 1
  expect_error(
    hb_twofold(cnt ~ x1, domain = "prov", subarea = "kab", data = dat, family = "binomial", trials = "n", print_result = FALSE),
    "between 0 and"
  )
})
