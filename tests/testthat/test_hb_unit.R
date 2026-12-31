library(testthat)
library(fastsae)

test_that("hb_unit works for Gaussian Battese-Harter-Fuller model and matches eblup_bhf", {
  skip_if_not_installed("INLA")

  data("cornsoybean", package = "fastsae")
  data("cornsoybeanmeans", package = "fastsae")

  df_pop <- cornsoybeanmeans
  names(df_pop)[names(df_pop) == "MeanCornPixPerSeg"] <- "CornPix"
  names(df_pop)[names(df_pop) == "MeanSoyBeansPixPerSeg"] <- "SoyBeansPix"

  df_sample <- cornsoybean
  names(df_sample)[names(df_sample) == "County"] <- "CountyIndex"

  # Fit EBLUP BHF
  fit_eblup <- eblup_bhf(
    formula = CornHec ~ CornPix + SoyBeansPix,
    unit_data = df_sample,
    Xpop = df_pop,
    domain_var = "CountyIndex",
    popsize_var = "PopnSegments",
    print_result = FALSE
  )

  # Fit HB Unit
  fit_hb <- hb_unit(
    formula = CornHec ~ CornPix + SoyBeansPix,
    unit_data = df_sample,
    Xpop = df_pop,
    domain_var = "CountyIndex",
    popsize_var = "PopnSegments",
    family = "gaussian",
    print_result = FALSE
  )

  expect_s3_class(fit_hb, "fastsae_hb_unit")
  expect_s3_class(fit_hb, "fastsae_hb")
  expect_s3_class(fit_hb, "fastsae")

  # Verify df_hb columns
  expected_cols <- c(
    "domain", "y", "hb", "linear_pred", "vardir", "sd", "mse", "rse",
    "ci_lower", "ci_upper", "samp_size", "sample_mean", "random_effect",
    "pop_size", "estimated_total"
  )
  expect_true(all(expected_cols %in% names(fit_hb$df_hb)))
  expect_equal(nrow(fit_hb$df_hb), nrow(df_pop))

  # Correlation between frequentist BHF and Bayesian HB should be high (> 0.85)
  r_val <- stats::cor(fit_eblup$df_eblup$eblup, fit_hb$df_hb$hb)
  expect_gt(r_val, 0.85)

  # Fixed effect coefficients should be consistent with EBLUP
  expect_equal(nrow(fit_hb$estcoef), 3)
  expect_true(all(c("beta", "std.error", "zvalue", "pvalue") %in% names(fit_hb$estcoef)))
  expect_lt(abs(fit_hb$estcoef["CornPix", "beta"] - fit_eblup$estcoef["CornPix", "beta"]), 0.05)

  # Variance components
  expect_true(!is.na(fit_hb$random_effect_var))
  expect_true(!is.na(fit_hb$residual_var))
  expect_gt(fit_hb$random_effect_var, 0)
  expect_gt(fit_hb$residual_var, 0)

  # Check methods
  cf <- coef(fit_hb)
  expect_length(cf, 3)
  ft <- fitted(fit_hb)
  expect_equal(ft, fit_hb$df_hb$hb)
  sm <- summary(fit_hb)
  expect_s3_class(sm, "summary.fastsae")
})

test_that("hb_unit handles unsampled domains with synthetic prediction", {
  skip_if_no_inla()

  data("cornsoybean", package = "fastsae")
  data("cornsoybeanmeans", package = "fastsae")

  df_pop <- cornsoybeanmeans
  names(df_pop)[names(df_pop) == "MeanCornPixPerSeg"] <- "CornPix"
  names(df_pop)[names(df_pop) == "MeanSoyBeansPixPerSeg"] <- "SoyBeansPix"

  df_sample <- cornsoybean
  names(df_sample)[names(df_sample) == "County"] <- "CountyIndex"

  # Remove CountyIndex 1 and 2 from sample data
  df_sample_sub <- df_sample[!df_sample$CountyIndex %in% c(1, 2), ]

  fit_sub <- hb_unit(
    formula = CornHec ~ CornPix + SoyBeansPix,
    unit_data = df_sample_sub,
    Xpop = df_pop,
    domain_var = "CountyIndex",
    popsize_var = "PopnSegments",
    print_result = FALSE
  )

  # Unsampled domains identified
  expect_setequal(fit_sub$unsampled_domains, c("1", "2"))

  # Verify predictions exist for unsampled domains
  row1 <- fit_sub$df_hb[fit_sub$df_hb$domain == 1, ]
  row2 <- fit_sub$df_hb[fit_sub$df_hb$domain == 2, ]

  expect_equal(row1$samp_size, 0)
  expect_equal(row2$samp_size, 0)
  expect_true(is.na(row1$sample_mean))
  expect_true(is.na(row2$sample_mean))
  expect_false(is.na(row1$hb))
  expect_false(is.na(row2$hb))
  expect_false(is.na(row1$sd))
  expect_false(is.na(row2$sd))
})

test_that("hb_unit works without popsize_var (superpopulation mean)", {
  skip_if_no_inla()

  data("cornsoybean", package = "fastsae")
  data("cornsoybeanmeans", package = "fastsae")

  df_pop <- cornsoybeanmeans
  names(df_pop)[names(df_pop) == "MeanCornPixPerSeg"] <- "CornPix"
  names(df_pop)[names(df_pop) == "MeanSoyBeansPixPerSeg"] <- "SoyBeansPix"

  df_sample <- cornsoybean
  names(df_sample)[names(df_sample) == "County"] <- "CountyIndex"

  fit_nopop <- hb_unit(
    formula = CornHec ~ CornPix + SoyBeansPix,
    unit_data = df_sample,
    Xpop = df_pop,
    domain_var = "CountyIndex",
    popsize_var = NULL,
    print_result = FALSE
  )

  expect_s3_class(fit_nopop, "fastsae_hb_unit")
  expect_false("pop_size" %in% names(fit_nopop$df_hb))
  expect_false("estimated_total" %in% names(fit_nopop$df_hb))
  expect_equal(nrow(fit_nopop$df_hb), nrow(df_pop))
  expect_false(any(is.na(fit_nopop$df_hb$hb)))
})

test_that("hb_unit works for Binomial (logistic) and Poisson unit models", {
  skip_if_no_inla()

  set.seed(123)
  D <- 8
  n_per_d <- 20
  domain <- rep(1:D, each = n_per_d)
  x1 <- stats::rnorm(D * n_per_d)
  u <- stats::rnorm(D, 0, 0.4)
  eta <- 0.2 + 0.6 * x1 + u[domain]

  # 1. Binomial
  p <- 1 / (1 + exp(-eta))
  y_bin <- stats::rbinom(D * n_per_d, 1, p)
  df_sample_bin <- data.frame(y = y_bin, x1 = x1, domain = domain)
  Xpop_bin <- data.frame(
    domain = 1:D,
    x1 = tapply(x1, domain, mean),
    N = rep(500, D)
  )

  expect_warning(fit_bin <- hb_unit(
    formula = y ~ x1,
    unit_data = df_sample_bin,
    Xpop = Xpop_bin,
    domain_var = "domain",
    popsize_var = "N",
    family = "binomial",
    print_result = FALSE
  ), "mean covariates")

  expect_s3_class(fit_bin, "fastsae_hb_unit")
  expect_equal(fit_bin$family, "binomial")
  expect_true(all(fit_bin$df_hb$hb >= 0 & fit_bin$df_hb$hb <= 1))
  expect_true(all(fit_bin$df_hb$ci_lower >= 0 & fit_bin$df_hb$ci_upper <= 1))

  # 2. Poisson
  lambda <- exp(0.5 + 0.3 * x1 + u[domain])
  y_pois <- stats::rpois(D * n_per_d, lambda)
  df_sample_pois <- data.frame(y = y_pois, x1 = x1, domain = domain)

  expect_warning(fit_pois <- hb_unit(
    formula = y ~ x1,
    unit_data = df_sample_pois,
    Xpop = Xpop_bin,
    domain_var = "domain",
    popsize_var = "N",
    family = "poisson",
    print_result = FALSE
  ), "mean covariates")

  expect_s3_class(fit_pois, "fastsae_hb_unit")
  expect_equal(fit_pois$family, "poisson")
  expect_true(all(fit_pois$df_hb$hb >= 0))
  expect_true(all(fit_pois$df_hb$ci_lower >= 0))
})

test_that("hb_unit works with spatial BYM2 structure", {
  skip_if_no_inla()

  data("mys", package = "fastsae")
  data("mys_proxmat", package = "fastsae")

  # Create synthetic unit records from mys
  set.seed(42)
  n_units <- 4
  sim_units <- do.call(rbind, lapply(seq_len(nrow(mys)), function(i) {
    data.frame(
      area = mys$area[i],
      x1 = mys$x1[i] + stats::rnorm(n_units, 0, 0.1),
      x2 = mys$x2[i] + stats::rnorm(n_units, 0, 0.1),
      y = mys$y[i] + stats::rnorm(n_units, 0, 0.3)
    )
  }))

  Xpop_spatial <- mys[, c("area", "x1", "x2")]
  Xpop_spatial$N <- 1000

  fit_sp <- hb_unit(
    formula = y ~ x1 + x2,
    unit_data = sim_units,
    Xpop = Xpop_spatial,
    domain_var = "area",
    popsize_var = "N",
    spatial = "bym2",
    W = mys_knn,
    print_result = FALSE
  )

  expect_s3_class(fit_sp, "fastsae_hb_unit")
  expect_equal(fit_sp$spatial, "bym2")
  expect_false(is.na(fit_sp$phi))
  expect_equal(nrow(fit_sp$df_hb), nrow(mys))
})

test_that("hb_unit input validation throws informative errors", {
  skip_if_not_installed("INLA")

  data("cornsoybean", package = "fastsae")
  data("cornsoybeanmeans", package = "fastsae")

  df_pop <- cornsoybeanmeans
  names(df_pop)[names(df_pop) == "MeanCornPixPerSeg"] <- "CornPix"
  names(df_pop)[names(df_pop) == "MeanSoyBeansPixPerSeg"] <- "SoyBeansPix"

  df_sample <- cornsoybean
  names(df_sample)[names(df_sample) == "County"] <- "CountyIndex"

  # Missing domain_var in unit_data
  expect_error(
    hb_unit(CornHec ~ CornPix, unit_data = df_sample, Xpop = df_pop, domain_var = "NonExistent"),
    "Domain identifier"
  )

  # Missing domain_var in Xpop
  expect_error(
    hb_unit(CornHec ~ CornPix, unit_data = df_sample, Xpop = df_sample, domain_var = "CountyName"),
    "Domain identifier"
  )

  # Spatial without W
  expect_error(
    hb_unit(CornHec ~ CornPix, unit_data = df_sample, Xpop = df_pop, domain_var = "CountyIndex", spatial = "bym2"),
    "Spatial weight"
  )

  # Missing domain in Xpop
  df_pop_incomplete <- df_pop[-1, ]
  expect_error(
    hb_unit(CornHec ~ CornPix + SoyBeansPix, unit_data = df_sample, Xpop = df_pop_incomplete, domain_var = "CountyIndex"),
    "missing from"
  )
})

test_that("hb_unit works with diagnose() and agrees with eblup_bhf()", {
  skip_if_no_inla()

  data("cornsoybean", package = "fastsae")
  data("cornsoybeanmeans", package = "fastsae")

  df_pop <- cornsoybeanmeans
  names(df_pop)[names(df_pop) == "MeanCornPixPerSeg"] <- "CornPix"
  names(df_pop)[names(df_pop) == "MeanSoyBeansPixPerSeg"] <- "SoyBeansPix"

  df_sample <- cornsoybean
  names(df_sample)[names(df_sample) == "County"] <- "CountyIndex"

  fit_hb <- hb_unit(
    formula = CornHec ~ CornPix + SoyBeansPix,
    unit_data = df_sample,
    Xpop = df_pop,
    domain_var = "CountyIndex",
    popsize_var = "PopnSegments",
    print_result = FALSE
  )

  # diagnose() works
  diag <- diagnose(fit_hb)
  expect_s3_class(diag, "fastsae_diagnose")
  expect_true(is.list(diag$precision))
  expect_true(is.list(diag$brown_test))

  # the HB and EBLUP estimates agree
  fit_eblup <- eblup_bhf(
    formula = CornHec ~ CornPix + SoyBeansPix,
    unit_data = df_sample,
    Xpop = df_pop,
    domain_var = "CountyIndex",
    popsize_var = "PopnSegments",
    print_result = FALSE
  )

  both <- merge(fit_eblup$df_eblup, fit_hb$df_hb, by = "domain")
  expect_equal(nrow(both), nrow(fit_hb$df_hb))
  expect_gt(stats::cor(both$eblup, both$hb), 0.80)
})

test_that("hb_unit handles unit-level Xpop, besag spatial, and explicit popnmean_xpop", {
  skip_if_no_inla()

  data("cornsoybean", package = "fastsae")
  data("cornsoybeanmeans", package = "fastsae")
  data("mys_proxmat", package = "fastsae")

  df_pop <- cornsoybeanmeans
  names(df_pop)[names(df_pop) == "MeanCornPixPerSeg"] <- "CornPix"
  names(df_pop)[names(df_pop) == "MeanSoyBeansPixPerSeg"] <- "SoyBeansPix"

  df_sample <- cornsoybean
  names(df_sample)[names(df_sample) == "County"] <- "CountyIndex"

  # 1. Formula without predictors errors
  expect_error(
    hb_unit(CornHec ~ 1, unit_data = df_sample, Xpop = df_pop, domain_var = "CountyIndex"),
    "at least one predictor"
  )

  # 2. Xpop is unit-level (more rows than unique domains)
  df_pop_unit <- rbind(df_pop, df_pop)
  fit_unit_pop <- hb_unit(
    formula = CornHec ~ CornPix + SoyBeansPix,
    unit_data = df_sample,
    Xpop = df_pop_unit,
    domain_var = "CountyIndex",
    popsize_var = "PopnSegments",
    print_result = FALSE
  )
  expect_s3_class(fit_unit_pop, "fastsae_hb_unit")
  expect_equal(nrow(fit_unit_pop$df_hb), nrow(df_pop))

  # 3. Explicit popnmean_xpop without intercept (auto-prepended)
  mean_mat <- as.matrix(df_pop[, c("CornPix", "SoyBeansPix")])
  fit_popmean <- hb_unit(
    formula = CornHec ~ CornPix + SoyBeansPix,
    unit_data = df_sample,
    Xpop = df_pop,
    popnmean_xpop = mean_mat,
    domain_var = "CountyIndex",
    popsize_var = "PopnSegments",
    print_result = FALSE
  )
  expect_s3_class(fit_popmean, "fastsae_hb_unit")

  # 4. Spatial = besag
  data("mys", package = "fastsae")
  set.seed(42)
  sim_units <- do.call(rbind, lapply(seq_len(nrow(mys)), function(i) {
    data.frame(
      area = mys$area[i],
      x1 = mys$x1[i] + stats::rnorm(3, 0, 0.1),
      y = mys$y[i] + stats::rnorm(3, 0, 0.3)
    )
  }))
  Xpop_mys <- mys[, c("area", "x1")]
  Xpop_mys$N <- 500

  fit_besag <- hb_unit(
    formula = y ~ x1,
    unit_data = sim_units,
    Xpop = Xpop_mys,
    domain_var = "area",
    popsize_var = "N",
    spatial = "besag",
    W = mys_knn,
    print_result = FALSE
  )
  expect_s3_class(fit_besag, "fastsae_hb_unit")
  expect_equal(fit_besag$spatial, "besag")

  # 5. Unsampled domains with print_result = TRUE
  sim_units_sub <- sim_units[sim_units$area != mys$area[1], ]
  expect_output(
    hb_unit(
      formula = y ~ x1,
      unit_data = sim_units_sub,
      Xpop = Xpop_mys,
      domain_var = "area",
      popsize_var = "N",
      print_result = TRUE
    )
  )
})

test_that("hb_unit handles INLA failure and vardir fallback paths", {
  skip_if_no_inla()

  data("cornsoybean", package = "fastsae")
  data("cornsoybeanmeans", package = "fastsae")
  df_cornsoybean <- cornsoybean
  df_cornsoybean$CountyIndex <- df_cornsoybean$County
  df_cornsoybean$County <- NULL
  df_pop <- cornsoybeanmeans
  names(df_pop)[names(df_pop) == "MeanCornPixPerSeg"] <- "CornPix"
  names(df_pop)[names(df_pop) == "MeanSoyBeansPixPerSeg"] <- "SoyBeansPix"

  # 1. INLA error
  testthat::with_mocked_bindings(
    inla = function(...) stop("Simulated INLA crash"),
    .package = "INLA",
    {
      expect_error(
        hb_unit(
          CornHec ~ CornPix,
          unit_data = df_cornsoybean,
          Xpop = df_pop,
          domain_var = "CountyIndex",
          print_result = FALSE
        ),
        "Fitting model with INLA failed"
      )
    }
  )

  # 2. Binomial family: direct_vardir from sample proportion (L403-404)
  df_bin <- df_cornsoybean
  df_bin$CornHec <- as.integer(df_bin$CornHec > 100)
  expect_warning(fit_bin <- hb_unit(
    CornHec ~ CornPix,
    unit_data = df_bin,
    Xpop = df_pop,
    domain_var = "CountyIndex",
    family = "binomial",
    print_result = FALSE
  ), "mean covariates")
  expect_s3_class(fit_bin, "fastsae")

  # 3. Poisson family: direct_vardir from sample mean (L405-406)
  df_pois <- df_cornsoybean
  df_pois$CornHec <- as.integer(round(abs(df_pois$CornHec) / 10))
  expect_warning(fit_pois <- hb_unit(
    CornHec ~ CornPix,
    unit_data = df_pois,
    Xpop = df_pop,
    domain_var = "CountyIndex",
    family = "poisson",
    print_result = FALSE
  ), "mean covariates")
  expect_s3_class(fit_pois, "fastsae")
})


test_that("hb_unit finite-population mean predicts non-sampled units at xbar_r (BHF identity)", {
  skip_if_no_inla()
  # f_d = 1/2 and the sample covariate mean differs from the population mean,
  # so predicting the non-sampled part at Xbar_d (instead of xbar_{d,r}) would
  # be off by f_d * (Xbar_d - xbar_{d,s}) * beta1 = 0.5 * 2 * 3 = 3.
  set.seed(42)
  D <- 15
  n <- 10
  N <- 20
  dom <- rep(seq_len(D), each = n)
  x <- rnorm(D * n)
  u <- rnorm(D, sd = 1)
  y <- 1 + 3 * x + u[dom] + rnorm(D * n, sd = 0.5)
  smp <- data.frame(y = y, x = x, dom = dom)
  xbar_s <- as.vector(tapply(x, dom, mean))
  pop <- data.frame(dom = seq_len(D), x = xbar_s + 2, N = N)

  fit <- hb_unit(y ~ x,
    unit_data = smp, Xpop = pop, domain_var = "dom",
    popsize_var = "N", family = "gaussian", print_result = FALSE
  )
  d <- fit$df_hb
  b <- fit$estcoef$beta
  f <- n / N
  xbar_r <- (N * pop$x - n * xbar_s) / (N - n)
  expected <- f * d$sample_mean + (1 - f) * (b[1] + b[2] * xbar_r + d$random_effect)
  # INLA's per-node marginal corrections make this only approximately linear
  expect_lt(max(abs(d$hb - expected)), 0.05)
})

test_that("hb_unit starts INLA's mode search at the REML estimates", {
  data("cornsoybean", package = "fastsae")
  data("cornsoybeanmeans", package = "fastsae")
  df_pop <- cornsoybeanmeans
  names(df_pop)[names(df_pop) == "MeanCornPixPerSeg"] <- "CornPix"
  names(df_pop)[names(df_pop) == "MeanSoyBeansPixPerSeg"] <- "SoyBeansPix"
  df_sample <- cornsoybean
  names(df_sample)[names(df_sample) == "County"] <- "CountyIndex"

  fe <- eblup_bhf(
    CornHec ~ CornPix + SoyBeansPix,
    unit_data = df_sample, Xpop = df_pop,
    domain_var = "CountyIndex", popsize_var = "PopnSegments", print_result = FALSE
  )
  X_s <- stats::model.matrix(CornHec ~ CornPix + SoyBeansPix, df_sample)
  dom_id <- match(df_sample$CountyIndex, df_pop$CountyIndex)
  theta0 <- fastsae:::.hb_unit_reml_start(X_s, df_sample$CornHec, dom_id, nrow(df_pop))
  # log precisions: Gaussian likelihood first, then the domain effect
  expect_length(theta0, 2)
  expect_equal(theta0[2], -log(fe$random_effect_var), tolerance = 1e-6)
  expect_equal(theta0[1], -log(fe$fit$sigma2_e), tolerance = 1e-6)

  # a failed REML fit leaves INLA's default start
  expect_null(fastsae:::.hb_unit_reml_start(cbind(X_s, X_s), df_sample$CornHec, dom_id, nrow(df_pop)))
})

# ---------------------------------------------------------------------------
# Formulas: the model is that of the design matrix, for the sample and the population
# ---------------------------------------------------------------------------

# Population of 15 domains x 40 units with a skewed covariate and a factor whose shares
# differ between domains; 8 units per domain are sampled, none in the last domain
unit_formula_data <- function(seed = 21) {
  set.seed(seed)
  D <- 15
  N <- 40
  dom <- rep(seq_len(D), each = N)
  pop <- data.frame(dom = dom, x = exp(rnorm(D * N, rnorm(D, 0, 0.4)[dom], 0.8)))
  pop$g <- factor(ifelse(runif(D * N) < runif(D, 0.1, 0.9)[dom], "b", "a"))
  pop$z <- (1 + dom %% 4)
  pop$lx <- log(pop$x)
  pop$gb <- as.numeric(pop$g == "b")
  pop$y <- 3 + 2 * pop$lx + 4 * pop$gb + rnorm(D, 0, 0.5)[dom] + rnorm(D * N, 0, 0.8)
  pop$N <- N
  smp <- pop[(seq_len(D * N) - 1) %% N < 8 & dom < D, ]
  means <- stats::aggregate(cbind(x, lx, gb, z, N) ~ dom, pop, mean)
  list(sample = smp, pop = pop, means = means, truth = as.numeric(tapply(pop$y, dom, mean)))
}

unit_fit <- function(formula, d, Xpop = d$pop, ...) {
  hb_unit(formula, d$sample, Xpop, "dom", popsize_var = "N", print_result = FALSE, ...)
}

test_that("hb_unit() fits a formula without an intercept", {
  skip_if_no_inla()
  d <- unit_formula_data()
  for (scale in c(TRUE, FALSE)) {
    fit <- unit_fit(y ~ 0 + x, d, scale = scale)
    expect_equal(rownames(fit$estcoef), "x")
    # warns about the unsampled domain
    ref <- suppressWarnings(eblup_bhf(y ~ 0 + x, d$sample, d$means, "dom", "N",
      popnmean_xpop = as.matrix(d$means["x"]), mse_type = "none", print_result = FALSE
    ))
    expect_equal(fit$estcoef$beta, ref$estcoef$beta, tolerance = 0.02)
    # EBLUP: domains in the order of the sample, then the unsampled one
    expect_lt(max(abs(fit$df_hb$hb - ref$df_eblup$eblup) / fit$df_hb$sd), 0.1)
  }
})

test_that("hb_unit() averages transformed covariates and factors over the population units", {
  skip_if_no_inla()
  d <- unit_formula_data()
  by_hand <- unit_fit(y ~ lx + gb, d)
  # a synthetic estimate with log(mean(x)) or a reference-level factor is far off
  expect_lt(sqrt(mean((by_hand$df_hb$hb - d$truth)^2)), 0.4)
  for (scale in c(TRUE, FALSE)) {
    expect_no_warning(fit <- unit_fit(y ~ log(x) + g, d, scale = scale))
    expect_equal(rownames(fit$estcoef), c("(Intercept)", "log(x)", "gb"))
    expect_equal(fit$estcoef$beta, by_hand$estcoef$beta, tolerance = 2e-3)
    expect_equal(fit$df_hb$hb, by_hand$df_hb$hb, tolerance = 2e-3)
    expect_equal(fit$df_hb$sd, by_hand$df_hb$sd, tolerance = 0.02)
  }
})

test_that("hb_unit() uses popnmean_xpop", {
  skip_if_no_inla()
  d <- unit_formula_data()
  ref <- unit_fit(y ~ lx + gb, d, d$means)
  # Xpop then needs only the domains and their sizes
  sizes <- d$means[c("dom", "N")]
  fit <- unit_fit(y ~ log(x) + g, d, sizes, popnmean_xpop = as.matrix(d$means[c("lx", "gb")]))
  expect_equal(fit$df_hb$hb, ref$df_hb$hb, tolerance = 2e-3)
  shifted <- transform(d$means[c("lx", "gb")], lx = lx + 1)
  fit1 <- unit_fit(y ~ log(x) + g, d, sizes, popnmean_xpop = shifted)
  slope <- fit$estcoef["log(x)", "beta"]
  # f_d ybar_s + (1 - f_d) (...): the population mean enters with weight 1 in all
  expect_equal(fit1$df_hb$hb - fit$df_hb$hb, rep(slope, 15), tolerance = 0.01)
})
