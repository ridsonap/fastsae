test_that("spatial_test decides by the likelihood ratio test of rho = 0 between the ML fits", {
  data(mys)
  data(mys_proxmat)
  st <- spatial_test(y ~ x1 + x2, vardir = "vardir", data = mys, W = mys_proxmat)

  expect_s3_class(st, "fastsae_spatial_test")
  expect_named(
    st,
    c(
      "lrt", "model_comparison", "impact", "residual_moran", "spatial_recommended", "reason",
      "alpha", "n", "W", "formula", "call"
    )
  )
  fh_ml <- eblup_fh(y ~ x1 + x2, vardir = "vardir", data = mys, method = "ML", print_result = FALSE)
  sfh_ml <- suppressWarnings(eblup_sfh(y ~ x1 + x2,
    vardir = "vardir", data = mys, W = mys_proxmat, method = "ML",
    print_result = FALSE
  ))
  lr <- max(0, 2 * unname(sfh_ml$goodness["loglikelihood"] - fh_ml$goodness["loglikelihood"]))
  expect_equal(st$lrt$statistic, lr)
  expect_equal(st$lrt$p_value, pchisq(lr, 1, lower.tail = FALSE))
  expect_null(st$lrt$p_value_boot)
  expect_identical(st$spatial_recommended, st$lrt$p_value < st$alpha)
  expect_equal(st$model_comparison$rho, sfh_ml$rho)
  expect_equal(st$model_comparison$delta_aic, unname(sfh_ml$goodness["AIC"] - fh_ml$goodness["AIC"]))

  # impact on the estimates, in standard errors of the FH estimates
  tab <- st$impact$table
  expect_equal(tab$eblup_fh, fh_ml$df_eblup$eblup)
  expect_equal(tab$eblup_sfh, sfh_ml$df_eblup$eblup)
  expect_equal(tab$change_se, abs(tab$eblup_sfh - tab$eblup_fh) / sqrt(fh_ml$df_eblup$mse))
  expect_equal(st$impact$median, median(tab$change_se))
  expect_equal(st$impact$mse_ratio, median(sfh_ml$df_eblup$mse / fh_ml$df_eblup$mse))

  # rho of mys_proxmat is at its bound: the reason points to the bootstrap
  expect_match(st$reason, "B > 0")
  expect_message(print(st), "Likelihood ratio test")
  expect_message(print(st), "Impact on the estimates")
})

test_that("the residual Moran's I uses the standardised FH residuals and agrees with spdep", {
  skip_if_not_installed("spdep")
  data(mys)
  data(mys_proxmat)
  st <- spatial_test(y ~ x1 + x2, vardir = "vardir", data = mys, W = mys_proxmat)
  fh_ml <- eblup_fh(y ~ x1 + x2, vardir = "vardir", data = mys, method = "ML", print_result = FALSE)
  X <- model.matrix(~ x1 + x2, mys)
  s <- !is.na(mys$y)
  r <- (mys$y - X %*% fh_ml$estcoef$beta) / sqrt(fh_ml$random_effect_var + mys$vardir)
  W_s <- unname(as.matrix(mys_proxmat))[s, s]
  ref <- spdep::moran.test(as.numeric(r)[s], spdep::mat2listw(W_s, style = "B", zero.policy = TRUE),
    zero.policy = TRUE,
    randomisation = TRUE, alternative = "two.sided"
  )
  expect_equal(st$residual_moran$I, unname(ref$estimate[1]))
  expect_equal(st$residual_moran$sd^2, unname(ref$estimate[3]))
  expect_equal(st$residual_moran$p_value, ref$p.value)
})

test_that("spatial_test gives a parametric bootstrap p-value under rho = 0", {
  data(mys)
  data(mys_proxmat)
  st1 <- spatial_test(y ~ x1, vardir = "vardir", data = mys, W = mys_proxmat, B = 19, seed = 3)
  st2 <- spatial_test(y ~ x1, vardir = "vardir", data = mys, W = mys_proxmat, B = 19, seed = 3)
  expect_identical(st1$lrt$p_value_boot, st2$lrt$p_value_boot)
  expect_identical(st1$lrt$B, 19L)
  # (1 + #{LR* >= LR}) / (1 + B)
  expect_true(st1$lrt$p_value_boot %in% (1:20 / 20))
  expect_identical(st1$spatial_recommended, st1$lrt$p_value_boot < st1$alpha)
  expect_false(grepl("B > 0", st1$reason))
  expect_message(print(st1), "bootstrap p-value")
})

test_that("spatial_test detects a SAR area effect and keeps its size without one", {
  skip_on_cran()
  set.seed(5)
  D <- 80
  coords <- cbind(runif(D), runif(D))
  W <- create_weights(coords, method = "knn", k = 4, style = "B")
  W <- ((W + t(W)) > 0) * 1
  W <- W / rowSums(W)
  sim <- function(rho) {
    x1 <- rnorm(D)
    psi <- runif(D, 0.3, 1.5)
    u <- solve(diag(D) - rho * W, rnorm(D, sd = 0.8))
    data.frame(y = 1 + x1 + u + rnorm(D, sd = sqrt(psi)), x1 = x1, psi = psi)
  }
  rec0 <- vapply(1:40, function(r) {
    spatial_test(y ~ x1, vardir = "psi", data = sim(0), W = W)$spatial_recommended
  }, logical(1))
  expect_lte(mean(rec0), 0.15)
  rec1 <- vapply(1:10, function(r) {
    spatial_test(y ~ x1, vardir = "psi", data = sim(0.8), W = W)$spatial_recommended
  }, logical(1))
  expect_gte(mean(rec1), 0.7)
})

test_that("spatial_test keeps domains without a direct estimate in the impact table", {
  data(mys)
  data(mys_proxmat)
  d <- mys
  d$y[1:3] <- NA
  st <- spatial_test(y ~ x1, vardir = "vardir", data = d, W = mys_proxmat)
  expect_identical(st$n, sum(!is.na(d$y)))
  expect_lt(st$n, sum(!is.na(mys$y)))
  expect_identical(st$impact$table$sampled, !is.na(d$y))
  expect_false(anyNA(st$impact$table$eblup_sfh))
})

test_that("spatial_test auto-constructs W when data is sf and W is NULL", {
  skip_if_not_installed("sf")
  grid_geom <- sf::st_make_grid(
    sf::st_polygon(list(matrix(c(0, 0, 4, 0, 4, 4, 0, 4, 0, 0), ncol = 2, byrow = TRUE))),
    cellsize = c(1, 1)
  )
  set.seed(42)
  df_sf <- sf::st_sf(
    domain = 1:16,
    y = rnorm(16, 10, 2),
    x1 = runif(16, 1, 5),
    vardir = rep(0.5, 16),
    geometry = grid_geom
  )
  expect_message(st_sf <- spatial_test(y ~ x1, vardir = "vardir", data = df_sf), "Queen")
  expect_s3_class(st_sf, "fastsae_spatial_test")
  expect_equal(unname(rowSums(st_sf$W)), rep(1, 16))
})

test_that("spatial_test checks its input", {
  data(mys)
  data(mys_proxmat)
  expect_error(spatial_test(y ~ x1, data = mys, W = mys_proxmat), "vardir.* is required")
  expect_error(spatial_test(y ~ x1, vardir = "vardir", data = mys, W = mys_proxmat, B = -1), "non-negative")
  expect_error(spatial_test(y ~ x1, vardir = "vardir", data = mys), "must be provided")
  expect_error(spatial_test(y ~ x1, vardir = "vardir", data = mys, W = mys_proxmat[-1, -1]), "must match")
  d <- mys
  d$x1[3] <- NA
  expect_error(spatial_test(y ~ x1, vardir = "vardir", data = d, W = mys_proxmat), "contain NA values")
  d <- mys
  d$y[-(1:4)] <- NA
  expect_error(spatial_test(y ~ x1, vardir = "vardir", data = d, W = mys_proxmat), "At least 5")
  expect_identical(fastsae:::.moran_test(c(1, 2, 3), diag(3))$I, NA_real_)
})

test_that("spatial_test takes the smoothed variances of gvf_smooth()", {
  data(mys)
  data(mys_proxmat)
  g <- gvf_smooth(vardir = "vardir", y = "y", n = "n", data = mys)
  st <- spatial_test(y ~ x1, vardir = g, data = mys, W = mys_proxmat)
  ref <- spatial_test(y ~ x1, vardir = g$smooth_vardir, data = mys, W = mys_proxmat)
  expect_equal(st$lrt, ref$lrt)
  expect_equal(st$impact$table, ref$impact$table)
})

test_that("spatial_test with a seed leaves the random number stream of the session as it was", {
  data(mys)
  data(mys_proxmat)
  had_seed <- exists(".Random.seed", envir = globalenv())
  old <- if (had_seed) get(".Random.seed", envir = globalenv())
  on.exit(if (had_seed) assign(".Random.seed", old, envir = globalenv()), add = TRUE)

  # no stream yet: none afterwards
  if (had_seed) rm(".Random.seed", envir = globalenv())
  st <- spatial_test(y ~ x1, vardir = "vardir", data = mys, W = mys_proxmat, B = 3, seed = 1)
  expect_false(exists(".Random.seed", envir = globalenv()))
  # an existing stream is restored
  set.seed(99)
  before <- get(".Random.seed", envir = globalenv())
  st2 <- spatial_test(y ~ x1, vardir = "vardir", data = mys, W = mys_proxmat, B = 3, seed = 1)
  expect_identical(get(".Random.seed", envir = globalenv()), before)
  expect_identical(st$lrt$p_value_boot, st2$lrt$p_value_boot)
})

test_that("spatial_test drops bootstrap replicates that fail to fit", {
  data(mys)
  data(mys_proxmat)
  sfh <- fastsae::eblup_sfh
  calls <- 0L
  # fail every other bootstrap refit (response ..y_star..), never the fit to the data
  local_mocked_bindings(eblup_sfh = function(formula, ...) {
    if (identical(formula[[2]], as.name("..y_star.."))) {
      calls <<- calls + 1L
      if (calls %% 2L == 1L) stop("simulated failure")
    }
    sfh(formula, ...)
  }, .package = "fastsae")
  expect_warning(
    st <- spatial_test(y ~ x1, vardir = "vardir", data = mys, W = mys_proxmat, B = 4, seed = 2),
    "2 of 4 bootstrap replicates failed"
  )
  expect_identical(st$lrt$B, 2L)
  expect_true(st$lrt$p_value_boot %in% (1:3 / 3))

  local_mocked_bindings(eblup_sfh = function(formula, ...) {
    if (identical(formula[[2]], as.name("..y_star.."))) stop("simulated failure")
    sfh(formula, ...)
  }, .package = "fastsae")
  expect_error(
    suppressWarnings(spatial_test(y ~ x1, vardir = "vardir", data = mys, W = mys_proxmat, B = 2, seed = 2)),
    "No bootstrap replicate could be fitted"
  )
})
