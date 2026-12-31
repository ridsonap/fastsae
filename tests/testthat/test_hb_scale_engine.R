# scale = TRUE with jax_engine(): the coefficient priors follow the units of the data, so the
# posterior is the same in any unit. The inla_engine() counterpart is test_hb_scale.R.

skip_if_no_numpyro_scale <- function() {
  skip_on_cran()
  skip_if_not_installed("reticulate")
  if (!suppressMessages(check_numpyro_available())) skip("NumPyro / JAX not available")
}

scale_jax_engine <- function(...) {
  jax_engine(warmup = 400, samples = 1000, chains = 2, device = "cpu", progress = FALSE, ...)
}

# Largest difference between two fits, in posterior SDs of the first; `k` is the unit of the
# response of the second. Two runs of the sampler differ by Monte Carlo error.
max_z <- function(a, b, k = 1) max(abs(b$df_hb$hb / k - a$df_hb$hb) / a$df_hb$sd)

test_that("jax_engine(): Gaussian estimates and coefficients do not depend on the units", {
  skip_if_no_numpyro_scale()
  set.seed(4)
  d <- data.frame(area = 1:30, x = rnorm(30, 5), vardir = runif(30, 0.2, 0.6))
  d$y <- 4 + 1.5 * d$x + rnorm(30, 0, 0.7) + rnorm(30, 0, sqrt(d$vardir))
  d$y[1:2] <- NA
  fit <- function(k, kx, shift = 0, ...) {
    quiet_mcmc(hb_area(y ~ x,
      data = transform(d, y = k * y, vardir = k^2 * vardir, x = kx * x + shift), vardir = "vardir",
      domain = "area", engine = scale_jax_engine(...), print_result = FALSE
    ))
  }
  ref <- fit(1, 1)
  # before scale = TRUE the slope of y in thousands was 0.05 instead of 1.5
  big <- fit(1e6, 1e-3)
  expect_lt(max_z(ref, big, 1e6), 0.25)
  expect_equal(big$estcoef$beta[2] / 1e9, ref$estcoef$beta[2], tolerance = 0.03)
  expect_equal(big$estcoef$std.error[2] / 1e9, ref$estcoef$std.error[2], tolerance = 0.15)
  expect_equal(big$random_effect_var / 1e12, ref$random_effect_var, tolerance = 0.15)
  expect_equal(big$scaling$y / 1e6, ref$scaling$y)
  # another origin of the covariate (such as calendar years)
  moved <- fit(1, 1, shift = 2000)
  expect_lt(max_z(ref, moved), 0.25)
  expect_equal(moved$estcoef$beta[2], ref$estcoef$beta[2], tolerance = 0.03)
  expect_equal(
    moved$estcoef$beta[1] + 2000 * moved$estcoef$beta[2], ref$estcoef$beta[1],
    tolerance = 0.03 * 2000 * ref$estcoef$std.error[2] / abs(ref$estcoef$beta[1]) + 0.05
  )
  # the regularized horseshoe shrinks all coefficients on one scale
  h1 <- fit(1, 1, prior_beta = "horseshoe")
  h2 <- fit(1, 1e-3, prior_beta = "horseshoe")
  expect_lt(max_z(h1, h2), 0.25)
  expect_equal(h2$estcoef$beta[2] / 1e3, h1$estcoef$beta[2], tolerance = 0.05)
})

test_that("jax_engine(): both engines agree in large units", {
  skip_if_no_numpyro_scale()
  skip_if_no_inla()
  data("mys", package = "fastsae")
  d <- transform(mys, y = 1e6 * y, vardir = 1e12 * vardir, x1 = x1 / 1e4)
  jax <- quiet_mcmc(hb_area(y ~ x1 + x2, data = d, vardir = "vardir", engine = scale_jax_engine(), print_result = FALSE))
  inla <- hb_area(y ~ x1 + x2, data = d, vardir = "vardir", print_result = FALSE)
  expect_lt(max_z(inla, jax), 0.25)
  expect_equal(jax$estcoef$beta[2:3], inla$estcoef$beta[2:3], tolerance = 0.1)
})

test_that("jax_engine(): covariates with measurement error and other families", {
  skip_if_no_numpyro_scale()
  d <- sim_me_df(D = 40, seed = 3)
  me <- function(kx) {
    quiet_mcmc(hb_area(y ~ w + z,
      data = transform(d, w = kx * w, vx = kx^2 * vx), vardir = "vardir", var_x = c(w = "vx"),
      engine = scale_jax_engine(), print_result = FALSE
    ))
  }
  m1 <- me(1)
  m2 <- me(1e-4)
  expect_lt(max_z(m1, m2), 0.25)
  expect_equal(m2$estcoef["w", "beta"] * 1e-4, m1$estcoef["w", "beta"], tolerance = 0.05)
  expect_equal(m2$measurement_error$mu_x * 1e4, m1$measurement_error$mu_x, tolerance = 0.03)
  expect_equal(m2$measurement_error$sigma2_x * 1e8, m1$measurement_error$sigma2_x, tolerance = 0.15)

  # zero-inflated binomial: the covariates of zi_formula too
  set.seed(6)
  b <- data.frame(x = rnorm(60, 3), z = rnorm(60, 10), n = 80)
  b$cases <- stats::rbinom(60, 80, stats::plogis(-2 + 0.6 * (b$x - 3))) *
    stats::rbinom(60, 1, stats::plogis(1.5 - (b$z - 10)))
  zib <- function(k) {
    quiet_mcmc(hb_area(cases ~ x,
      data = transform(b, x = k * x, z = k * z), family = "zib", trials = "n", zi_formula = ~z,
      engine = scale_jax_engine(), print_result = FALSE
    ))
  }
  z1 <- zib(1)
  z2 <- zib(1e-3)
  # areas with a structural zero have hb = sd = 0
  ok <- z1$df_hb$sd > 1e-3
  expect_lt(max(abs(z2$df_hb$hb - z1$df_hb$hb)[ok] / z1$df_hb$sd[ok]), 0.3)
  expect_equal(z2$estcoef$beta[2] * 1e-3, z1$estcoef$beta[2], tolerance = 0.05)
  expect_equal(z2$zi_estcoef$beta[2] * 1e-3, z1$zi_estcoef$beta[2], tolerance = 0.1)
  expect_gt(z1$zi_estcoef$beta[2], 0.4)
})

test_that("jax_engine(): hb_unit() and hb_twofold() in any unit", {
  skip_if_no_numpyro_scale()
  set.seed(9)
  u <- data.frame(area = rep(1:12, each = 6), x = rnorm(72, 2))
  u$y <- 3 + u$x + rnorm(12, 0, 0.8)[u$area] + rnorm(72, 0, 0.7)
  pop <- data.frame(area = 1:12, x = rnorm(12, 2, 0.3))
  unit <- function(k, kx) {
    quiet_mcmc(hb_unit(y ~ x,
      unit_data = transform(u, y = k * y, x = kx * x), Xpop = transform(pop, x = kx * x),
      domain_var = "area", engine = scale_jax_engine(), print_result = FALSE
    ))
  }
  u1 <- unit(1, 1)
  expect_lt(max_z(u1, unit(1e5, 1e-3), 1e5), 0.25)
  u$vardir <- 0.3
  u$sub <- seq_len(nrow(u))
  two <- function(k, kx) {
    quiet_mcmc(hb_twofold(y ~ x,
      data = transform(u, y = k * y, vardir = k^2 * vardir, x = kx * x), vardir = "vardir",
      domain = "area", subarea = "sub", engine = scale_jax_engine(), print_result = FALSE
    ))
  }
  t1 <- two(1, 1)
  t2 <- two(1e5, 1e-3)
  expect_lt(max_z(t1, t2, 1e5), 0.25)
  expect_equal(t2$df_area$hb_area / 1e5, t1$df_area$hb_area, tolerance = 0.02)
})

test_that("the scales of the design reach the backend with scale = TRUE only", {
  skip_if_not_installed("reticulate")
  env <- new.env()
  local_mocked_bindings(.get_numpyro_backend = function(...) {
    list(fit_numpyro_hb = function(...) {
      env$args <- list(...)
      stop("stop here")
    })
  })
  d <- data.frame(area = 1:10, x = 100 * (1:10), g = rep(c("a", "b"), 5), y = c(NA, 2:10), vardir = 1)
  run <- function(...) {
    try(suppressMessages(hb_area(y ~ x + g,
      data = d, vardir = "vardir", engine = "jax", print_result = FALSE, ...
    )), silent = TRUE)
    env$args
  }
  expect_equal(run()$x_scale, c(1, sd(d$x[-1]), 1))
  # y and X are passed as they are: the backend standardises them
  expect_equal(env$args$y, d$y)
  expect_equal(env$args$X[, "x"], d$x, ignore_attr = TRUE)
  expect_null(run(scale = FALSE)$x_scale)
})
