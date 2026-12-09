library(testthat)
library(fastsae)

test_that("add_reliability_flags adds correct tiers and handles all edge cases", {
  data(mys)
  fit_fh <- eblup_fh(y ~ x1 + x2, vardir = "vardir", data = mys, print_result = FALSE)

  df_flagged <- add_reliability_flags(fit_fh)
  expect_true("reliability" %in% names(df_flagged))
  expect_s3_class(df_flagged$reliability, "factor")
  expect_equal(
    levels(df_flagged$reliability),
    c("Reliable (RSE \u2264 25%)", "Use with caution (25% < RSE \u2264 50%)", "Unreliable (RSE > 50%)")
  )
  # BPS criteria: RSE <= 25 reliable, 25 < RSE <= 50 caution, > 50 unreliable
  tiers <- add_reliability_flags(data.frame(rse = c(10, 25, 25.01, 50, 50.01)))$reliability
  expect_equal(as.integer(tiers), c(1L, 1L, 2L, 2L, 3L))
  tiers2 <- add_reliability_flags(data.frame(rse = c(19, 21, 31)), thresholds = c(20, 30))$reliability
  expect_equal(as.integer(tiers2), c(1L, 2L, 3L))

  # Threshold validation errors
  expect_error(add_reliability_flags(fit_fh, thresholds = c(20)), "must be a numeric vector of length 2")
  expect_error(add_reliability_flags(fit_fh, thresholds = c(30, 20)), "with increasing values")

  # Null estimation data
  expect_error(add_reliability_flags(structure(list(x = 1), class = "fastsae")), "Could not extract estimation data")

  # Data frame without rse_col, but has mse and estimate
  df_mse <- data.frame(estimate = c(10, 20), mse = c(1, 4))
  res_mse <- add_reliability_flags(df_mse)
  expect_true("rse" %in% names(res_mse))
  expect_true("reliability" %in% names(res_mse))

  # Data frame with mse but no estimate column
  df_no_est <- data.frame(mse = c(1, 4))
  expect_error(add_reliability_flags(df_no_est), "cannot be computed")

  # Data frame without rse and without mse
  df_no_rse <- data.frame(val = c(1, 2))
  expect_error(add_reliability_flags(df_no_rse), "was not found")

  # Model with df_hb
  mod_hb <- structure(list(df_hb = data.frame(hb = 10, mse = 1)), class = "fastsae")
  res_hb <- add_reliability_flags(mod_hb)
  expect_true("reliability" %in% names(res_hb))
})

test_that("add_reliability_flags adds classes of the estimate and their probabilities", {
  df <- data.frame(domain = 1:4, eblup = c(0.004, 0.012, 0.03, NA), mse = c(0.002, 0.004, 0.01, 0.01)^2)
  out <- add_reliability_flags(df, classes = c(0.01, 0.03))
  expect_equal(levels(out$est_class), c("< 0.01", "0.01 - <0.03", ">= 0.03"))
  expect_equal(as.character(out$est_class[1:3]), c("< 0.01", "0.01 - <0.03", ">= 0.03"))
  expect_equal(out$p_class[1], pnorm((0.01 - 0.004) / 0.002))
  expect_equal(out$p_class[2], pnorm((0.03 - 0.012) / 0.004) - pnorm((0.01 - 0.012) / 0.004))
  expect_equal(out$p_class[3], 1 - pnorm((0.03 - 0.03) / 0.01))
  expect_true(is.na(out$p_class[4]))
  # draws
  set.seed(1)
  dr <- matrix(rnorm(4 * 2000, rep(c(0.004, 0.012, 0.03, 0.02), 2000), 0.003), 4)
  out_d <- add_reliability_flags(df, classes = c(0.01, 0.03), draws = dr)
  expect_equal(out_d$p_class[1], mean(dr[1, ] < 0.01))
  expect_equal(out_d$p_class[2], mean(dr[2, ] >= 0.01 & dr[2, ] < 0.03))
  # input checks
  expect_error(add_reliability_flags(df, classes = c(0.03, 0.01)), "strictly increasing")
  expect_error(add_reliability_flags(df, draws = dr), "only used with")
  expect_error(add_reliability_flags(df, classes = 0.01, draws = dr[1:2, ]), "one row per domain")
  expect_error(add_reliability_flags(data.frame(eblup = 1, rse = 3), classes = 0.5), "mse")
  expect_error(add_reliability_flags(data.frame(x = 1, rse = 3), classes = 0.5), "estimate column")
  # unchanged without classes
  expect_false("est_class" %in% names(add_reliability_flags(df)))
})
