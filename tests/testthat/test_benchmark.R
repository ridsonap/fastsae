library(testthat)
library(fastsae)

test_that("benchmark.default works for ratio, difference, optimal, and logit methods", {
  set.seed(42)
  n <- 20
  y_hat <- runif(n, 0.1, 0.4)
  w <- runif(n, 50, 500)
  target_mean <- 0.28

  # 1. Ratio benchmarking
  bm_ratio <- benchmark_sae(y_hat, target = target_mean, weight = w, method = "ratio")
  expect_s3_class(bm_ratio, "fastsae_benchmark")
  expect_equal(sum((w / sum(w)) * bm_ratio$benchmarked), target_mean, tolerance = 1e-8)
  expect_true(all(bm_ratio$benchmarked > 0))

  # 2. Difference benchmarking
  bm_diff <- benchmark_sae(y_hat, target = target_mean, weight = w, method = "difference")
  expect_s3_class(bm_diff, "fastsae_benchmark")
  expect_equal(sum((w / sum(w)) * bm_diff$benchmarked), target_mean, tolerance = 1e-8)

  # 3. Optimal benchmarking
  bm_opt <- benchmark_sae(y_hat, target = target_mean, weight = w, method = "optimal")
  expect_s3_class(bm_opt, "fastsae_benchmark")
  expect_equal(sum((w / sum(w)) * bm_opt$benchmarked), target_mean, tolerance = 1e-8)

  # 4. Logit benchmarking (bounded in (0, 1))
  bm_logit <- benchmark_sae(y_hat, target = target_mean, weight = w, method = "logit")
  expect_s3_class(bm_logit, "fastsae_benchmark")
  expect_equal(sum((w / sum(w)) * bm_logit$benchmarked), target_mean, tolerance = 1e-6)
  expect_true(all(bm_logit$benchmarked > 0 & bm_logit$benchmarked < 1))

  # 5. Type = 'total'
  target_total <- 2500
  bm_total <- benchmark_sae(y_hat, target = target_total, weight = w, method = "ratio", type = "total")
  expect_equal(sum(w * bm_total$benchmarked), target_total, tolerance = 1e-8)
})

test_that("benchmark works on fastsae eblup_fh models", {
  data(mys, package = "fastsae")
  fit_fh <- eblup_fh(y ~ x1 + x2, vardir = "vardir", data = mys)

  target_val <- 7.5
  bm <- benchmark_sae(fit_fh, target = target_val, method = "ratio")
  expect_s3_class(bm, "fastsae_benchmark")
  expect_equal(mean(bm$benchmarked), target_val, tolerance = 1e-8)

  # Optimal benchmarking with MSE
  bm_opt <- benchmark_sae(fit_fh, target = target_val, method = "optimal")
  expect_s3_class(bm_opt, "fastsae_benchmark")
  expect_equal(mean(bm_opt$benchmarked), target_val, tolerance = 1e-8)

  # Custom weight
  bm_wt <- benchmark_sae(fit_fh, target = target_val, weight = mys$n, method = "difference")
  expect_equal(sum((mys$n / sum(mys$n)) * bm_wt$benchmarked), target_val, tolerance = 1e-8)
})

test_that("optimal benchmarking is the inverse-MSE-weighted least-squares solution", {
  data(mys, package = "fastsae")
  fit_fh <- eblup_fh(y ~ x1 + x2, vardir = "vardir", data = mys, print_result = FALSE)
  est <- fit_fh$df_eblup$eblup
  mse <- fit_fh$df_eblup$mse
  w <- mys$n / sum(mys$n) # unequal weights
  target_val <- 7.5

  bm <- benchmark_sae(fit_fh, target = target_val, weight = mys$n, method = "optimal")
  expect_equal(sum(w * bm$benchmarked), target_val, tolerance = 1e-10)

  # Closed form of argmin sum (y' - y)^2 / mse  s.t.  sum w y' = T
  d <- target_val - sum(w * est)
  expect_equal(bm$benchmarked, est + w * mse * d / sum(w^2 * mse), tolerance = 1e-10)

  # No other feasible point has a smaller loss
  loss <- function(z) sum((z - est)^2 / mse)
  set.seed(1)
  for (k in 1:20) {
    v <- rnorm(length(est))
    v <- v - w * sum(w * v) / sum(w^2) # keep sum(w * z) = T
    expect_gt(loss(bm$benchmarked + 0.01 * v), loss(bm$benchmarked))
  }
})

test_that("benchmark works with grouping (hierarchical calibration)", {
  set.seed(123)
  n <- 30
  y_hat <- runif(n, 5, 15)
  groups <- rep(c("Region_A", "Region_B", "Region_C"), each = 10)
  targets <- c(Region_A = 8.0, Region_B = 11.5, Region_C = 14.0)

  bm_grp <- benchmark_sae(y_hat, target = targets, group = groups, method = "ratio")
  expect_s3_class(bm_grp, "fastsae_benchmark")

  # Check consistency for each group
  for (g in names(targets)) {
    sub_bm <- bm_grp[bm_grp$group == g, ]
    expect_equal(mean(sub_bm$benchmarked), unname(targets[g]), tolerance = 1e-8)
  }
})

test_that("benchmark handles input errors gracefully", {
  y_hat <- c(0.2, 0.4, 0.6)
  expect_error(benchmark_sae(y_hat, target = 0.5, weight = c(1, -1, 1)), "strictly positive")
  expect_error(benchmark_sae(y_hat, target = 0.5, weight = c(1, 1)), "does not match")
  expect_error(benchmark_sae(c(-0.1, 0.4, 0.6), target = 0.5, method = "logit"), "strictly within")
  expect_error(benchmark_sae(y_hat, target = 1.5, method = "logit"), "strictly in")
})

test_that("benchmark_sae rejects missing or non-finite targets and weights", {
  y_hat <- c(0.2, 0.4, 0.6)
  grp <- c("a", "a", "b")
  expect_error(benchmark_sae(y_hat, target = NA_real_), "finite")
  expect_error(benchmark_sae(y_hat, target = Inf), "finite")
  expect_error(benchmark_sae(y_hat, target = c(a = 0.3, b = NA), group = grp), "finite")
  expect_error(
    benchmark_sae(y_hat, target = data.frame(group = c("a", "b"), target = c(0.3, NA)), group = grp),
    "finite"
  )
  expect_error(benchmark_sae(y_hat, group = grp, national_target = NA_real_), "finite")
  expect_error(benchmark_sae(y_hat, target = 0.4, weight = c(1, NA, 1)), "weight")

  # A weighted mean of direct estimates that include unsampled domains is NA
  dat <- as.data.frame(mys)
  fh <- eblup_fh(y ~ x1 + x2 + x3, vardir = "vardir", data = dat, print_result = FALSE)
  expect_error(benchmark_sae(fh, target = weighted.mean(dat$y, dat$n), weight = "n"), "finite")
})

test_that("benchmark print, summary, and autoplot methods work", {
  data(mys, package = "fastsae")
  fit_fh <- eblup_fh(y ~ x1, vardir = "vardir", data = mys)
  bm <- benchmark_sae(fit_fh, target = 7.0, method = "ratio")

  expect_output(print(bm), "fastsae Small Area Benchmark Calibration")
  expect_output(summary(bm), "Adjustment Statistics")

  # `[` keeps the class but drops the attributes; a subset printed the default method "Ratio"
  bm_d <- benchmark_sae(fit_fh, target = 7.0, method = "difference")
  out <- capture.output(print(bm_d[, c("domain", "benchmarked")]))
  expect_false(any(grepl("Ratio", out)))
  expect_true(any(grepl("benchmarked", out)))

  p <- autoplot(bm)
  expect_s3_class(p, "ggplot")

  # plot.fastsae_benchmark dispatch
  p_plot <- plot(bm)
  expect_s3_class(p_plot, "ggplot")
})

test_that("benchmark_sae() does not use a target without the name of a group", {
  y <- c(0.2, 0.3, 0.4, 0.5)
  grp <- c("A", "A", "B", "B")
  # used for every group
  expect_error(benchmark_sae(y, target = c(A = 0.3), group = grp), "does not contain group")
  # one group: the name still has to be that of the group
  expect_error(benchmark_sae(y, target = c(Z = 0.3), group = rep("A", 4)), "does not contain group")
  # without groups there is nothing to match a name to
  expect_equal(mean(benchmark_sae(y, target = c(total = 0.3))$benchmarked), 0.3)
  # tapply() returns a named array
  bm <- benchmark_sae(y, target = tapply(y, grp, mean) + 0.1, group = grp)
  expect_equal(as.vector(tapply(bm$benchmarked, grp, mean)), c(0.35, 0.55))
})

test_that("benchmark covers all validation, targets, and methods branches", {
  data(mys, package = "fastsae")
  fit_fh <- eblup_fh(y ~ x1, vardir = "vardir", data = mys, print_result = FALSE)

  # 1. Target as data frame with group and target columns
  groups_df <- rep(c("G1", "G2"), each = 21)
  target_df <- data.frame(group = c("G1", "G2"), target = c(6.5, 7.5))
  bm_df_target <- benchmark_sae(fit_fh, target = target_df, group = groups_df)
  expect_s3_class(bm_df_target, "fastsae_benchmark")

  # Target data frame missing columns
  expect_error(benchmark_sae(fit_fh, target = data.frame(a = 1), group = groups_df), "must contain columns")
  # Target data frame missing a group
  expect_error(benchmark_sae(fit_fh, target = data.frame(group = "G1", target = 6.5), group = groups_df), "not found in target data frame")

  # 2. Named vector target missing a group
  expect_error(benchmark_sae(fit_fh, target = c(G1 = 6.5, G3 = 7.5), group = groups_df), "does not contain group")
  # Length mismatch
  expect_error(benchmark_sae(fit_fh, target = c(6.5, 7.5, 8.5), group = groups_df), "does not match number of groups")
  # Invalid target class
  expect_error(benchmark_sae(fit_fh, target = "invalid", group = groups_df), "must be a numeric value")

  # 3. Neither target nor national target provided
  expect_error(benchmark_sae(fit_fh), "Please provide either")

  # 4. Weight as column name in object data and df_eblup
  bm_col_wt <- benchmark_sae(fit_fh, target = 7.0, weight = "n")
  expect_s3_class(bm_col_wt, "fastsae_benchmark")
  expect_error(benchmark_sae(fit_fh, target = 7.0, weight = "nonexistent_col"), "not found in object data")
  expect_error(benchmark_sae(fit_fh, target = 7.0, weight = 1:5), "does not match number of domains")

  # 5. Group as column name and error handling
  expect_error(benchmark_sae(fit_fh, target = 7.0, group = "nonexistent_grp"), "not found in object data")
  expect_error(benchmark_sae(fit_fh, target = 7.0, group = 1:5), "does not match number of domains")

  # 6. Invalid fastsae object
  expect_error(benchmark_sae(structure(list(), class = "fastsae"), target = 7.0), "does not contain fitted area estimates")
  expect_error(benchmark_sae(structure(list(df_eblup = data.frame(a = 1)), class = "fastsae"), target = 7.0), "Could not find estimation column")

  # 7. Non-numeric object in benchmark_sae.default
  expect_error(benchmark_sae("not_numeric", target = 7.0), "must be a numeric vector")
  expect_error(benchmark_sae(1:5, target = 7.0, weight = 1:3), "Length of `weight`")
  expect_error(benchmark_sae(1:5, target = 7.0, group = 1:3), "Length of `group`")

  # 8. Hierarchical Stage 1 with difference, optimal, logit methods
  y_test <- runif(20, 0.1, 0.9)
  grp_test <- rep(c("A", "B"), each = 10)
  bm_h_diff <- benchmark_sae(y_test, national_target = 0.5, group = grp_test, method = "difference")
  expect_s3_class(bm_h_diff, "fastsae_benchmark")

  bm_h_opt <- benchmark_sae(y_test, national_target = 0.5, group = grp_test, method = "optimal")
  expect_s3_class(bm_h_opt, "fastsae_benchmark")

  bm_h_logit <- benchmark_sae(y_test, national_target = 0.5, group = grp_test, method = "logit")
  expect_s3_class(bm_h_logit, "fastsae_benchmark")

  # 9. Optimal method fallback to difference when MSE contains NA or non-positive
  expect_warning(benchmark_sae(y_test, target = 0.5, method = "optimal"), "MSE not available or non-positive")

  # 10. Aggregation virtually zero for ratio
  expect_error(benchmark_sae(c(0, 0, 0), target = 5.0, method = "ratio"), "virtually zero")

  # 11. Print all_groups = TRUE and summary.fastsae_benchmark
  expect_output(print(bm_h_diff, all_groups = TRUE))
  expect_output(summary(bm_h_diff), "Stage 1: Group Harmonization Summary")

  # 12. Benchmark with > 10 groups to test truncation in print and autoplot legend suppression
  y_12 <- runif(24, 0.2, 0.8)
  grp_12 <- rep(paste0("G", 1:12), each = 2)
  bm_12 <- benchmark_sae(y_12, national_target = 0.5, group = grp_12, method = "ratio")
  expect_output(print(bm_12, all_groups = FALSE), "and 6 more groups")
  expect_output(summary(bm_12), "and 2 more groups")

  p_12 <- autoplot(bm_12)
  expect_s3_class(p_12, "ggplot")

})


test_that(".mse_matrix: FH off-diagonal = R Q R', diagonal = reported mse", {
  data(mys, package = "fastsae")
  fit <- eblup_fh(y ~ x1 + x2, vardir = "vardir", data = mys, print_result = FALSE)
  M <- .mse_matrix(fit)
  expect_equal(dim(M), c(nrow(mys), nrow(mys)))
  expect_equal(diag(M), fit$df_eblup$mse)
  expect_equal(M, t(M))
  s <- !is.na(mys$y)
  X <- model.matrix(~ x1 + x2, mys)
  s2 <- fit$random_effect_var
  B <- ifelse(s, mys$vardir / (s2 + mys$vardir), 1) # unsampled: synthetic, R = x'
  Vi <- diag(1 / (s2 + mys$vardir[s]))
  Q <- solve(t(X[s, ]) %*% Vi %*% X[s, ])
  R <- B * X
  G12 <- diag(ifelse(s, B * s2, s2)) + R %*% Q %*% t(R) # g1 (diagonal for FH) + g2
  expect_equal(M, cov2cor(G12) * outer(sqrt(fit$df_eblup$mse), sqrt(fit$df_eblup$mse)),
    tolerance = 1e-10, ignore_attr = TRUE
  )
})

test_that("benchmarked MSE follows mse - 2 k (Mw) + adj^2", {
  data(mys, package = "fastsae")
  fit <- eblup_fh(y ~ x1 + x2, vardir = "vardir", data = mys, print_result = FALSE)
  w <- mys$n
  bm <- benchmark_sae(fit, target = 7.5, weight = w, method = "difference")
  expect_true(isTRUE(attr(bm, "mse_matrix_used")))
  M <- .mse_matrix(fit)
  wn <- w / sum(w)
  adj <- bm$benchmarked - fit$df_eblup$eblup
  expect_equal(bm$mse_benchmarked, pmax(fit$df_eblup$mse - 2 * as.vector(M %*% wn) + adj^2, 0),
    tolerance = 1e-10
  )
  # without an MSE matrix (numeric input) there is no MSE column
  bm0 <- benchmark_sae(fit$df_eblup$eblup, target = 7.5, weight = w, method = "difference")
  expect_false("mse_benchmarked" %in% names(bm0))
})

test_that(".mse_matrix supports SFH (with unsampled domains) and STFH", {
  library(dplyr)
  fit_s <- eblup_sfh(y ~ x1 + x2, vardir = "vardir", data = mys, W = mys_proxmat, print_result = FALSE)
  Ms <- .mse_matrix(fit_s)
  expect_equal(diag(Ms), fit_s$df_eblup$mse)
  expect_true(all(eigen(Ms, symmetric = TRUE, only.values = TRUE)$values > -1e-8))
  d <- mys_panel |> filter(!is.na(y), year >= 2024)
  W <- mys_proxmat[-c(21, 25), -c(21, 25)]
  fit_t <- eblup_stfh(y ~ x1 + x2,
    data = d, vardir = ~vardir, domain = ~area, time = ~year,
    W = W, mse_type = "analytical", print_result = FALSE
  )
  Mt <- .mse_matrix(fit_t)
  expect_equal(diag(Mt), fit_t$df_eblup$mse)
  expect_equal(Mt, t(Mt))
})

test_that("hierarchical total benchmarking without group targets works on the total scale", {
  # type = "total": group aggregates are weighted totals, so that stage 1 sums
  # them to the national total (they were weighted means before)
  y <- c(10, 20, 30, 40)
  w <- c(1, 2, 3, 4)
  grp <- c("A", "A", "B", "B")
  bm <- benchmark_sae(y,
    weight = w, group = grp, national_target = 330, type = "total",
    method = "ratio"
  )
  expect_equal(sum(w * bm$benchmarked), 330)
  s1 <- attr(bm, "stage1_summary")
  expect_equal(unname(s1$original_group_estimate), c(1 * 10 + 2 * 20, 3 * 30 + 4 * 40))
  # the original national total is 300, so ratio benchmarking scales by 1.1
  expect_equal(bm$benchmarked, y * 1.1)
})

test_that("the MSE of the benchmarked estimates reaches the RSE, the reliability flags and maps", {
  data(mys, package = "fastsae")
  fit <- eblup_fh(y ~ x1 + x2, vardir = "vardir", data = mys, print_result = FALSE)
  bm <- benchmark_sae(fit, target = 6.5, method = "ratio")
  expect_equal(bm$rse_benchmarked, sqrt(bm$mse_benchmarked) / abs(bm$benchmarked) * 100)

  fl <- add_reliability_flags(bm)
  expect_equal(fl$rse_benchmarked, bm$rse_benchmarked)
  expect_equal(fl$reliability, .reliability_tier(bm$rse_benchmarked))
  # classes use the benchmarked estimate and its MSE
  fc <- add_reliability_flags(bm, classes = 6.5)
  s <- sqrt(bm$mse_benchmarked)
  p_hi <- 1 - pnorm((6.5 - bm$benchmarked) / s)
  expect_equal(fc$p_class, ifelse(bm$benchmarked >= 6.5, p_hi, 1 - p_hi))

  # without an MSE (a plain vector of predictions) there is no RSE to flag
  bm0 <- benchmark_sae(fit$df_eblup$eblup, target = 6.5)
  expect_false("rse_benchmarked" %in% names(bm0))
  expect_error(add_reliability_flags(bm0), "needs the MSE")

  skip_if_not_installed("sf")
  grid_sf <- sf::st_make_grid(
    sf::st_polygon(list(matrix(c(0, 0, 6, 0, 6, 7, 0, 7, 0, 0), ncol = 2, byrow = TRUE))),
    cellsize = c(1, 1),
    what = "polygons"
  )[seq_len(nrow(mys))]
  mys_sf <- sf::st_sf(area_id = bm$domain, geometry = grid_sf)
  p <- map_sae(bm, sf_geom = mys_sf, key = "area_id", type = "rse")
  expect_equal(p$data$plot_val[match(bm$domain, p$data$area_id)], bm$rse_benchmarked)
  p_est <- map_sae(bm, sf_geom = mys_sf, key = "area_id")
  expect_equal(p_est$data$plot_val[match(bm$domain, p_est$data$area_id)], bm$benchmarked)
})
