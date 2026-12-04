# hb_area(family = "zib") when every zero is a sampling zero: data from a binomial model
# without structural zeros (100 areas, effective trials 20-120, logit(p) = -4.5 + 0.7 x
# + N(0, 0.5^2), about 45% of direct estimates 0), fitted with "zib" (zi_formula = ~ 1)
# and with "binomial", both with jax_engine(). Truth theta = p. Reports the posterior mean
# of pi, the largest difference between the two fits in posterior SDs of the binomial fit,
# the mean difference in the areas with a direct estimate of 0, and the RMSE and 95%
# coverage of each fit against the truth.
#
# Uses the installed fastsae (R CMD INSTALL . --preclean first), or run after
# devtools::load_all(). From the package root:
#   Rscript benchmarks/validation/zib_sampling_zeros.R
#
# Result (2026-12-04, branch feat/hb-area-zib), 5 data sets with 44-54 zeros: the posterior
# mean of pi was 0.04-0.19, not near 0 (structural and sampling zeros are weakly told apart
# with small samples); the zib estimates moved by up to 0.3-1.8 posterior SD from the
# binomial ones, 3-20% lower on average in the areas with a direct estimate of 0. RMSE
# against the truth 0-22% higher than the binomial fit (0.0071-0.0120 vs 0.0069-0.0105),
# 95% coverage 0.79-0.97 vs 0.91-0.97. R-hat 1.00.
suppressMessages(library(fastsae))
q <- function(e) suppressWarnings(suppressMessages(e))
eng <- jax_engine(warmup = 1000, samples = 2000, chains = 4, progress = FALSE, seed = 1)
res <- NULL
for (s in 1:5) {
  set.seed(s)
  D <- 100
  x <- rnorm(D)
  n <- runif(D, 20, 120)
  p <- plogis(-4.5 + 0.7 * x + rnorm(D, 0, 0.5))
  d <- data.frame(area = seq_len(D), x = x, n = n, y = rbinom(D, round(n), p) / round(n))
  fz <- q(hb_area(y ~ x, data = d, family = "zib", trials = "n", engine = eng, print_result = FALSE))
  fb <- q(hb_area(y ~ x, data = d, family = "binomial", trials = "n", engine = eng, print_result = FALSE))
  hz <- fz$df_hb
  hb <- fb$df_hb
  zero <- d$y == 0
  res <- rbind(res, data.frame(
    data = s, zeros = sum(zero), pi_mean = mean(hz$pi),
    max_diff_in_sd = max(abs(hz$hb - hb$hb) / hb$sd),
    mean_rel_diff_zero_areas = mean(hz$hb[zero] / hb$hb[zero] - 1),
    rmse_zib = sqrt(mean((hz$hb - p)^2)), rmse_binomial = sqrt(mean((hb$hb - p)^2)),
    cover_zib = mean(hz$ci_lower <= p & p <= hz$ci_upper),
    cover_binomial = mean(hb$ci_lower <= p & p <= hb$ci_upper),
    rhat_zib = fz$rhat_max
  ))
}
print(res, digits = 3, row.names = FALSE)
