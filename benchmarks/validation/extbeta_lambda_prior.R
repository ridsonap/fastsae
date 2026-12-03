# Prior on the dependence parameter lambda of hb_area(family = "extbeta"): uniform on its
# support, the prior of De Nicolo, Fabrizi & Gardini (2024, Sec. 4.1.1), vs the
# lognormal(0, 1) truncated to (0, 1) on lambda* = (lambda - lambda_L) / (1 - lambda_L) that
# tipsae 1.0.3 uses (stan/global.stan). Data from the Extended Beta model (Eqs. 4-7):
# logit(mu) = -1 + 0.8 x + v, v ~ N(0, 0.4^2), 4-15 sampled households, effective sample size
# 2 per household, 5 areas without a direct estimate; D = 30 / 80 areas, true lambda* =
# 0.1 / 0.5 / 0.9. Both priors are fitted to the same data, jax_engine(2 chains x 1000 draws).
# Results are saved per replicate in out_dir.
#
# Uses the installed fastsae (R CMD INSTALL . --preclean first). Run from the package root:
#   Rscript benchmarks/validation/extbeta_lambda_prior.R [out_dir] [replicates] [scenarios]
# scenarios: comma-separated rows of the scenario grid (default all), to split the runs.
# The prior is switched with the developer option fastsae.extbeta_lambda_prior.
#
# Result (2026-12-02), 25 replicates per row; lambda: bias / RMSE / 95% coverage; theta: RMSE
# sampled / unsampled, 95% coverage sampled / unsampled:
#   D  lambda*  prior      lambda               theta RMSE       theta coverage
#   30 0.1      lognormal  0.054 0.120 0.88     0.0755 0.0845    0.954 0.936
#   30 0.1      uniform    0.039 0.114 0.92     0.0756 0.0847    0.947 0.944
#   30 0.5      lognormal -0.027 0.078 0.96     0.0807 0.0843    0.939 0.904
#   30 0.5      uniform   -0.035 0.088 0.96     0.0806 0.0845    0.939 0.912
#   30 0.9      lognormal -0.015 0.030 0.88     0.1154 0.1103    0.920 0.952
#   30 0.9      uniform   -0.014 0.029 0.88     0.1149 0.1102    0.920 0.952
#   80 0.1      lognormal  0.005 0.056 0.92     0.0765 0.0674    0.919 0.920
#   80 0.1      uniform   -0.005 0.059 0.92     0.0765 0.0671    0.921 0.944
#   80 0.5      lognormal -0.010 0.036 0.96     0.0783 0.0718    0.922 0.944
#   80 0.5      uniform   -0.012 0.039 0.96     0.0784 0.0714    0.923 0.936
#   80 0.9      lognormal -0.008 0.014 0.84     0.0903 0.0834    0.958 0.992
#   80 0.9      uniform   -0.008 0.013 0.88     0.0897 0.0830    0.957 0.976
# The area estimates do not depend on the prior (paired RMSE differences below 0.0007); for
# lambda the lognormal, whose mode is at lambda* = 0.37, is a little better at lambda* = 0.5
# and the uniform at 0.1 and 0.9, all within Monte Carlo error of 25 replicates. Mean
# divergent transitions per fit were 1.52 (lognormal) vs 0.60 (uniform) at D = 30,
# lambda* = 0.9, and below 0.75 elsewhere. hb_area() keeps the uniform prior of the paper.
suppressMessages(library(fastsae))
args <- commandArgs(TRUE)
out_dir <- if (length(args) > 0) args[1] else file.path(tempdir(), "extbeta_lambda_prior")
n_rep <- if (length(args) > 1) as.integer(args[2]) else 25L
grid <- expand.grid(lambda_star = c(0.1, 0.5, 0.9), D = c(30L, 80L))
rows <- if (length(args) > 2) as.integer(strsplit(args[3], ",")[[1]]) else seq_len(nrow(grid))
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
q <- function(e) suppressWarnings(suppressMessages(e))

sim_extbeta <- function(D, lambda_star, n_oos = 5, seed = 1) {
  set.seed(seed)
  x <- rnorm(D)
  mu <- plogis(-1 + 0.8 * x + rnorm(D, 0, 0.4))
  m <- sample(4:15, D, replace = TRUE)
  n_eff <- m * 2
  obs <- seq_len(D) > n_oos
  lam_low <- max(0, max((2 * mu[obs] - 1) / mu[obs]))
  lambda <- lam_low + (1 - lam_low) * lambda_star
  p1 <- mu * lambda^(m - 1)
  p0 <- (1 + mu * (lambda - 2))^(m - 1) / (1 - mu)^(m - 2)
  theta <- ifelse(obs, (1 - p0 - p1) * mu + p1, mu)
  u <- runif(D)
  phi <- pmax(n_eff - 1, 1)
  y <- ifelse(u < p0, 0, ifelse(u < p0 + p1, 1, rbeta(D, mu * phi, (1 - mu) * phi)))
  y[!obs] <- NA
  data.frame(area = seq_len(D), y = y, x = x, n_eff = n_eff, m = m, theta = theta, lambda = lambda)
}

for (g in rows) {
  for (r in seq_len(n_rep)) {
    f <- file.path(out_dir, sprintf("g%d_r%03d.rds", g, r))
    if (file.exists(f)) next
    d <- sim_extbeta(grid$D[g], grid$lambda_star[g], seed = 7e5 + 1000 * g + r)
    res <- NULL
    for (prior in c("uniform", "lognormal")) {
      options(fastsae.extbeta_lambda_prior = prior)
      fit <- q(hb_area(y ~ x, d,
        domain = "area", family = "extbeta", trials = "n_eff", households = "m",
        engine = jax_engine(warmup = 1000, samples = 1000, chains = 2, progress = FALSE, seed = r),
        print_result = FALSE
      ))
      lam_draws <- as.numeric(fit$trace[, , "lambda"])
      h <- fit$df_hb
      sampled <- !is.na(d$y)
      res <- rbind(res, data.frame(
        g = g, r = r, D = grid$D[g], lambda_star = grid$lambda_star[g], prior = prior,
        lambda_true = d$lambda[1], lambda_hat = fit$lambda,
        lambda_lo = quantile(lam_draws, 0.025), lambda_hi = quantile(lam_draws, 0.975),
        rmse_s = sqrt(mean((h$hb - d$theta)[sampled]^2)),
        rmse_u = sqrt(mean((h$hb - d$theta)[!sampled]^2)),
        cover_s = mean((d$theta >= h$ci_lower & d$theta <= h$ci_upper)[sampled]),
        cover_u = mean((d$theta >= h$ci_lower & d$theta <= h$ci_upper)[!sampled]),
        rhat = fit$rhat_max, divergences = fit$divergences,
        share01 = mean(d$y[sampled] %in% c(0, 1)), row.names = NULL
      ))
    }
    saveRDS(res, f)
  }
}

res <- do.call(rbind, lapply(list.files(out_dir, "^g[0-9]+_r[0-9]+\\.rds$", full.names = TRUE), readRDS))
res$lambda_err <- res$lambda_hat - res$lambda_true
res$lambda_cover <- res$lambda_true >= res$lambda_lo & res$lambda_true <= res$lambda_hi
summ <- aggregate(
  cbind(lambda_bias = lambda_err, lambda_rmse = lambda_err^2, lambda_cover, rmse_s, rmse_u,
        cover_s, cover_u, rhat_bad = rhat > 1.05, divergences, share01) ~ prior + D + lambda_star,
  data = res, FUN = mean
)
summ$lambda_rmse <- sqrt(summ$lambda_rmse)
summ$n <- aggregate(r ~ prior + D + lambda_star, data = res, FUN = length)$r
print(summ[order(summ$D, summ$lambda_star, summ$prior), ], digits = 3, row.names = FALSE)
