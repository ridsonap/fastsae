# hb_area(family = "extbeta", engine = jax_engine()) against tipsae 1.0.3
# (fit_sae(likelihood = "ExtBeta"), Stan) on data from the Extended Beta model of
# De Nicolo, Fabrizi & Gardini (2024): 60 areas, 5 without a direct estimate, true lambda* 0.5,
# 5 data sets. tipsae takes the Beta precision phi_d directly (type_disp = "neff"), fastsae
# the effective sample size (trials, phi_d = trials - 1). Priors: tipsae N(0, 2.5) on the
# coefficients of standardized covariates and half-normal(2.5) on the area SD;
# jax_engine(priors = "weakly_informative") N(0, 2.5) and half-normal(1). fastsae is fitted
# with the lambda prior of tipsae (lognormal) and with that of the paper (uniform), so the
# rows "lognormal" isolate the engines and "uniform" adds the prior on lambda.
#
# Uses the installed fastsae (R CMD INSTALL . --preclean first). Run from the package root:
#   Rscript benchmarks/validation/extbeta_tipsae.R
#
# Result (2026-12-02), over the 5 data sets: CCC of the posterior means of theta >= 0.999;
# largest absolute difference 0.0053 (lognormal) / 0.0079 (uniform), i.e. 0.058 / 0.183
# posterior SD of tipsae; median ratio of posterior SDs 0.97-1.00; posterior mean of lambda
# within 0.001 (lognormal) / 0.007 (uniform) of tipsae, its SD within 6%. R-hat 1.00 for both.
suppressMessages({
  library(fastsae)
  library(tipsae)
})
q <- function(e) suppressWarnings(suppressMessages(e))
ccc <- function(a, b) 2 * stats::cov(a, b) / (stats::var(a) + stats::var(b) + (mean(a) - mean(b))^2)

sim_extbeta <- function(D = 60, lambda_star = 0.5, n_oos = 5, seed = 1) {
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
  phi <- pmax(n_eff - 1, 1)
  u <- runif(D)
  y <- ifelse(u < p0, 0, ifelse(u < p0 + p1, 1, rbeta(D, mu * phi, (1 - mu) * phi)))
  y[!obs] <- NA
  data.frame(area = seq_len(D), y = y, x = x, n_eff = n_eff, phi = phi, m = m)
}

res <- NULL
for (s in 1:5) {
  d <- sim_extbeta(seed = 9e5 + s)
  ft <- q(fit_sae(y ~ x,
    data = d, domains = "area", disp_direct = "phi", type_disp = "neff",
    household_size = "m", likelihood = "ExtBeta", chains = 4, iter = 3000, warmup = 1000,
    cores = 1, refresh = 0, seed = s
  ))
  st <- q(summary(ft))
  tip_theta <- rbind(st$model_estimates, st$model_estimates_oos)
  tip_theta <- tip_theta[order(tip_theta$Domains), ]
  tip_lambda <- rstan::summary(ft$stanfit, pars = "lambda_EB")$summary
  for (prior in c("lognormal", "uniform")) {
    options(fastsae.extbeta_lambda_prior = prior)
    ff <- q(hb_area(y ~ x, d,
      domain = "area", family = "extbeta", trials = "n_eff", households = "m",
      engine = jax_engine(warmup = 1000, samples = 2000, chains = 4, priors = "weakly_informative",
                          progress = FALSE, seed = s),
      print_result = FALSE
    ))
    h <- ff$df_hb
    sampled <- !is.na(d$y)
    lam_sd <- stats::sd(as.numeric(ff$trace[, , "lambda"]))
    res <- rbind(res, data.frame(
      data = s, lambda_prior = prior,
      ccc_theta = ccc(h$hb, tip_theta$mean),
      max_abs_diff = max(abs(h$hb - tip_theta$mean)),
      max_diff_in_tipsae_sd = max(abs(h$hb - tip_theta$mean) / tip_theta$sd),
      sd_ratio_sampled = stats::median(h$sd[sampled] / tip_theta$sd[sampled]),
      sd_ratio_unsampled = stats::median(h$sd[!sampled] / tip_theta$sd[!sampled]),
      lambda_fastsae = ff$lambda, lambda_tipsae = tip_lambda[1, "mean"],
      lambda_sd_fastsae = lam_sd, lambda_sd_tipsae = tip_lambda[1, "sd"],
      rhat_fastsae = ff$rhat_max, rhat_tipsae = max(rstan::summary(ft$stanfit)$summary[, "Rhat"], na.rm = TRUE)
    ))
  }
}
print(res, digits = 3, row.names = FALSE)
