# hb_area(family = "zib", engine = jax_engine()) against the same model in Stan
# (benchmarks/validation/zib.stan, cmdstanr), with the default priors of jax_engine():
# coefficients of logit(p) N(0, 1000), area SD half-normal(1), intercept of logit(pi)
# Logistic(0, 1), other coefficients of logit(pi) N(0, 2.5^2). 5 data sets of 80 areas,
# 5 without a direct estimate, real-valued effective trials 10-60, logit(p) = -2.5 + 0.6 x
# + N(0, 0.3^2), logit(pi) = -1.5 + 1.5 z (z binary): about 30% of the sampled areas
# have a direct estimate of 0, two thirds of them structural zeros.
#
# Uses the installed fastsae (R CMD INSTALL . --preclean first), or run after
# devtools::load_all(). From the package root:
#   Rscript benchmarks/validation/zib_stan.R
#
# Result (2026-12-04, fastsae branch feat/hb-area-zib, CmdStan via cmdstanr), over the
# 5 data sets (29-41 direct estimates of 0): CCC of the posterior means of theta 1.000;
# largest absolute difference 0.0020, i.e. at most 0.050 posterior SD of Stan; median ratio
# of posterior SDs 0.995-1.007 (sampled) and 0.990-1.016 (unsampled areas); coefficients of
# logit(pi) within 0.02 and of logit(p) within 0.001 of Stan. R-hat 1.00 for both.
suppressMessages({
  library(fastsae)
  library(cmdstanr)
})
q <- function(e) suppressWarnings(suppressMessages(e))
ccc <- function(a, b) 2 * stats::cov(a, b) / (stats::var(a) + stats::var(b) + (mean(a) - mean(b))^2)

sim_zib <- function(D = 80, n_oos = 5, seed = 1) {
  set.seed(seed)
  x <- rnorm(D)
  z <- rbinom(D, 1, 0.5)
  n <- runif(D, 10, 60)
  p <- plogis(-2.5 + 0.6 * x + rnorm(D, 0, 0.3))
  s <- rbinom(D, 1, plogis(-1.5 + 1.5 * z))
  y <- ifelse(s == 1, 0, rbinom(D, round(n), p) * n / round(n)) / n
  y[seq_len(n_oos)] <- NA
  data.frame(area = seq_len(D), y = y, n = n, x = x, z = z)
}

mod <- cmdstan_model(file.path("benchmarks", "validation", "zib.stan"))
res <- NULL
for (s in 1:5) {
  d <- sim_zib(seed = 7e5 + s)
  obs <- !is.na(d$y)
  sdata <- list(
    N = nrow(d), obs = as.integer(obs), y = ifelse(obs, d$y * d$n, 0), n = ifelse(obs, d$n, 0),
    K = 2, X = cbind(1, d$x), J = 2, Z = cbind(1, d$z)
  )
  fs <- q(mod$sample(data = sdata, chains = 4, parallel_chains = 2, iter_warmup = 1000, iter_sampling = 4000,
                     seed = s, refresh = 0, show_messages = FALSE, adapt_delta = 0.95))
  st <- fs$summary(c("theta", "gamma", "beta"), "mean", "sd", "rhat")
  th <- st[grepl("^theta", st$variable), ]
  ff <- q(hb_area(y ~ x, d,
    domain = "area", family = "zib", trials = "n", zi_formula = ~z,
    engine = jax_engine(warmup = 1000, samples = 4000, chains = 4, progress = FALSE, seed = s),
    print_result = FALSE
  ))
  h <- ff$df_hb
  g_stan <- st$mean[st$variable %in% c("gamma[1]", "gamma[2]")]
  b_stan <- st$mean[st$variable %in% c("beta[1]", "beta[2]")]
  res <- rbind(res, data.frame(
    data = s, zeros = sum(d$y == 0, na.rm = TRUE),
    ccc_theta = ccc(h$hb, th$mean),
    max_abs_diff = max(abs(h$hb - th$mean)),
    max_diff_in_stan_sd = max(abs(h$hb - th$mean) / th$sd),
    sd_ratio_sampled = stats::median(h$sd[obs] / th$sd[obs]),
    sd_ratio_unsampled = stats::median(h$sd[!obs] / th$sd[!obs]),
    gamma0_fastsae = ff$zi_estcoef[1, "beta"], gamma0_stan = g_stan[1],
    gamma1_fastsae = ff$zi_estcoef[2, "beta"], gamma1_stan = g_stan[2],
    beta1_fastsae = ff$estcoef[2, "beta"], beta1_stan = b_stan[2],
    rhat_fastsae = ff$rhat_max, rhat_stan = max(st$rhat, na.rm = TRUE)
  ))
}
print(res, digits = 3, row.names = FALSE)
