# Units of the response and the covariates with scale = TRUE (default) and scale = FALSE of
# hb_area(): the same Fay-Herriot data (per-capita expenditure, 60 areas) in millions of
# rupiah and in rupiah, with a covariate of SD 1 and one of SD 0.01 (a proportion).
# 25 replicates per cell; EBLUP (eblup_fh()) as the reference, which has no units.
#
# Run from the package root, with fastsae installed from the source:
#   Rscript benchmarks/validation/units_scale.R [cores]
#
# Result (2026-12-31): RMSE and coverage of 95% intervals of the 60 area means (millions of
# rupiah), mean slope / true slope, fits (of 25) that failed inside INLA or warned:
#   unit      SD(x)  method        RMSE    coverage  slope  failed  warned
#   millions  1      scale TRUE    0.0784  0.941     1.00   0       0      (EBLUP: 0.0784, 1.00)
#                    scale FALSE   0.0784  0.941     1.00   0       0
#             0.01   scale TRUE    0.0784  0.941     1.00   0       0
#                    scale FALSE   0.0784  0.941     1.00   0       0
#   rupiah    1      scale TRUE    0.0784  0.941     1.00   0       0      (EBLUP: 0.0784, 1.00)
#                    scale FALSE   1.21    0         0.00   2       6
#             0.01   scale TRUE    0.0784  0.941     1.00   0       0
#                    scale FALSE   1.21    0         0.00   2       10
suppressMessages(library(fastsae))
cores <- if (length(commandArgs(TRUE)) > 0) as.integer(commandArgs(TRUE)[1]) else 4L
one <- function(r, m = 60) {
  set.seed(700 + r)
  s <- data.frame(area = seq_len(m), z = rnorm(m), vardir = runif(m, 0.06, 0.14)^2)
  s$mu <- 1.2 + 0.15 * s$z + rnorm(m, 0, 0.12)
  s$y <- s$mu + rnorm(m, 0, sqrt(s$vardir))
  row <- function(k, sd_x, method, est = NA, lower = NA, upper = NA, slope = NA, status = "ok") {
    data.frame(
      unit = k, sd_x = sd_x, method = method, mse = mean((est / k - s$mu)^2),
      cover = mean(lower / k <= s$mu & s$mu <= upper / k), slope = slope * sd_x / k / 0.15, status = status
    )
  }
  out <- NULL
  for (k in c(1, 1e6)) {
    for (sd_x in c(1, 0.01)) {
      d <- transform(s, y = k * y, vardir = k^2 * vardir, x = 0.3 + sd_x * z)
      eb <- eblup_fh(y ~ x, data = d, vardir = "vardir", print_result = FALSE)
      out <- rbind(out, row(k, sd_x, "EBLUP", eb$df_eblup$eblup, slope = eb$estcoef$beta[2]))
      for (sc in c(TRUE, FALSE)) {
        # INLA may stop (a segmentation fault of its program) with scale = FALSE in rupiah
        h <- tryCatch(
          suppressWarnings(hb_area(y ~ x, data = d, vardir = "vardir", scale = sc, print_result = FALSE)),
          error = function(e) NULL
        )
        method <- paste("scale =", sc)
        out <- rbind(out, if (is.null(h)) row(k, sd_x, method, status = "failed") else row(
          k, sd_x, method, h$df_hb$hb, h$df_hb$ci_lower, h$df_hb$ci_upper, h$estcoef$beta[2],
          status = if (h$convergence) "ok" else "warned"
        ))
      }
    }
  }
  out
}
res <- do.call(rbind, parallel::mclapply(seq_len(25), one, mc.cores = cores))
tab <- aggregate(cbind(mse, cover, slope) ~ method + sd_x + unit, res, mean, na.rm = TRUE, na.action = na.pass)
tab$rmse <- sqrt(tab$mse)
n <- function(st) aggregate(res$status == st, res[c("method", "sd_x", "unit")], sum)$x
tab$failed <- n("failed")
tab$warned <- n("warned")
print(tab[c("unit", "sd_x", "method", "rmse", "cover", "slope", "failed", "warned")], digits = 3, row.names = FALSE)
