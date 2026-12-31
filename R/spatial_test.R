#' Does a Fay-Herriot Model Need a Spatial Random Effect?
#'
#' @description
#' Tests whether the area random effect of the Fay-Herriot model is spatially correlated,
#' that is whether \code{\link{eblup_sfh}} (SAR random effect, Petrucci and Salvati, 2006;
#' Pratesi and Salvati, 2008) should replace \code{\link{eblup_fh}}, and reports how much the
#' estimates would change. The decision is the likelihood ratio test of \eqn{\rho = 0}
#' between the two models fitted by ML, which accounts for the sampling variances.
#'
#' @param formula Regression formula describing the model (e.g. \code{y ~ x1 + x2}).
#' @param vardir Sampling variances of the direct estimator: a vector, column name or
#'   one-sided formula, or a \code{\link{gvf_smooth}} result.
#' @param data A \code{data.frame} or \code{sf} polygon object containing the variables in
#'   \code{formula}. Domains without a direct estimate (missing response) are allowed.
#' @param W Spatial weight matrix, row-standardised as \code{\link{eblup_sfh}} expects. If
#'   \code{NULL} and \code{data} is an \code{sf} polygon object, the Queen contiguity weights
#'   of \code{\link{create_weights}}.
#' @param alpha Significance level of the test (default 0.05).
#' @param B Number of parametric bootstrap replicates for the p-value of the likelihood ratio
#'   test. \code{0} (default) uses the asymptotic \eqn{\chi^2_1} distribution.
#' @param seed Optional random seed for the bootstrap.
#'
#' @return An object of class \code{c("fastsae_spatial_test", "list")} containing:
#'   \describe{
#'     \item{lrt}{The likelihood ratio test: \code{statistic}, \code{df}, the asymptotic
#'       \code{p_value}, and with \code{B > 0} the bootstrap \code{p_value_boot} and the
#'       number of replicates used \code{B}.}
#'     \item{model_comparison}{ML log-likelihoods, AIC and BIC of both models, their
#'       differences (SFH minus FH), \eqn{\hat\rho} and both \eqn{\hat\sigma^2_u}.}
#'     \item{impact}{How much the spatial model changes the estimates: \code{table}, one row
#'       per domain with both EBLUPs, their MSEs and \code{change_se}
#'       \eqn{= |\hat\theta^{SFH}_d - \hat\theta^{FH}_d| / \sqrt{\mathrm{mse}^{FH}_d}}, and its
#'       \code{median} and \code{max}, and the median ratio of the MSEs \code{mse_ratio}.}
#'     \item{residual_moran}{Moran's I of the standardised FH residuals (descriptive).}
#'     \item{spatial_recommended}{Logical: the test rejects \eqn{\rho = 0} at level
#'       \code{alpha} (with the bootstrap p-value when \code{B > 0}).}
#'     \item{reason}{Character string explaining the recommendation.}
#'   }
#'
#' @details
#' The FH model is the SFH model with \eqn{\rho = 0}, an interior point of \eqn{(-1, 1)}, so
#' the likelihood ratio of the two ML fits is asymptotically \eqn{\chi^2_1}. ML is used
#' rather than REML because both models have the same fixed effects and the ML
#' log-likelihoods form the likelihood ratio. With few areas, or when \eqn{\hat\rho} is at
#' the bound of its range, the asymptotic distribution is unreliable; \code{B > 0} then gives
#' a parametric bootstrap p-value: the response is simulated \code{B} times from the fitted FH
#' model (\eqn{y^*_d = x_d'\hat\beta + u^*_d + e^*_d}, \eqn{u^*_d \sim N(0, \hat\sigma^2_u)},
#' \eqn{e^*_d \sim N(0, \psi_d)}), both models are refitted and the p-value is
#' \eqn{(1 + \#\{LR^* \ge LR\}) / (1 + B)}.
#'
#' A significant test says that the area effects are spatially correlated; whether this
#' matters for the estimates is shown by \code{impact}: when the EBLUPs of the two models
#' differ by a small fraction of their standard errors, the standard model gives practically
#' the same estimates. Domains without a direct estimate gain most from a spatial model,
#' because their prediction borrows from the neighbours.
#'
#' The residual Moran's I is computed on the marginal FH residuals standardised by their
#' variance, \eqn{(y_d - x_d'\hat\beta) / \sqrt{\hat\sigma^2_u + \psi_d}}, which are
#' approximately independent with equal variance when \eqn{\rho = 0}, with the randomisation
#' variance of Cliff and Ord (1981). It is descriptive; the decision rests on the likelihood
#' ratio test alone. Moran's I and Lagrange multiplier tests on the direct estimates or on
#' OLS residuals assume equal variances and ignore the sampling variances, so they are not
#' used. For hierarchical Bayes models (\code{\link{hb_area}}) compare the fits with and
#' without a spatial effect by their LCPO or WAIC (\code{\link{step_sae}},
#' \code{\link{diagnose}}).
#'
#' @references
#' \enumerate{
#'   \item Cliff, A. D., & Ord, J. K. (1981). \emph{Spatial Processes: Models & Applications}. Pion London.
#'   \item Petrucci, A., & Salvati, N. (2006). Small area estimation for spatial correlation in
#'     watershed erosion assessment. \emph{Journal of Agricultural, Biological, and Environmental
#'     Statistics}, 11(2), 169-182.
#'   \item Pratesi, M., & Salvati, N. (2008). Small area estimation: the EBLUP estimator based on
#'     spatially correlated random area effects. \emph{Statistical Methods & Applications}, 17(1),
#'     113-141.
#' }
#'
#' @examples
#' library(fastsae)
#' data(mys)
#' data(mys_proxmat)
#'
#' st <- spatial_test(
#'   formula = y ~ x1 + x2,
#'   vardir = "vardir",
#'   data = mys,
#'   W = mys_proxmat
#' )
#' st
#' \donttest{
#' # bootstrap p-value (few areas, rho at the bound)
#' spatial_test(y ~ x1 + x2, vardir = "vardir", data = mys, W = mys_proxmat, B = 200, seed = 1)
#' }
#'
#' @export
spatial_test <- function(
  formula,
  vardir,
  data,
  W = NULL,
  alpha = 0.05,
  B = 0,
  seed = NULL
) {
  call <- match.call()
  if (missing(vardir) || is.null(vardir)) {
    cli::cli_abort(c(
      "{.arg vardir} is required.",
      "i" = "The test compares Fay-Herriot models, which need the sampling variances of the direct estimates."
    ))
  }
  if (!is.numeric(B) || length(B) != 1 || is.na(B) || B < 0) {
    cli::cli_abort("{.arg B} must be a non-negative number of bootstrap replicates.")
  }
  B <- as.integer(B)
  # A seed leaves the random number stream of the session as it was at the call
  # (the fits below may start one)
  if (B > 0 && !is.null(seed)) {
    old_seed <- if (exists(".Random.seed", envir = globalenv())) get(".Random.seed", envir = globalenv()) else NULL
    on.exit(
      if (is.null(old_seed)) rm(".Random.seed", envir = globalenv()) else assign(".Random.seed", old_seed, envir = globalenv()),
      add = TRUE
    )
  }

  if (is.null(W)) {
    if (inherits(data, "sf")) {
      cli::cli_alert_info("Argument {.arg W} not provided; automatically constructing Queen spatial weights from {.cls sf} polygon geometry.")
      W <- create_weights(data, method = "queen", style = "W")
    } else {
      cli::cli_abort("Spatial weight matrix {.arg W} must be provided when {.arg data} is not an {.cls sf} polygon object.")
    }
  }
  W_mat <- as.matrix(W)
  n_total <- nrow(data)
  if (nrow(W_mat) != n_total || ncol(W_mat) != n_total) {
    cli::cli_abort(
      "Dimensions of {.arg W} ({nrow(W_mat)} x {ncol(W_mat)}) must match the number of rows in {.arg data} ({n_total})."
    )
  }

  vardir_vec <- if (inherits(vardir, "gvf_smooth")) vardir$smooth_vardir else .get_variable(data, vardir)

  mf <- stats::model.frame(formula, data, na.action = stats::na.pass)
  .check_no_offset(attr(mf, "terms"))
  y <- stats::model.response(mf, "numeric")
  X <- stats::model.matrix(attr(mf, "terms"), mf)
  sampled <- !is.na(y)
  n <- sum(sampled)
  if (n < 5) {
    cli::cli_abort("At least 5 sampled observations are required to conduct spatial tests.")
  }
  if (anyNA(X[sampled, , drop = FALSE])) {
    cli::cli_abort("Auxiliary variables in {.arg formula} contain NA values for sampled domains.")
  }

  # FH and SFH fitted by ML: the log-likelihoods form the likelihood ratio
  fit_pair <- function(f, d, mse) {
    mse_type <- if (mse) "analytical" else "none"
    list(
      fh = suppressMessages(eblup_fh(
        formula = f, vardir = vardir_vec, data = d, method = "ML",
        mse_type = mse_type, print_result = FALSE
      )),
      sfh = suppressMessages(suppressWarnings(eblup_sfh(
        formula = f, vardir = vardir_vec, data = d, W = W_mat, method = "ML",
        mse_type = mse_type, print_result = FALSE
      )))
    )
  }
  lr_stat <- function(fits) {
    ll_fh <- as.numeric(fits$fh$goodness["loglikelihood"])
    ll_sfh <- as.numeric(fits$sfh$goodness["loglikelihood"])
    max(0, 2 * (ll_sfh - ll_fh))
  }

  fits <- fit_pair(formula, data, mse = TRUE)
  fit_fh <- fits$fh
  fit_sfh <- fits$sfh
  lrt_stat <- lr_stat(fits)
  lrt <- list(statistic = lrt_stat, df = 1L, p_value = stats::pchisq(lrt_stat, df = 1, lower.tail = FALSE))

  beta <- fit_fh$estcoef$beta
  s2u <- as.numeric(fit_fh$random_effect_var)

  # Parametric bootstrap under H0 (rho = 0): simulate from the FH fit, refit both
  if (B > 0) {
    if (!is.null(seed)) set.seed(seed)
    f_star <- formula
    f_star[[2]] <- as.name("..y_star..")
    d_star <- data
    mu <- as.numeric(X[sampled, , drop = FALSE] %*% beta)
    lr_boot <- rep(NA_real_, B)
    for (b in seq_len(B)) {
      y_star <- rep(NA_real_, n_total)
      y_star[sampled] <- mu + stats::rnorm(n, 0, sqrt(s2u)) + stats::rnorm(n, 0, sqrt(vardir_vec[sampled]))
      d_star[["..y_star.."]] <- y_star
      lr_boot[b] <- tryCatch(lr_stat(fit_pair(f_star, d_star, mse = FALSE)), error = function(e) NA_real_)
    }
    n_ok <- sum(!is.na(lr_boot))
    if (n_ok < B) {
      cli::cli_warn("{B - n_ok} of {B} bootstrap replicate{?s} failed to fit and {?was/were} dropped.")
    }
    if (n_ok == 0) {
      cli::cli_abort("No bootstrap replicate could be fitted.")
    }
    lrt$p_value_boot <- (1 + sum(lr_boot >= lrt_stat, na.rm = TRUE)) / (1 + n_ok)
    lrt$B <- n_ok
  }

  model_comparison <- list(
    ll_fh = as.numeric(fit_fh$goodness["loglikelihood"]),
    ll_sfh = as.numeric(fit_sfh$goodness["loglikelihood"]),
    aic_fh = as.numeric(fit_fh$goodness["AIC"]),
    aic_sfh = as.numeric(fit_sfh$goodness["AIC"]),
    bic_fh = as.numeric(fit_fh$goodness["BIC"]),
    bic_sfh = as.numeric(fit_sfh$goodness["BIC"]),
    rho = as.numeric(fit_sfh$rho),
    sigma2_u_fh = s2u,
    sigma2_u_sfh = as.numeric(fit_sfh$random_effect_var),
    method = "ML"
  )
  model_comparison$delta_aic <- model_comparison$aic_sfh - model_comparison$aic_fh
  model_comparison$delta_bic <- model_comparison$bic_sfh - model_comparison$bic_fh

  # Practical impact on the estimates
  e_fh <- fit_fh$df_eblup
  e_sfh <- fit_sfh$df_eblup[match(e_fh$domain, fit_sfh$df_eblup$domain), ]
  tab <- data.frame(
    domain = e_fh$domain,
    sampled = !is.na(e_fh$y),
    eblup_fh = e_fh$eblup,
    eblup_sfh = e_sfh$eblup,
    mse_fh = e_fh$mse,
    mse_sfh = e_sfh$mse
  )
  tab$change_se <- abs(tab$eblup_sfh - tab$eblup_fh) / sqrt(tab$mse_fh)
  impact <- list(
    table = tab,
    median = stats::median(tab$change_se, na.rm = TRUE),
    max = max(tab$change_se, na.rm = TRUE),
    mse_ratio = stats::median(tab$mse_sfh / tab$mse_fh, na.rm = TRUE)
  )

  # Descriptive: Moran's I of the standardised marginal FH residuals
  r <- (y[sampled] - as.numeric(X[sampled, , drop = FALSE] %*% beta)) / sqrt(s2u + vardir_vec[sampled])
  residual_moran <- .moran_test(r, W_mat[sampled, sampled, drop = FALSE])

  p_dec <- lrt$p_value_boot %||% lrt$p_value
  spatial_rec <- !is.na(p_dec) && p_dec < alpha
  at_bound <- abs(model_comparison$rho) > 0.99
  reason <- if (spatial_rec) {
    "The likelihood ratio test of rho = 0 rejects the standard Fay-Herriot model: the area effects are spatially correlated."
  } else {
    "The likelihood ratio test of rho = 0 does not reject the standard Fay-Herriot model. A standard model is sufficient."
  }
  if (at_bound && B == 0) {
    reason <- paste(reason, "The estimate of rho is at the bound of its range, where the chi-squared approximation is unreliable: use B > 0.")
  }

  out <- list(
    lrt = lrt,
    model_comparison = model_comparison,
    impact = impact,
    residual_moran = residual_moran,
    spatial_recommended = spatial_rec,
    reason = reason,
    alpha = alpha,
    n = n,
    W = W_mat,
    formula = formula,
    call = call
  )
  class(out) <- c("fastsae_spatial_test", "list")
  out
}

#' Moran's I with the randomisation variance of Cliff and Ord (1981), two-sided p-value
#' @noRd
.moran_test <- function(z, W) {
  n <- length(z)
  z <- z - mean(z)
  denom <- sum(z^2)
  s0 <- sum(W)
  if (n < 4 || s0 <= 0 || denom <= 0) {
    return(list(I = NA_real_, expected = NA_real_, sd = NA_real_, z = NA_real_, p_value = NA_real_))
  }
  # tr(W^2 + W'W) == sum(W^2) + sum(W * t(W)) == s1 in Cliff & Ord (1981)
  s1 <- sum(W^2) + sum(W * t(W))
  s2 <- sum((rowSums(W) + colSums(W))^2)
  e_i <- -1 / (n - 1)
  moran_i <- (n / s0) * sum(z * (W %*% z)) / denom
  kurt <- n * sum(z^4) / denom^2
  var_i <- (n * ((n^2 - 3 * n + 3) * s1 - n * s2 + 3 * s0^2) -
    kurt * ((n^2 - n) * s1 - 2 * n * s2 + 6 * s0^2)) /
    ((n - 1) * (n - 2) * (n - 3) * s0^2) - e_i^2
  var_i <- max(1e-10, var_i)
  z_stat <- (moran_i - e_i) / sqrt(var_i)
  list(I = moran_i, expected = e_i, sd = sqrt(var_i), z = z_stat, p_value = 2 * stats::pnorm(-abs(z_stat)))
}

#' @export
print.fastsae_spatial_test <- function(x, ...) {
  cli::cli_h1("Spatial Fay-Herriot Test (fastsae)")
  mc <- x$model_comparison
  lrt <- x$lrt

  cli::cli_h2("1. Likelihood ratio test of rho = 0 (FH vs Spatial FH, ML)")
  bullets <- c(
    "*" = "Standard FH:       sigma2_u = {.val {round(mc$sigma2_u_fh, 4)}}, logLik = {.val {round(mc$ll_fh, 2)}}, AIC = {.val {round(mc$aic_fh, 2)}}",
    "*" = "Spatial FH (SAR):  sigma2_u = {.val {round(mc$sigma2_u_sfh, 4)}}, rho = {.val {round(mc$rho, 4)}}, logLik = {.val {round(mc$ll_sfh, 2)}}, AIC = {.val {round(mc$aic_sfh, 2)}}",
    "*" = "LR = {.val {round(lrt$statistic, 3)}} (df = 1), asymptotic p-value = {format.pval(lrt$p_value, digits = 4)}"
  )
  if (!is.null(lrt$p_value_boot)) {
    bullets <- c(bullets, "*" = "Parametric bootstrap p-value = {format.pval(lrt$p_value_boot, digits = 4)} ({lrt$B} replicates)")
  }
  bullets <- c(bullets, "*" = "Delta AIC = {.val {round(mc$delta_aic, 2)}}, Delta BIC = {.val {round(mc$delta_bic, 2)}} (Spatial FH minus FH)")
  cli::cli_bullets(bullets)

  cli::cli_h2("2. Impact on the estimates")
  im <- x$impact
  cli::cli_bullets(c(
    "*" = "|EBLUP_SFH - EBLUP_FH| / sqrt(MSE_FH): median {.val {round(im$median, 3)}}, max {.val {round(im$max, 3)}}",
    "*" = "Median MSE ratio (SFH / FH): {.val {round(im$mse_ratio, 3)}}"
  ))

  rmo <- x$residual_moran
  if (!is.na(rmo$I)) {
    cli::cli_h2("3. Residual Moran's I (descriptive)")
    cli::cli_bullets(c(
      "*" = "Standardised FH residuals: I = {.val {round(rmo$I, 4)}} (expected {.val {round(rmo$expected, 4)}}), p-value = {format.pval(rmo$p_value, digits = 4)}"
    ))
  }

  cli::cli_h2("Recommendation (alpha = {x$alpha})")
  if (x$spatial_recommended) {
    cli::cli_alert_success("Spatial model recommended.")
    cli::cli_bullets(c(
      "v" = "{x$reason}",
      "i" = "Use {.code eblup_sfh()}, or {.code hb_area(spatial = 'sar')} / {.code 'bym2'}; check the impact above."
    ))
  } else {
    cli::cli_alert_info("Standard model sufficient.")
    cli::cli_bullets(c("v" = "{x$reason}", "i" = "Use {.code eblup_fh()}."))
  }
  invisible(x)
}
