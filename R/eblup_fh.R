#' Empirical Best Linear Unbiased Prediction based on a Fay-Herriot Model.
#'
#' @description This function gives the Empirical Best Linear Unbiased Prediction (EBLUP) or Empirical Best (EB) predictor under normality based on a Fay-Herriot model.
#'
#' @param formula an object of class formula that contains a description of the model to be fitted.
#' @param data a data frame or a data frame extension (e.g. a tibble).
#' @param vardir sampling variances of the direct estimates: a numeric vector, the name of a
#'   column of \code{data}, a one-sided formula (e.g. \code{~vardir}) or a
#'   \code{\link{gvf_smooth}} object, whose smoothed variances are then used.
#' @param domain vector, column name or one-sided formula referencing a domain names column
#'   in \code{data}. If NULL, the domains are numbered consecutively.
#' @param method Fitting method can be chosen between 'ML' and 'REML'.
#' @param transform Character string specifying data transformation for the response:
#'   \code{"none"} (default) or \code{"log"} (Log-Fay-Herriot model). With \code{"log"} the
#'   estimate is back-transformed as \eqn{\exp(\tilde\mu + \hat g_1/2)} with
#'   \eqn{g_1 = \sigma^2_u(1-\gamma)} (\eqn{\sigma^2_u/2} for unsampled domains), i.e. the
#'   conditional-mean correction under the log-normal model (cf. Slud & Maiti, 2006); it
#'   does not include the additional O(1/m) terms for the estimation of \eqn{\beta} and
#'   \eqn{\sigma^2_u}. The MSE on the original scale is the delta-method approximation
#'   \eqn{\hat\theta^2 \cdot mse_{log}}.
#' @param mse_type MSE estimator: \code{"analytical"} (default; Prasad-Rao, with the
#'   Datta-Lahiri bias correction for ML, as in \code{sae::mseFH()}) or \code{"none"}
#'   (no MSE; \code{mse} and \code{rse} are \code{NA}).
#' @param maxiter maximum number of iterations allowed in the Fisher-scoring algorithm.
#' @param precision convergence tolerance limit for the Fisher-scoring algorithm.
#' @param print_result print coefficient or not, default value is TRUE.
#' @param self_benchmark Logical. If \code{TRUE}, fits a self-benchmarking model via the
#'   augmented model approach (Wang, Fuller, and Qu, 2008; Rao and Molina, 2015, Sec 10.5.1),
#'   ensuring that the weighted aggregate of small area estimates automatically matches the direct
#'   survey aggregate or specified benchmark targets without post-hoc adjustment. With
#'   \code{transform = "log"} that constraint would hold on the log scale only, so instead the
#'   back-transformed estimates are ratio-benchmarked on the original scale (exact constraint;
#'   MSE scaled by the squared group ratio; the unbenchmarked estimate is kept in
#'   \code{eblup_unbenchmarked}).
#' @param benchmark_weight Optional vector, column name, or one-sided formula referencing the domain
#'   benchmarking weights in \code{data} (e.g. population sizes or shares). Defaults to equal weights.
#' @param benchmark_target Optional numeric scalar or named vector specifying fixed aggregate
#'   benchmark target(s). If \code{NULL} (default), calibrates to the weighted aggregate of the direct estimates.
#'   With \code{benchmark_group}, names are matched to the groups, and every group with sampled
#'   areas needs a target; without names, one value applies to every group and several follow
#'   the order in which the groups appear in \code{data}.
#' @param benchmark_group Optional vector, column name, or one-sided formula referencing the
#'   grouping / stratum column in \code{data} (e.g. province) for group-specific self-benchmarking.
#'
#' @returns The function returns a list with the following objects:
#' \code{estcoef} a data frame with the estimated model coefficients (\code{beta}), their
#'    standard errors (\code{std.error}, repeated as \code{stderr_beta} for compatibility
#'    with fastsae 0.1.0), z-statistics (\code{zvalue}) and normal p-values (\code{pvalue}),
#' \code{random_effect_var} estimated random effect variance,
#' \code{goodness} named vector: \code{loglikelihood} (the full Gaussian log-likelihood at the
#'    estimates, for ML and REML fits alike), \code{AIC} and \code{BIC} computed from it, as
#'    \pkg{sae} does and as in Marhuenda, Morales and Pardo (2014). The restricted (REML)
#'    likelihood is not reported: it depends on the covariates through X, so it cannot
#'    compare models with different covariates.,
#' \code{df_eblup} a data frame with one row per domain: \cr
#'    * \code{domain} domain identifier \cr
#'    * \code{y} direct estimate (\code{NA} for unsampled domains) \cr
#'    * \code{eblup} estimated results for each area \cr
#'    * \code{random_effect} random effect for each area \cr
#'    * \code{vardir} sampling variance of the direct estimate \cr
#'    * \code{mse} Mean Square Error \cr
#'    * \code{rse} Relative Standard Error (%) \cr
#'    * \code{eblup_log}, \code{mse_log} EBLUP and MSE on the log scale (\code{transform = "log"}) \cr
#'    * \code{eblup_unbenchmarked} the estimate before ratio benchmarking (\code{transform = "log"}
#'      with self-benchmarking) \cr
#' \code{convergence}, \code{n_iter} whether Fisher scoring converged, and its iterations, \cr
#' \code{model}, \code{method}, \code{transform}, \code{mse_type}, \code{formula}, \code{call},
#'    \code{data} the settings, the matched call and the data used, \cr
#' \code{self_benchmark} logical indicating whether self-benchmarking was active, \cr
#' \code{benchmark_summary} summary table of benchmark calibration (if self-benchmarking). \cr
#'
#' @details
#' The Fay-Herriot model is \eqn{y_d = x_d'\beta + u_d + e_d}, with
#' \eqn{u_d \sim N(0, \sigma^2_u)} and sampling errors \eqn{e_d \sim N(0, \psi_d)} with
#' known variances \eqn{\psi_d} (\code{vardir}). The EBLUP is
#' \eqn{\hat\theta_d = \hat\gamma_d y_d + (1 - \hat\gamma_d) x_d'\hat\beta} with
#' \eqn{\hat\gamma_d = \hat\sigma^2_u / (\hat\sigma^2_u + \psi_d)}. Domains whose response is
#' \code{NA} are not sampled and get the synthetic estimate \eqn{x_d'\hat\beta}.
#'
#' The analytical MSE is \eqn{g_1 + g_2 + 2 g_3} (Prasad and Rao, 1990, for REML as shown by
#' Datta and Lahiri, 2000), minus the bias term of Datta and Lahiri (2000) for ML.
#'
#' The random effect variance is estimated by (RE)ML and truncated at 0, as in \pkg{sae}.
#' An estimate of 0 makes every EBLUP the synthetic estimate, and the MSE estimates can
#' then understate the error; the function says so with a message. Such estimates are
#' common with few areas or large sampling variances (Li and Lahiri, 2010).
#'
#' @references
#' \enumerate{
#'  \item Datta, G. S., and Lahiri, P. (2000). A unified measure of uncertainty of estimated best
#'    linear unbiased predictors in small area estimation problems. \emph{Statistica Sinica}, 10(2),
#'    613-627.
#'  \item Fay, R. E., and Herriot, R. A. (1979). Estimates of income for small places: an
#'    application of James-Stein procedures to census data. \emph{Journal of the American
#'    Statistical Association}, 74(366), 269-277.
#'  \item Li, H., and Lahiri, P. (2010). An adjusted maximum likelihood method for solving
#'    small area estimation problems. \emph{Journal of Multivariate Analysis}, 101(4), 882-892.
#'  \item Marhuenda, Y., Morales, D., & Pardo, M. C. (2014). Information criteria for Fay-Herriot model selection. \emph{Computational Statistics & Data Analysis}, 70, 268-280.
#'  \item Prasad, N. G. N., and Rao, J. N. K. (1990). The estimation of the mean squared error of
#'    small-area estimators. \emph{Journal of the American Statistical Association}, 85(409),
#'    163-171.
#'  \item Rao, J. N. K., & Molina, I. (2015). Small area estimation. John Wiley & Sons.
#'  \item Slud, E. V., & Maiti, T. (2006). Mean-squared error estimation in transformed
#'    Fay-Herriot models. \emph{Journal of the Royal Statistical Society: Series B}, 68(2), 239-257.
#'  \item Wang, J., Fuller, W. A., and Qu, Y. (2008). Small area estimation under a restriction.
#'    \emph{Survey Methodology}, 34(1), 29-36.
#' }
#'
#' @seealso \code{\link{eblup_sfh}} for spatially correlated area effects,
#'   \code{\link{hb_area}} for the hierarchical Bayes counterpart, \code{\link{benchmark_sae}}.
#' @export
#' @examples
#' library(fastsae)
#'
#' # Standard Fay-Herriot model
#' m1 <- eblup_fh(
#'   y ~ x1 + x2 + x3,
#'   data = mys,
#'   vardir = "vardir"
#' )
#'
#' # Log-Fay-Herriot (conditional-mean back-transformation)
#' m_log <- eblup_fh(
#'   y ~ x1 + x2 + x3,
#'   data = mys,
#'   vardir = "vardir",
#'   transform = "log"
#' )
#'
#' # Self-benchmarking Fay-Herriot model (the sample sizes n of mys are used only for
#' # illustration; benchmarking normally weights the areas by population shares)
#' m1_bench <- eblup_fh(
#'   y ~ x1 + x2 + x3,
#'   data = mys,
#'   vardir = "vardir",
#'   self_benchmark = TRUE,
#'   benchmark_weight = "n"
#' )
#'
#' @md
eblup_fh <- function(
  formula,
  vardir,
  domain = NULL,
  data,
  method = c("REML", "ML"),
  transform = c("none", "log"),
  mse_type = c("analytical", "none"),
  maxiter = 100,
  precision = 1e-4,
  print_result = TRUE,
  self_benchmark = FALSE,
  benchmark_weight = NULL,
  benchmark_target = NULL,
  benchmark_group = NULL
) {
  method <- match.arg(method, choices = c("REML", "ML"))
  transform <- match.arg(transform, choices = c("none", "log"))
  mse_type <- match.arg(mse_type, choices = c("analytical", "none"))

  if (is.null(domain)) {
    domain <- 1:nrow(data)
  } else {
    domain <- .get_variable(data, domain)
    .check_unique_domain(domain)
  }

  # model frame & validasi
  mf <- stats::model.frame(formula, data, na.action = stats::na.pass)
  .check_no_offset(attr(mf, "terms"))

  if (inherits(vardir, "gvf_smooth") || inherits(vardir, "fastsae_gvf")) {
    vardir <- vardir$smooth_vardir
  } else {
    vardir <- .get_variable(data, vardir)
  }

  if (nrow(mf) != length(vardir)) {
    cli::cli_abort("Length of 'vardir' must equal number of observations in data ({nrow(mf)} vs {length(vardir)}).")
  }

  y <- stats::model.response(mf, "numeric")
  y_orig <- y
  vardir_orig <- vardir

  if (transform == "log") {
    if (any(y[!is.na(y)] <= 0)) {
      cli::cli_abort("Log transformation requires strictly positive response values (y > 0).")
    }
    y_log <- ifelse(is.na(y), NA_real_, log(y))
    vardir_log <- ifelse(is.na(y), vardir, vardir / (y^2))
    y <- y_log
    vardir <- vardir_log
  }

  # Self-benchmarking setup (Wang, Fuller, and Qu, 2008)
  # Identity scale: WFQ augmented model (exact for the linear EBLUP).
  # Log scale: the WFQ constraint would hold on the log scale only, so the
  # model is fitted unaugmented and the back-transformed estimates are
  # ratio-benchmarked on the original scale (exact constraint).
  sb_info <- NULL
  if (isTRUE(self_benchmark)) {
    sb_info <- .setup_self_benchmark(
      data = data,
      formula = formula,
      y = if (transform == "log") y_orig else y,
      vardir = vardir,
      weight = benchmark_weight,
      target = benchmark_target,
      group = benchmark_group
    )
    if (transform == "none") {
      data <- sb_info$data_aug
      formula <- sb_info$formula_aug
      mf <- stats::model.frame(formula, data, na.action = stats::na.pass)
      y <- stats::model.response(mf, "numeric")
    }
  }

  X <- stats::model.matrix(attr(mf, "terms"), mf)

  .check_covariates_na(X, "area")
  .check_area_inputs(X, y, vardir)

  res <- .eblup_core(
    Xall = X,
    yall = y,
    vardirall = vardir,
    method = method,
    maxiter = maxiter,
    precision = precision
  )
  .inform_zero_variance(res$random_effect_var)

  # attach metadata
  row.names(res$estcoef) <- colnames(X)
  res$formula <- formula
  res$model <- if (transform == "log") "Log-FH" else "FH"
  res$method <- method
  res$transform <- transform
  res$mse_type <- mse_type

  if (transform == "log") {
    # Back-transformation exp(mu~ + g1/2): conditional-mean correction under the
    # log-normal model (cf. Slud & Maiti, 2006), without their O(1/m) terms
    sigma2_u <- res$random_effect_var
    mu_star <- res$df_eblup$eblup
    mse_star <- res$df_eblup$mse
    # Unsampled areas get the synthetic predictor, so gamma = 0 there (their
    # vardir is not on the log scale and must not enter the correction).
    gamma_star <- ifelse(is.na(y) | is.na(vardir) | vardir <= 0, 0.0, sigma2_u / (sigma2_u + vardir))

    eblup_orig <- exp(mu_star + 0.5 * sigma2_u * (1.0 - gamma_star))
    mse_orig <- (eblup_orig^2) * mse_star
    rse_orig <- ifelse(eblup_orig < .Machine$double.eps, NA_real_, sqrt(mse_orig) / eblup_orig * 100)

    res$df_eblup$eblup_log <- mu_star
    res$df_eblup$mse_log <- mse_star
    res$df_eblup$eblup <- eblup_orig
    res$df_eblup$mse <- mse_orig
    res$df_eblup$rse <- rse_orig
    res$df_eblup$y <- y_orig
    res$df_eblup$vardir <- vardir_orig

    if (!is.null(sb_info)) {
      # ratio benchmarking on the original scale: theta_bm = c_g * theta, so
      # (treating the group factor c_g as fixed) MSE_bm = c_g^2 * MSE
      bm <- as.vector(.benchmark_adjust(matrix(eblup_orig, ncol = 1), sb_info, "ratio"))
      c_g <- ifelse(eblup_orig > 0, bm / eblup_orig, 1)
      res$df_eblup$eblup_unbenchmarked <- eblup_orig
      res$df_eblup$eblup <- bm
      res$df_eblup$mse <- c_g^2 * mse_orig
      res$df_eblup$rse <- ifelse(bm < .Machine$double.eps, NA_real_, sqrt(res$df_eblup$mse) / bm * 100)
    }
  }

  # Add domain identifier as first column in df_eblup
  res$df_eblup$domain <- domain
  cols_order <- c(
    "domain", "y", "eblup", "vardir", "random_effect", "mse", "rse", "eblup_log", "mse_log",
    "eblup_unbenchmarked"
  )
  res$df_eblup <- res$df_eblup[, intersect(cols_order, names(res$df_eblup))]
  if (mse_type == "none") res$df_eblup <- .drop_mse(res$df_eblup)

  if (!is.null(sb_info)) {
    res$self_benchmark <- TRUE
    res$benchmark_weight <- benchmark_weight
    res$benchmark_target <- benchmark_target
    res$benchmark_group <- benchmark_group
    res$benchmark_summary <- .compute_benchmark_summary(
      unique_groups = sb_info$unique_groups,
      group_vec = sb_info$group_vec,
      w_norm = sb_info$w_norm,
      y = sb_info$original_y,
      target_vec = sb_info$target_vec,
      estimates = res$df_eblup$eblup
    )
    res$df_eblup$y <- sb_info$original_y
  }

  res$call <- match.call()
  res$data <- data
  class(res) <- "fastsae"

  if (!res$convergence) {
    .warn_no_convergence(res$n_iter)
    return(res)
  }

  if (print_result) {
    print(res)
  }
  return(res)
}
