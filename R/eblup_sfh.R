#' Empirical Best Linear Unbiased Prediction based on a Spatial Fay-Herriot Model.
#'
#' @description This function gives the Spatial Empirical Best Linear Unbiased Prediction (EBLUP) or Empirical Best (EB) predictor under normality based on a Fay-Herriot model.
#'
#' @references
#' \enumerate{
#'  \item Li, H., and Lahiri, P. (2010). An adjusted maximum likelihood method for solving
#'    small area estimation problems. \emph{Journal of Multivariate Analysis}, 101(4), 882-892.
#'  \item Marhuenda, Y., Morales, D., & Pardo, M. C. (2014). Information criteria for Fay-Herriot model selection. \emph{Computational Statistics & Data Analysis}, 70, 268-280.
#'  \item Molina, I., Salvati, N., & Pratesi, M. (2009). Bootstrap for estimating the MSE of the
#'    spatial EBLUP. \emph{Computational Statistics}, 24(3), 441-458.
#'  \item Petrucci, A., & Salvati, N. (2006). Small area estimation for spatial correlation in
#'    watershed erosion assessment. \emph{Journal of Agricultural, Biological, and Environmental
#'    Statistics}, 11(2), 169-182.
#'  \item Pratesi, M., & Salvati, N. (2008). Small area estimation: the EBLUP estimator based on
#'    spatially correlated random area effects. \emph{Statistical Methods & Applications}, 17(1),
#'    113-141.
#'  \item Rao, J. N., & Molina, I. (2015). Small area estimation. John Wiley & Sons.
#'  \item Singh, B. B., Shukla, G. K., & Kundu, D. (2005). Spatio-temporal models in small area
#'    estimation. \emph{Survey Methodology}, 31(2), 183-195.
#' }
#'
#' @param formula an object of class formula that contains a description of the model to be fitted. The variables included in the formula must be contained in the data.
#' @param data a data frame or a data frame extension (e.g. a tibble).
#' @param vardir sampling variances of the direct estimates: a numeric vector, the name of a
#'   column of \code{data} or a one-sided formula (e.g. \code{~vardir}).
#' @param domain vector, column name or one-sided formula referencing a domain names column
#'   in \code{data}. If NULL, the domains are numbered consecutively.
#' @param method Fitting method can be chosen between 'ML' and 'REML'.
#' @param W A square matrix with dimension equal to the TOTAL number of domains in `data`
#' (including any unsampled domains where the response is `NA`). It should contain the
#' row-standardized spatial weights (proximities) between ALL domains, with values ranging
#' from 0 to 1. Rows and columns must be ordered consistently with the domain identifiers in
#' `data`. Do NOT pre-subset `W` to sampled domains only -- unsampled domains' spatial MSE/
#' prediction relies on their relation (in `W`) to sampled neighbors.
#' @param mse_type MSE estimator: "analytical" (default), "pbmse" (parametric bootstrap),
#'   "npbmse" (nonparametric bootstrap) or "none" (no MSE; `mse` and `rse` are `NA`).
#' When there are unsampled domains, "pbmse"/"npbmse" bootstrap MSE is only defined for the
#' sampled domains; unsampled domains automatically get a full-spatial synthetic (kriging)
#' prediction and analytical MSE merged into the result.
#' @param mse_method Deprecated (fastsae 1.0.0); use `mse_type`.
#' @param B Number of bootstrap replications when mse_type = "pbmse" or "npbmse".
#' @param n_threads Number of threads used in parallel computation (default 1).
#'   Values less than or equal to 0 use all available cores.
#' @param seed Integer seed for bootstrap resampling; \code{-1} (default) sets no seed. A fixed
#'   seed does not change the random number stream of the session.
#' @param maxiter maximum number of iterations allowed in the Fisher-scoring algorithm. Default is 100 iterations.
#' @param precision convergence tolerance limit for the Fisher-scoring algorithm. Default value is 0.0001.
#' @param self_benchmark Logical. If \code{TRUE}, fits a self-benchmarking model via the
#'   augmented model approach (Wang, Fuller, and Qu, 2008; Rao and Molina, 2015, Sec 10.5.1),
#'   ensuring that the weighted aggregate of small area estimates automatically matches the direct
#'   survey aggregate or specified benchmark targets without post-hoc adjustment.
#' @param benchmark_weight Optional vector, column name, or one-sided formula referencing the domain
#'   benchmarking weights in \code{data} (e.g. population sizes or shares). Defaults to equal weights.
#' @param benchmark_target Optional numeric scalar or named vector specifying fixed aggregate
#'   benchmark target(s). If \code{NULL} (default), calibrates to the weighted aggregate of the direct estimates.
#'   With \code{benchmark_group}, names are matched to the groups, and every group with sampled
#'   areas needs a target; without names, one value applies to every group and several follow
#'   the order in which the groups appear in \code{data}.
#' @param benchmark_group Optional vector, column name, or one-sided formula referencing the
#'   grouping / stratum column in \code{data} (e.g. province) for group-specific self-benchmarking.
#' @param print_result print coefficient or not, default value is TRUE.
#'
#' @returns The function returns a list with the following objects:
#' \code{estcoef} a data frame with the estimated model coefficients (\code{beta}), their
#'    asymptotic standard errors (\code{std.error}, repeated as \code{stderr_beta} for
#'    compatibility with fastsae 0.1.0), the z-statistics (\code{zvalue}) and the normal
#'    p-values (\code{pvalue}) \cr
#' \code{random_effect_var} estimated random effect variance \cr
#' \code{rho} estimated spatial autocorrelation parameter \cr
#' \code{estvarcomp} a data frame with parameter, estimate, and std.error \cr
#' \code{goodness} named vector: \code{loglikelihood} (the full Gaussian log-likelihood at the
#'    estimates, for ML and REML fits alike), \code{AIC} and \code{BIC} computed from it, as
#'    \pkg{sae} does and as in Marhuenda, Morales and Pardo (2014). The restricted (REML)
#'    likelihood is not reported: it depends on the covariates through X, so it cannot
#'    compare models with different covariates. \cr
#' \code{df_eblup} a data frame with one row per domain: \cr
#'    * \code{domain} domain identifier \cr
#'    * \code{y} direct estimate (\code{NA} for unsampled domains) \cr
#'    * \code{eblup} estimated results for each area \cr
#'    * \code{random_effect} random effect for each area \cr
#'    * \code{vardir} sampling variance of the direct estimate \cr
#'    * \code{mse} Mean Square Error (the bootstrap MSE for \code{"pbmse"}/\code{"npbmse"}) \cr
#'    * \code{rse} Relative Standard Error (%) \cr
#'    * \code{mse_pb} or \code{mse_npb} Parametric / Non Parametric bootstrap MSE\cr
#'    * \code{mse_pbbc} or \code{mse_npbbc} Bias Corrected Parametric / Non Parametric bootstrap MSE \cr
#' \code{convergence}, \code{n_iter} whether the fit converged, and its iterations, \cr
#' \code{model}, \code{method}, \code{mse_type}, \code{formula}, \code{call}, \code{data},
#'    \code{W} the settings, the matched call, the data and the weight matrix used. \cr
#'
#' @details
#' The spatial Fay-Herriot model (Petrucci and Salvati, 2006; Pratesi and Salvati, 2008) is
#' \eqn{y = X\beta + u + e} with a simultaneous autoregressive area effect
#' \eqn{u = \rho W u + \varepsilon}, \eqn{\varepsilon \sim N(0, \sigma^2 I)}, and sampling errors
#' \eqn{e \sim N(0, \mathrm{diag}(\psi_d))} with known \eqn{\psi_d} (\code{vardir}).
#' When the response is \code{NA}, that domain is treated as unsampled: it is
#' predicted with a full-spatial synthetic (kriging) estimator that borrows strength from
#' sampled neighbors via `W`. The SAR process is defined on all domains of `W`, so the
#' sampled domains have covariance \eqn{\sigma^2 \Sigma[s,s]} with
#' \eqn{\Sigma = [(I - \rho W')(I - \rho W)]^{-1}}.
#'
#' An estimate \eqn{\hat\sigma^2 = 0} makes the EBLUPs synthetic estimates, and the MSE
#' estimates can then understate the error; the function says so with a message (see
#' Li and Lahiri, 2010).
#'
#' Analytical MSE. Sampled domains: \eqn{g_1 + g_2 + 2 g_3 - g_4} (Singh et al., 2005;
#' as \code{sae::mseSFH}; the bootstrap MSEs are those of Molina et al., 2009), minus \eqn{b_{ML}'\nabla g_1} for ML. Unsampled domains:
#' \eqn{g_1 + g_2 + g_3 - \frac{1}{2}\mathrm{tr}(I^{-1}\nabla^2 g_1)} (minus
#' \eqn{b_{ML}'\nabla g_1} for ML), with \eqn{g_3} from the exact derivative of the
#' kriging predictor; for sampled domains this second-order form agrees, up to o(1/m), with
#' \eqn{g_1 + g_2 + 2 g_3 - g_4}. The inverse information used for \eqn{g_3} and
#' \eqn{b_{ML}} is the one of the fitting method: REML information for REML and ML
#' information for ML. (\code{sae::mseSFH} uses the REML information also for ML; the two
#' agree asymptotically, but with few domains, or \eqn{\hat\sigma^2 \approx 0} with
#' \eqn{\hat\rho \approx 1}, the REML choice can make the ML bias term explode. Hence, for
#' \code{method = "ML"}, the MSE differs from \code{sae::mseSFH}; REML results agree.)
#'
#' When \eqn{\hat\rho} lies on the boundary (\eqn{|\hat\rho| \ge 0.999}, or reported as
#' \eqn{-1}), the Prasad-Rao expansion in \eqn{\rho} is not valid and can explode, so
#' \eqn{\rho} is treated as fixed: only the \eqn{\sigma^2} block of the information is
#' inverted, which removes the \eqn{\rho} terms from \eqn{g_3}, \eqn{g_4} and
#' \eqn{b_{ML}} (the standard error of \eqn{\rho} is then \code{NA}). In this case the
#' MSE differs from \code{sae::mseSFH}, which keeps those terms.
#'
#' If the classical (sae-compatible) Fisher scoring fails, or converges to a negative
#' \eqn{\sigma^2} (which \code{sae::eblupSFH} truncates to 0 without re-estimating
#' \eqn{\rho}), the (RE)ML likelihood is maximised under the constraints
#' \eqn{\sigma^2 \ge 0}, \eqn{|\rho| \le 0.999}. At \eqn{\sigma^2 = 0}, \eqn{\rho} is
#' unidentified, so a fit ending there is accepted only if the score of \eqn{\sigma^2} at
#' 0 is not positive on a grid of \eqn{\rho} (step 0.05); otherwise the maximisation is
#' restarted from the \eqn{\rho} with the largest score. A lower-bound estimate
#' \eqn{\rho = -0.999} is reported as \eqn{-1} (as \code{sae}) only when \eqn{I + W} is
#' non-singular (not for bipartite graphs such as a rook grid).
#'
#' Computation. No \eqn{D \times D} inverse is formed: with
#' \eqn{A = (I - \rho W')(I - \rho W)} and \eqn{M = A + \sigma^2 E'\Psi^{-1}E}
#' (\eqn{E} selects the sampled domains), \eqn{V^{-1} = \Psi^{-1} - \sigma^2\Psi^{-1}EM^{-1}E'\Psi^{-1}},
#' \eqn{g_1 = \sigma^2\,\mathrm{diag}(M^{-1})} and the remaining terms follow from Cholesky
#' solves with \eqn{A} and \eqn{M}. These are sparse for a sparse \code{W} (contiguity or
#' k-nearest-neighbour weights), which makes models with a few thousand domains feasible;
#' a dense \code{W} (e.g. inverse-distance weights) uses dense factorisations.
#'
#' @seealso \code{\link{eblup_fh}}, \code{\link{eblup_stfh}} for repeated surveys,
#'   \code{\link{spatial_test}} to check whether a spatial model is needed,
#'   \code{\link{create_weights}} to build \code{W}.
#' @export
#' @examples
#' library(fastsae)
#'
#' # Spatial Fay-Herriot model
#' m1 <- eblup_sfh(
#'   y ~ x1 + x2 + x3,
#'   data = mys,
#'   vardir = ~vardir,
#'   W = mys_proxmat
#' )
#'
#' # Spatial Fay-Herriot model with Parametric Bootstrap MSE
#' m2 <- eblup_sfh(
#'   y ~ x1 + x2 + x3,
#'   data = mys,
#'   vardir = ~vardir,
#'   mse_type = "pbmse",
#'   B = 50,
#'   W = mys_proxmat
#' )
#'
#' @md
eblup_sfh <- function(
  formula,
  vardir,
  domain = NULL,
  data,
  method = c("REML", "ML"),
  mse_type = c("analytical", "pbmse", "npbmse", "none"),
  W = NULL,
  B = 100,
  n_threads = 1,
  seed = -1,
  maxiter = 100,
  precision = 1e-4,
  self_benchmark = FALSE,
  benchmark_weight = NULL,
  benchmark_target = NULL,
  benchmark_group = NULL,
  print_result = TRUE,
  mse_method = lifecycle::deprecated()
) {
  method <- match.arg(toupper(method), choices = c("REML", "ML"))
  if (lifecycle::is_present(mse_method)) {
    lifecycle::deprecate_warn("1.0.0", "eblup_sfh(mse_method)", "eblup_sfh(mse_type)")
    mse_type <- mse_method
  }
  mse_type <- match.arg(tolower(mse_type), choices = c("analytical", "pbmse", "npbmse", "none"))
  if (is.null(domain)) {
    domain <- 1:nrow(data)
  } else {
    domain <- .get_variable(data, domain)
    .check_unique_domain(domain)
  }

  # model frame & validasi
  mf <- stats::model.frame(formula, data, na.action = stats::na.pass)
  .check_no_offset(attr(mf, "terms"))
  vardir <- .get_variable(data, vardir)


  if (nrow(mf) != length(vardir)) {
    cli::cli_abort("Length of 'vardir' must equal number of observations in data.")
  }

  y <- stats::model.response(mf, "numeric")

  sb_info <- NULL
  if (isTRUE(self_benchmark)) {
    sb_info <- .setup_self_benchmark(
      data = data,
      formula = formula,
      y = y,
      vardir = vardir,
      weight = benchmark_weight,
      target = benchmark_target,
      group = benchmark_group
    )
    data <- sb_info$data_aug
    formula <- sb_info$formula_aug
    mf <- stats::model.frame(formula, data, na.action = stats::na.pass)
    y <- stats::model.response(mf, "numeric")
  }

  X <- stats::model.matrix(attr(mf, "terms"), mf)

  .check_covariates_na(X, "area")

  .check_area_inputs(X, y, vardir)

  if (is.null(W)) {
    if (inherits(data, "sf")) {
      cli::cli_alert_info("Argument {.arg W} not provided; automatically constructing Queen spatial weights from {.cls sf} polygon geometry.")
      W <- create_weights(data, method = "queen", style = "W")
    } else {
      cli::cli_abort("Argument `W` (spatial weight matrix) must be provided.")
    }
  }

  n_total <- nrow(X)
  if (!is.matrix(W) || nrow(W) != n_total || ncol(W) != n_total) {
    cli::cli_abort(c(
      "`W` must be a square matrix with dimension equal to the total number of domains in `data` ({n_total}), including any unsampled ones.",
      "i" = "Got a {nrow(W)}x{ncol(W)} matrix. Do not pre-subset `W` to sampled domains only."
    ))
  }
  .check_proxmat(W, domain)


  idx_s <- !is.na(y)
  has_unsampled <- any(!idx_s)

  if (mse_type %in% c("pbmse", "npbmse")) {
    if (has_unsampled) {
      cli::cli_alert_info(
        "{sum(!idx_s)} unsampled domain(s) detected. Bootstrap MSE ({mse_type}) is computed for the {sum(idx_s)} sampled domain(s); unsampled domain(s) get a full-spatial synthetic (kriging) prediction and analytical MSE instead."
      )
    }

    # Data penuh (termasuk area tak-tersampel, y = NA) dan W penuh: proses SAR
    # didefinisikan pada SEMUA domain, sehingga fit, replikasi bootstrap, dan
    # prediksi kriging area tak-tersampel memakai model yang sama. Kolom
    # bootstrap (mse_pb/mse_pbbc atau mse_npb/mse_npbbc) bernilai NA untuk
    # area tak-tersampel; mse/rse mereka berasal dari kriging analitis.
    boot_fun <- if (mse_type == "pbmse") .seblup_pbmse else .seblup_npbmse
    res <- .with_seed(seed, boot_fun(
      Xall = X, yall = y, vardirall = vardir, method = method, W = W,
      maxiter = maxiter, precision = precision, B = B,
      n_threads = n_threads, seed = seed
    ))
  } else {
    res <- .seblup_core(
      Xall = X,
      yall = y,
      vardirall = vardir,
      method = method,
      Wall = W,
      maxiter = maxiter,
      precision = precision
    )
  }

  .inform_zero_variance(res$random_effect_var)

  # attach metadata
  row.names(res$estcoef) <- colnames(X)
  res$formula <- formula
  res$model <- "SFH"
  res$mse_type <- mse_type
  if (mse_type == "none") res$df_eblup <- .drop_mse(res$df_eblup)

  # Tambahkan domain identifier ke df_eblup sebagai kolom pertama
  res$df_eblup$domain <- domain
  res$df_eblup <- res$df_eblup[, c("domain", setdiff(names(res$df_eblup), "domain"))]

  if (inherits(data, "sf") && requireNamespace("sf", quietly = TRUE)) {
    res$df_eblup <- sf::st_set_geometry(res$df_eblup, sf::st_geometry(data))
  }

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
  res$W <- W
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
