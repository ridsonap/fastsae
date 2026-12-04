# ============================================================================
# S3 Methods for fastsae Objects
# ============================================================================

#' Long label of a model code
#' @noRd
.model_type_label <- function(model) {
  switch(model %||% "FH",
    "FH" = "Fay-Herriot (Area-level)",
    "Log-FH" = "Fay-Herriot on the log scale (Area-level)",
    "SFH" = "Spatial Fay-Herriot (Area-level SAR)",
    "ST" = "Spatio-Temporal Fay-Herriot (SAR + AR(1) time effects)",
    "S" = "Spatio-Temporal Fay-Herriot (SAR + independent time effects)",
    "BHF" = "Battese-Harter-Fuller (Unit-level)",
    "TWOFOLD" = "Two-fold Fay-Herriot (Area/Subarea-level)",
    model
  )
}

# Helper operator for default value
`%||%` <- function(x, y) if (is.null(x)) y else x

#' Covariates measured with error of an hb_area() fit, one line
#' @noRd
.print_measurement_error <- function(me) {
  if (is.null(me)) {
    return(invisible(NULL))
  }
  me_cov <- me$covariates
  cli::cli_text("{.strong Measurement error} ({me$model}): {me_cov}")
  invisible(NULL)
}

#' Label of the self-benchmarking method used
#' @noRd
.bench_label <- function(method) {
  if (identical(method, "posterior")) "benchmarked posterior draws" else "Wang-Fuller-Qu augmented model"
}

#' Convergence detail: MCMC R-hat or the number of iterations
#' @noRd
.convergence_detail <- function(x) {
  if (!is.null(x$rhat_max)) {
    paste0(
      sprintf("max R-hat = %.3f", x$rhat_max),
      if (!is.null(x$ess_min) && is.finite(x$ess_min)) sprintf(", min ESS = %.0f", x$ess_min),
      if (!is.null(x$divergences)) sprintf(", %d divergent", as.integer(x$divergences)),
      if (any(is.finite(x$ebfmi))) sprintf(", min E-BFMI = %.2f", min(x$ebfmi, na.rm = TRUE))
    )
  } else if (!is.null(x$inla_mode_status)) {
    paste("INLA mode status", x$inla_mode_status)
  } else {
    paste("in", x$n_iter %||% "-", "iterations")
  }
}

#' Print a fastsae object
#'
#' @param x An object of class \code{fastsae}.
#' @param ... Additional arguments passed to print methods.
#'
#' @return The original object invisibly.
#' @examples
#' m <- eblup_fh(y ~ x1 + x2 + x3, vardir = "vardir", data = mys, print_result = FALSE)
#' print(m)
#' @export
print.fastsae <- function(x, ...) {
  cli::cli_h1("Fast Small Area Estimation (fastsae)")

  if (!is.null(x$call)) {
    cli::cli_par()
    cli::cli_text("{.strong Call}:")
    # passed as a value: braces in the call (e.g. from do.call()) are not cli markup
    call_text <- paste(deparse(x$call), collapse = " ")
    cli::cli_text("{call_text}")
    cli::cli_end()
  }

  if (!is.null(x$convergence)) {
    conv_detail <- .convergence_detail(x)
    if (isTRUE(x$convergence)) {
      cli::cli_alert_success("Convergence: Yes ({conv_detail})")
    } else {
      if (is.null(x$rhat_max) && is.null(x$inla_mode_status)) {
        cli::cli_alert_danger("Convergence: No")
      } else {
        cli::cli_alert_danger("Convergence: No ({conv_detail})")
      }
    }
  }

  model_type <- .model_type_label(x$model)

  cli::cli_text("{.strong Model}: {model_type}")

  if (!is.null(x$temporal) && x$temporal != "none") {
    cli::cli_text("{.strong Temporal}: {toupper(x$temporal)}")
    if (!is.null(x$st_interaction) && x$st_interaction != "none") {
      cli::cli_text("{.strong Spatio-Temporal Structure}: {toupper(x$st_interaction)}")
    }
  }

  if (!is.null(x$engine)) {
    cli::cli_text("{.strong Engine}: {x$engine}")
  }
  if (!is.null(x$method)) {
    cli::cli_text("{.strong Method}: {x$method}")
  }
  smp <- x$df_eblup$sampled
  if (is.logical(smp) && any(!smp, na.rm = TRUE)) {
    cli::cli_text("{.strong Cells without a direct estimate}: {sum(!smp)} of {length(smp)} (predicted from the model)")
  }

  if (isTRUE(x$self_benchmark)) {
    bm_label <- .bench_label(x$benchmark_method)
    cli::cli_text("{.strong Self-Benchmarking}: Active ({bm_label})")
  }
  .print_measurement_error(x$measurement_error)

  if (!is.null(x$random_effect_var)) {
    rev <- x$random_effect_var
    if (length(rev) == 2L && !is.null(names(rev))) {
      cat(paste0("Area effect variance (", names(rev)[1], "):"), round(rev[1], 6), "\n")
      cat(paste0("Subarea effect variance (", names(rev)[2], "):"), round(rev[2], 6), "\n")
    } else {
      cat("Random effect variance (sigma2_u):", round(rev, 6), "\n")
    }
  }
  if (!is.null(x$random_effect_var_time)) {
    cat("Temporal effect variance (sigma2_t):", round(x$random_effect_var_time, 6), "\n")
  }
  if (!is.null(x$random_effect_var_st)) {
    cat("Space-time interaction variance (sigma2_st):", round(x$random_effect_var_st, 6), "\n")
  }
  if (!is.null(x$rho)) {
    cat("Spatial autocorrelation (rho):", round(x$rho, 4), "\n")
  }
  if (!is.null(x$rho_time)) {
    cat("Temporal autocorrelation (rho_t):", round(x$rho_time, 4), "\n")
  }
  if (!is.null(x$phi)) {
    cat("Spatial mixing fraction (phi):", round(x$phi, 4), "\n")
  }
  if (!is.null(x$lambda)) {
    cat("Extended Beta dependence (lambda):", round(x$lambda, 4), "\n")
  }

  if (!is.null(x$estcoef)) {
    cat("\nFixed Effects Coefficients:\n")
    cols_to_print <- intersect(c("beta", "std.error", "zvalue", "pvalue", "ci_lower", "ci_upper"), names(x$estcoef))
    if (length(cols_to_print) == 0) cols_to_print <- names(x$estcoef)
    stats::printCoefmat(as.matrix(x$estcoef[, cols_to_print, drop = FALSE]),
      signif.stars = TRUE, ...
    )
  }
  if (!is.null(x$zi_estcoef)) {
    cat("\nZero-Inflation Coefficients (logit of the structural-zero probability):\n")
    stats::printCoefmat(as.matrix(x$zi_estcoef), signif.stars = TRUE, ...)
  }

  est_df <- .sae_table(x)
  if (!is.null(est_df)) {
    label_est <- if (!is.null(x$df_hb)) "HB Estimates" else "EBLUP Estimates"
    cat("\n", label_est, " (First 6 domains):\n", sep = "")
    print(utils::head(est_df, 6), ...)
    if (nrow(est_df) > 6) {
      cat("... and", nrow(est_df) - 6, "more rows.\n")
    }
  }

  if (!is.null(x$df_area)) {
    cat("\nArea-Level Aggregates (First 6 areas):\n")
    print(utils::head(x$df_area, 6), ...)
    if (nrow(x$df_area) > 6) {
      cat("... and", nrow(x$df_area) - 6, "more areas.\n")
    }
  }

  cat("\n")
  invisible(x)
}

#' Summarize a fastsae object
#'
#' @param object An object of class \code{fastsae}.
#' @param ... Additional arguments.
#'
#' @return An object of class \code{summary.fastsae}.
#' @examples
#' m <- eblup_fh(y ~ x1 + x2 + x3, vardir = "vardir", data = mys, print_result = FALSE)
#' s <- summary(m)
#' s$coefficients
#' @export
summary.fastsae <- function(object, ...) {
  ans <- list(
    call = object$call,
    model = object$model,
    method = object$method,
    engine = object$engine,
    rhat_max = object$rhat_max,
    ess_min = object$ess_min,
    divergences = object$divergences,
    ebfmi = object$ebfmi,
    mcmc_diagnostics = object$mcmc_diagnostics,
    family = object$family,
    spatial = object$spatial,
    temporal = object$temporal,
    st_interaction = object$st_interaction,
    convergence = object$convergence,
    n_iter = object$n_iter,
    coefficients = object$estcoef,
    estvarcomp = object$estvarcomp,
    hyperpar = object$hyperpar,
    random_effect_var = object$random_effect_var,
    random_effect_var_time = object$random_effect_var_time,
    random_effect_var_st = object$random_effect_var_st,
    rho = object$rho,
    rho_time = object$rho_time,
    phi = object$phi,
    measurement_error = object$measurement_error,
    goodness = object$goodness,
    df_eblup = object$df_eblup,
    df_hb = object$df_hb,
    df_area = object$df_area,
    self_benchmark = object$self_benchmark,
    benchmark_method = object$benchmark_method,
    benchmark_summary = object$benchmark_summary,
    level = object$level
  )
  class(ans) <- "summary.fastsae"
  ans
}

#' Print summary of a fastsae object
#'
#' @param x An object of class \code{summary.fastsae}.
#' @param ... Additional arguments.
#'
#' @return The original object invisibly.
#' @examples
#' m <- eblup_fh(y ~ x1 + x2 + x3, vardir = "vardir", data = mys, print_result = FALSE)
#' print(summary(m))
#' @export
print.summary.fastsae <- function(x, ...) {
  cli::cli_h1("Summary of fastsae Fit")

  if (!is.null(x$call)) {
    cli::cli_par()
    cli::cli_text("Call :")
    # passed as a value: braces in the call (e.g. from do.call()) are not cli markup
    call_text <- paste(deparse(x$call), collapse = " ")
    cli::cli_text("{call_text}")
    cli::cli_end()
  }

  model_type <- .model_type_label(x$model)

  if (!is.null(x$convergence)) {
    conv_detail <- .convergence_detail(x)
    if (isTRUE(x$convergence)) {
      cli::cli_alert_success("Convergence: Yes ({conv_detail})")
    } else {
      if (is.null(x$rhat_max) && is.null(x$inla_mode_status)) {
        cli::cli_alert_danger("Convergence: No")
      } else {
        cli::cli_alert_danger("Convergence: No ({conv_detail})")
      }
    }
  }

  cli::cli_text("{.strong Model}: {model_type}")

  if (!is.null(x$temporal) && x$temporal != "none") {
    cli::cli_text("{.strong Temporal}: {toupper(x$temporal)}")
    if (!is.null(x$st_interaction) && x$st_interaction != "none") {
      cli::cli_text("{.strong Spatio-Temporal Structure}: {toupper(x$st_interaction)}")
    }
  }

  if (!is.null(x$engine)) {
    cli::cli_text("{.strong Engine}: {x$engine}")
  }
  if (!is.null(x$method)) {
    cli::cli_text("{.strong Method}: {x$method}")
  }
  smp <- x$df_eblup$sampled
  if (is.logical(smp) && any(!smp, na.rm = TRUE)) {
    cli::cli_text("{.strong Cells without a direct estimate}: {sum(!smp)} of {length(smp)} (predicted from the model)")
  }

  if (isTRUE(x$self_benchmark)) {
    bm_label <- .bench_label(x$benchmark_method)
    cli::cli_text("{.strong Self-Benchmarking}: Active ({bm_label})")
    if (!is.null(x$benchmark_summary)) {
      cat("\nSelf-Benchmarking Calibration Summary:\n")
      print(x$benchmark_summary, row.names = FALSE)
    }
  }
  .print_measurement_error(x$measurement_error)

  if (!is.null(x$estvarcomp)) {
    cat("\nVariance & Correlation Components:\n")
    print(x$estvarcomp, row.names = FALSE)
  } else if (!is.null(x$random_effect_var)) {
    cat("\nVariance Components:\n")
    rev <- x$random_effect_var
    if (length(rev) == 2L && !is.null(names(rev))) {
      cat(paste0(names(rev)[1], " (area):"), round(rev[1], 6), "\n")
      cat(paste0(names(rev)[2], " (subarea):"), round(rev[2], 6), "\n")
    } else {
      cat("sigma2_u:", round(rev, 6), "\n")
    }
  }
  if (!is.null(x$random_effect_var_time)) {
    cat("sigma2_t (temporal):", round(x$random_effect_var_time, 6), "\n")
  }
  if (!is.null(x$random_effect_var_st)) {
    cat("sigma2_st (space-time interaction):", round(x$random_effect_var_st, 6), "\n")
  }
  if (!is.null(x$rho)) {
    cat("rho (spatial):", round(x$rho, 4), "\n")
  }
  if (!is.null(x$rho_time)) {
    cat("rho_t (temporal):", round(x$rho_time, 4), "\n")
  }
  if (!is.null(x$phi)) {
    cat("phi (spatial fraction):", round(x$phi, 4), "\n")
  }

  if (!is.null(x$coefficients)) {
    cat("\nCoefficients:\n")
    cols_to_print <- intersect(c("beta", "std.error", "zvalue", "pvalue", "ci_lower", "ci_upper"), names(x$coefficients))
    if (length(cols_to_print) == 0) cols_to_print <- names(x$coefficients)
    stats::printCoefmat(as.matrix(x$coefficients[, cols_to_print, drop = FALSE]),
      signif.stars = TRUE, ...
    )
  }

  if (!is.null(x$hyperpar) && nrow(x$hyperpar) > 0) {
    cat("\nHyperparameters:\n")
    print(x$hyperpar)
  }

  if (!is.null(x$goodness)) {
    cat("\nGoodness of Fit:\n")
    print(x$goodness)
  }

  est_df <- .sae_table(x)
  if (!is.null(est_df)) {
    label_sum <- if (!is.null(x$df_hb)) "HB Summary Statistics" else "EBLUP Summary Statistics"
    cat("\n", label_sum, ":\n", sep = "")
    summary_cols <- intersect(c("hb", "linear_pred", "sd", "mse", "rse"), names(est_df))
    if (length(summary_cols) == 0) summary_cols <- intersect(c("eblup", "mse", "rse"), names(est_df))
    if (length(summary_cols) > 0) {
      print(summary(est_df[, summary_cols, drop = FALSE]))
    }
  }

  cat("\n")
  invisible(x)
}

#' Extract coefficients from a fastsae object
#'
#' @param object An object of class \code{fastsae}.
#' @param ... Additional arguments.
#'
#' @return Named vector of estimated coefficients.
#' @examples
#' m <- eblup_fh(y ~ x1 + x2 + x3, vardir = "vardir", data = mys, print_result = FALSE)
#' coef(m)
#' @export
coef.fastsae <- function(object, ...) {
  if (!is.null(object$estcoef) && "beta" %in% names(object$estcoef)) {
    return(stats::setNames(object$estcoef$beta, rownames(object$estcoef)))
  }
  if (!is.null(object$fit$beta)) {
    return(as.vector(object$fit$beta))
  }
  NULL
}

#' Extract fitted values (EBLUP or HB) from a fastsae object
#'
#' @param object An object of class \code{fastsae}.
#' @param ... Additional arguments.
#'
#' @return Vector of fitted estimates.
#' @examples
#' m <- eblup_fh(y ~ x1 + x2 + x3, vardir = "vardir", data = mys, print_result = FALSE)
#' head(fitted(m))
#' @export
fitted.fastsae <- function(object, ...) {
  if (!is.null(object$df_hb) && "hb" %in% names(object$df_hb)) {
    return(object$df_hb$hb)
  }
  if (!is.null(object$df_eblup) && "eblup" %in% names(object$df_eblup)) {
    return(object$df_eblup$eblup)
  }
  NULL
}

#' Extract residuals from a fastsae object
#'
#' @param object An object of class \code{fastsae}.
#' @param ... Additional arguments.
#'
#' @return Vector of residuals for sampled areas.
#' @examples
#' m <- eblup_fh(y ~ x1 + x2 + x3, vardir = "vardir", data = mys, print_result = FALSE)
#' head(residuals(m))
#' @export
residuals.fastsae <- function(object, ...) {
  if (!is.null(object$df_hb) && all(c("y", "hb") %in% names(object$df_hb))) {
    return(object$df_hb$y - object$df_hb$hb)
  }
  if (!is.null(object$df_eblup) && all(c("y", "eblup") %in% names(object$df_eblup))) {
    return(object$df_eblup$y - object$df_eblup$eblup)
  }
  if (!is.null(object$fit$residuals)) {
    return(object$fit$residuals)
  }
  NULL
}

#' Plot method for fastsae objects
#'
#' @description
#' Provides standard R \code{plot()} dispatch for \code{fastsae} models.
#' Automatically routes to \code{\link{map_sae}} if spatial geometry is supplied,
#' to two-model comparison if a second \code{fastsae} model is provided, or
#' to \code{\link[ggplot2]{autoplot}} for diagnostic and estimate plots.
#'
#' @param x An object of class \code{fastsae}.
#' @param y Optional second object (e.g. another \code{fastsae} model for comparison).
#' @param ... Additional arguments passed to \code{\link{map_sae}} or \code{\link[ggplot2]{autoplot}}.
#'
#' @return A \code{ggplot} object.
#' @examples
#' m <- eblup_fh(y ~ x1 + x2 + x3, vardir = "vardir", data = mys, print_result = FALSE)
#' plot(m)
#' @export
plot.fastsae <- function(x, y = NULL, ...) {
  dots <- list(...)
  if (!is.null(y) && inherits(y, "fastsae")) {
    if (!is.null(dots$sf_geom) || (!is.null(x$data) && inherits(x$data, "sf"))) {
      return(map_sae(x, model2 = y, ...))
    }
    return(ggplot2::autoplot(list("Model 1" = x, "Model 2" = y), ...))
  }
  if (!is.null(dots$sf_geom) || (!is.null(x$data) && inherits(x$data, "sf"))) {
    return(map_sae(x, ...))
  }
  ggplot2::autoplot(x, ...)
}
