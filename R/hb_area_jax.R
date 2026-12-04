#' Check that engine = "jax" supports the requested model
#'
#' Runs before any data processing so that an unsupported combination fails fast.
#' @noRd
.check_jax_model <- function(spatial, temporal, family, self_benchmark, benchmark_method) {
  if (spatial == "slm") {
    cli::cli_abort("{.code spatial = \"slm\"} is not available with {.fn jax_engine}.")
  }
  if (temporal == "rw2") {
    cli::cli_abort("{.code temporal = \"rw2\"} is not available with {.fn jax_engine}.")
  }
  if (isTRUE(self_benchmark) && benchmark_method == "wfq" && family != "gaussian") {
    cli::cli_abort(c(
      "{.code benchmark_method = \"wfq\"} with {.fn jax_engine} is available for {.code family = \"gaussian\"} only.",
      "i" = "Use {.code benchmark_method = \"posterior\"}."
    ))
  }
  invisible(NULL)
}

#' ICAR scaling factor and spectral decomposition of a graph Laplacian
#'
#' Scaling factor: geometric mean of the marginal variances of the ICAR field
#' (Riebler et al., 2016). The eigendecomposition is reused by the Python
#' backend for the ICAR and Leroux bases.
#' @noRd
.icar_spectral <- function(adj_mat) {
  L <- diag(rowSums(adj_mat)) - adj_mat
  eig <- eigen(L, symmetric = TRUE)
  pos_idx <- which(eig$values > 1e-6)
  if (length(pos_idx) > 0) {
    V <- eig$vectors[, pos_idx, drop = FALSE]
    q_inv_diag <- rowSums((V^2) * rep(1 / eig$values[pos_idx], each = nrow(V)))
    scale_factor <- exp(mean(log(pmax(q_inv_diag, 1e-8))))
  } else {
    scale_factor <- 1
  }
  list(scale_factor = scale_factor, eig_values = eig$values, eig_vectors = eig$vectors)
}

#' Run the NumPyro backend with the settings of a jax_engine()
#'
#' Sets the JAX platform for the device, calls `fit_numpyro_hb()` with the
#' model arguments in `...` and returns the backend output (`fit`), the n x S
#' draws of the area parameters (`draws`), the coefficient table (`estcoef`),
#' the largest rank-normalized split R-hat (`rhat_max`), the convergence
#' diagnostics (`mcmc`, see `.mcmc_summary()`) and the sampling time (`elapsed`).
#' Shared by `.fit_jax_area()` and `.fit_jax_twofold()`.
#' @noRd
.run_numpyro <- function(engine, X, ...) {
  # JAX reads JAX_PLATFORMS when it initializes, i.e. at the first fit of the session
  old_plat <- Sys.getenv("JAX_PLATFORMS", unset = NA)
  on.exit(
    {
      if (is.na(old_plat) || !nzchar(old_plat)) {
        Sys.unsetenv("JAX_PLATFORMS")
      } else {
        Sys.setenv(JAX_PLATFORMS = old_plat)
      }
    },
    add = TRUE
  )
  if (!nzchar(Sys.getenv("JAX_PLATFORMS"))) {
    if (engine$device == "cpu" || (engine$device == "auto" && Sys.info()["sysname"] == "Darwin")) {
      Sys.setenv(JAX_PLATFORMS = "cpu")
    } else if (engine$device == "cuda") {
      Sys.setenv(JAX_PLATFORMS = "cuda,cpu")
    }
  }

  dots <- list(...)
  fixed_sd <- .jax_fixed_sd_sites(engine$fixed_sd, dots)
  backend <- .get_numpyro_backend(device = engine$device)
  cli::cli_alert_info("Running NumPyro NUTS ({engine$chains} chain{?s} x {engine$samples} draws, {engine$warmup} warmup)...")
  t0 <- Sys.time()
  fit_py <- backend$fit_numpyro_hb(
    X = X,
    ...,
    num_warmup = engine$warmup,
    num_samples = engine$samples,
    num_chains = engine$chains,
    device = engine$device,
    seed = engine$seed,
    prior_beta = engine$prior_beta,
    priors = engine$priors,
    robust = engine$robust,
    # engine objects created before target_accept existed: the former fixed value
    target_accept_prob = engine$target_accept %||% 0.85,
    return_draws = TRUE,
    progress_bar = engine$progress,
    fixed_sd = fixed_sd
  )
  elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  cli::cli_alert_success("Sampling completed in {round(elapsed, 2)} seconds.")
  .warn_device_fallback(engine$device, fit_py$device_used)

  # Draws of the area parameters, n x S
  draws <- t(as.matrix(fit_py$hb_draws))
  fit_py$hb_draws <- NULL

  beta_mean <- as.numeric(fit_py$beta_mean)
  beta_sd <- as.numeric(fit_py$beta_sd)
  zval <- beta_mean / pmax(beta_sd, 1e-8)
  estcoef <- data.frame(
    beta = beta_mean,
    std.error = beta_sd,
    zvalue = zval,
    pvalue = 2 * stats::pnorm(abs(zval), lower.tail = FALSE),
    ci_lower = as.numeric(fit_py$beta_ci_lower),
    ci_upper = as.numeric(fit_py$beta_ci_upper),
    row.names = colnames(X)
  )
  if (engine$prior_beta == "horseshoe" && length(fit_py$shrinkage_weights) == ncol(X)) {
    estcoef$shrinkage_factor <- round(as.numeric(fit_py$shrinkage_weights), 4)
  }

  rhat_max <- if (!is.null(fit_py$rhat_max)) as.numeric(fit_py$rhat_max) else NULL
  mcmc <- .mcmc_summary(fit_py, colnames(X), engine$chains, zi_names = colnames(dots$zi_X))
  fit_py$diagnostics <- NULL
  fit_py$trace <- NULL
  fit_py$divergent <- NULL
  .warn_mcmc(rhat_max, mcmc, engine$chains)

  list(fit = fit_py, draws = draws, estcoef = estcoef, rhat_max = rhat_max, mcmc = mcmc, elapsed = elapsed)
}

#' Random-effect SDs held fixed, as backend site names
#'
#' Maps the names of `jax_engine(fixed_sd = )` to the NumPyro sites of `fit_numpyro_hb()`
#' (`sample_sd()`), from the model arguments of `.run_numpyro()`. A name the model does
#' not have (e.g. `time` without a temporal effect) is ignored with a warning, as the
#' INLA engine does with priors the model does not use. NULL when nothing is fixed.
#' @noRd
.jax_fixed_sd_sites <- function(fixed_sd, args) {
  if (is.null(fixed_sd)) {
    return(NULL)
  }
  used <- c(
    area = TRUE,
    area_iid = identical(args$spatial, "bym"),
    time = !is.null(args$temporal) && !identical(args$temporal, "none"),
    st = !is.null(args$st_interaction) && !identical(args$st_interaction, "none"),
    subarea = !is.null(args$subarea_idx)
  )
  in_model <- used[names(fixed_sd)]
  if (any(!in_model)) {
    unused <- names(fixed_sd)[!in_model]
    cli::cli_warn("{.arg fixed_sd} {.val {unused}} {?is/are} not part of this model and {?is/are} ignored.")
  }
  keep <- fixed_sd[in_model]
  if (length(keep) == 0) {
    return(NULL)
  }
  site <- c(area = "sigma_s", area_iid = "sigma_iid", time = "sigma_t", st = "sigma_st", subarea = "sigma_subarea")
  stats::setNames(as.list(as.numeric(keep)), site[names(keep)])
}

#' Convergence diagnostics of a NumPyro fit
#'
#' The backend's table of rank-normalized split R-hat and bulk/tail ESS
#' (Vehtari et al., 2021) per hyperparameter, coefficient (named after the
#' columns of X) and area parameter (`hb[j]`, row j of df_hb), the per-chain
#' draws of the key parameters as an iterations x chains x parameters array,
#' the numbers of divergent transitions and of iterations at the maximum tree
#' depth, the E-BFMI of each chain (Betancourt, 2016), and which draws were
#' divergent (`divergent`, iterations x chains, as the trace). NULL entries when the
#' backend gives none.
#' @noRd
.mcmc_summary <- function(fit_py, coef_names, chains, zi_names = NULL) {
  tab <- fit_py$diagnostics
  ebfmi <- if (!is.null(fit_py$ebfmi)) as.numeric(fit_py$ebfmi) else NULL
  divergent <- NULL
  if (!is.null(fit_py$divergent)) {
    # the backend gives chains x draws
    flags <- as.logical(as.matrix(fit_py$divergent))
    divergent <- t(matrix(flags, nrow = chains))
    dimnames(divergent) <- list(iteration = NULL, chain = seq_len(chains))
  }
  if (is.null(tab)) {
    return(list(
      table = NULL, trace = NULL, ess_min = NULL, divergences = fit_py$num_divergent,
      treedepth_hits = fit_py$treedepth_hits, ebfmi = ebfmi, divergent = divergent
    ))
  }
  rename <- function(p) {
    k <- suppressWarnings(as.integer(sub("^beta\\[([0-9]+)\\]$", "\\1", p)))
    p <- ifelse(grepl("^beta\\[", p) & !is.na(k) & k <= length(coef_names), coef_names[pmax(k, 1)], p)
    # coefficients of the zero-inflation probability (family = "zib"): zi_<column>
    k <- suppressWarnings(as.integer(sub("^zi\\[([0-9]+)\\]$", "\\1", p)))
    ifelse(grepl("^zi\\[", p) & !is.na(k) & k <= length(zi_names), paste0("zi_", zi_names[pmax(k, 1)]), p)
  }
  table <- data.frame(
    parameter = rename(as.character(unlist(tab$parameter))),
    mean = as.numeric(tab$mean),
    sd = as.numeric(tab$sd),
    rhat = as.numeric(tab$rhat),
    ess_bulk = as.numeric(tab$ess_bulk),
    ess_tail = as.numeric(tab$ess_tail),
    stringsAsFactors = FALSE
  )
  trace <- NULL
  if (!is.null(fit_py$trace)) {
    tr <- as.array(fit_py$trace$draws)
    trace <- aperm(array(tr, dim = dim(tr)), c(2, 1, 3))
    dimnames(trace) <- list(
      iteration = NULL, chain = seq_len(dim(trace)[2]),
      parameter = rename(as.character(unlist(fit_py$trace$names)))
    )
  }
  ess <- c(table$ess_bulk, table$ess_tail)
  list(
    table = table,
    trace = trace,
    ess_min = if (any(is.finite(ess))) min(ess, na.rm = TRUE) else NA_real_,
    divergences = fit_py$num_divergent,
    treedepth_hits = fit_py$treedepth_hits,
    ebfmi = ebfmi,
    divergent = divergent
  )
}

#' Warn about MCMC convergence (thresholds of Vehtari et al., 2021)
#'
#' R-hat >= 1.05 marks the fit as not converged (as before); 1.01 <= R-hat < 1.05
#' only informs. Bulk or tail ESS below 100 per chain and divergent transitions
#' warn; iterations at the maximum tree depth (an efficiency issue) inform.
#' A chain with an E-BFMI below 0.3 (the threshold of cmdstanr) or undefined warns.
#' The warnings have class `fastsae_mcmc_warning`.
#' @noRd
.warn_mcmc <- function(rhat_max, mcmc, chains) {
  tab <- mcmc$table
  worst <- function(col, fun) {
    if (is.null(tab) || !any(is.finite(tab[[col]]))) {
      return(NULL)
    }
    tab$parameter[fun(tab[[col]])]
  }
  if (!is.null(rhat_max) && !(rhat_max < 1.05)) {
    par <- worst("rhat", which.max)
    cli::cli_warn(c(
      "The MCMC chains have not converged (max R-hat = {round(rhat_max, 3)} >= 1.05{if (!is.null(par)) paste0(', ', par)}).",
      "i" = "Increase {.arg warmup} and {.arg samples} in {.fn jax_engine}; see {.code autoplot(fit, type = \"trace\")}."
    ), class = "fastsae_mcmc_warning")
  } else if (!is.null(rhat_max) && rhat_max >= 1.01) {
    cli::cli_alert_warning("Max R-hat = {round(rhat_max, 3)} ({worst('rhat', which.max)}); values below 1.01 are recommended.")
  }
  if (!is.null(mcmc$ess_min) && is.finite(mcmc$ess_min) && mcmc$ess_min < 100 * chains) {
    par <- tab$parameter[which.min(pmin(tab$ess_bulk, tab$ess_tail))]
    cli::cli_warn(c(
      "Low effective sample size: min bulk/tail ESS = {round(mcmc$ess_min)} ({par}), below 100 per chain ({100 * chains}).",
      "i" = "The posterior SDs and intervals are unreliable; increase {.arg samples} in {.fn jax_engine}."
    ), class = "fastsae_mcmc_warning")
  }
  if (!is.null(mcmc$divergences) && mcmc$divergences > 0) {
    cli::cli_warn(c(
      "{mcmc$divergences} divergent transition{?s} after warmup: the sampler may miss parts of the posterior.",
      "i" = "Increase {.arg warmup}, or simplify the model (e.g. a weakly identified variance)."
    ), class = "fastsae_mcmc_warning")
  }
  bfmi <- mcmc$ebfmi %||% numeric()
  low_bfmi <- which(is.na(bfmi) | bfmi < 0.3)
  if (length(low_bfmi) > 0) {
    chain_bfmi <- sprintf("chain %d: %.3f", low_bfmi, bfmi[low_bfmi])
    cli::cli_warn(c(
      "{length(low_bfmi)} chain{?s} with an E-BFMI below 0.3 or undefined ({chain_bfmi}): the sampler may not explore the tails of the posterior.",
      "i" = "Increase {.arg warmup}, or simplify the model (e.g. a weakly identified variance)."
    ), class = "fastsae_mcmc_warning")
  }
  if (!is.null(mcmc$treedepth_hits) && mcmc$treedepth_hits > 0) {
    cli::cli_alert_warning("{mcmc$treedepth_hits} iteration{?s} reached the maximum tree depth (slow sampling, not a validity problem).")
  }
  invisible(NULL)
}

#' Convergence fields of a jax_engine() result
#' @noRd
.mcmc_fields <- function(run) {
  list(
    mcmc_diagnostics = run$mcmc$table,
    ess_min = run$mcmc$ess_min,
    divergences = run$mcmc$divergences,
    treedepth_hits = run$mcmc$treedepth_hits,
    ebfmi = run$mcmc$ebfmi,
    trace = run$mcmc$trace,
    divergent_draws = run$mcmc$divergent
  )
}

#' Fit hb_area() by MCMC (NumPyro NUTS on JAX)
#'
#' Receives the data prepared by `hb_area()` and returns the same
#' `c("fastsae_hb_area", "fastsae_hb", "fastsae")` structure as the INLA engine.
#' Self-benchmarking adjusts the posterior draws with `.benchmark_adjust()`,
#' exactly as `.posterior_benchmark()` does for INLA.
#' @noRd
.fit_jax_area <- function(
  formula,
  data,
  y,
  domain,
  time = NULL,
  family,
  spatial = "none",
  temporal = "none",
  st_interaction = "none",
  W_obj = NULL,
  vardir = NULL,
  trials = NULL,
  exposure = NULL,
  households = NULL,
  zi_X = NULL,
  me = NULL,
  engine = jax_engine(),
  sb_info = NULL,
  benchmark_weight = NULL,
  benchmark_target = NULL,
  benchmark_group = NULL,
  call = NULL
) {
  ctrl <- engine
  prior_beta <- engine$prior_beta
  robust <- engine$robust

  # Response and design (after WFQ augmentation, when used)
  mf <- stats::model.frame(formula, data, na.action = stats::na.pass)
  y_fit <- as.numeric(stats::model.response(mf))
  X_mat <- stats::model.matrix(attr(mf, "terms"), mf)
  if (anyNA(X_mat) || any(!is.finite(X_mat))) {
    cli::cli_abort("Covariates must not contain missing or non-finite values with {.code engine = \"jax\"}.")
  }
  obs <- !is.na(y_fit)

  vardir_num <- if (!is.null(vardir)) as.numeric(vardir) else NULL
  if (!is.null(vardir_num) && family %in% c("gaussian", "beta", "gamma", "nbinomial")) {
    bad <- obs & !(is.finite(vardir_num) & vardir_num > 0)
    if (any(bad)) {
      cli::cli_abort("{.arg vardir} must be finite and strictly positive for sampled domains ({sum(bad)} invalid).")
    }
  }
  # binomial cases may be non-integer (effective sample sizes); hb_area() and
  # hb_twofold() have checked them against trials
  if (family %in% c("poisson", "nbinomial") && any(y_fit[obs] < 0 | y_fit[obs] %% 1 != 0)) {
    cli::cli_abort("For {.code family = \"{family}\"}, the response must be non-negative integer counts.")
  }
  if (family == "beta" && any(y_fit[obs] <= 0 | y_fit[obs] >= 1)) {
    cli::cli_abort("For {.code family = \"beta\"}, the response must lie strictly in (0, 1).")
  }
  trials_num <- if (!is.null(trials)) as.numeric(trials) else NULL
  if (family %in% c("binomial", "zib") && any(!is.finite(trials_num[obs]) | trials_num[obs] <= 0)) {
    cli::cli_abort("{.arg trials} must be finite and strictly positive for sampled domains.")
  }
  exposure_num <- if (!is.null(exposure)) as.numeric(exposure) else NULL
  if (!is.null(exposure_num) && any(!is.finite(exposure_num[obs]) | exposure_num[obs] <= 0)) {
    cli::cli_abort("{.arg exposure} must be finite and strictly positive for sampled domains.")
  }

  unique_domains <- unique(domain)
  domain_idx <- as.integer(factor(domain, levels = unique_domains)) - 1L
  unique_times <- if (!is.null(time)) sort(unique(time)) else NULL
  time_idx <- if (!is.null(time)) as.integer(factor(time, levels = unique_times)) - 1L else NULL

  spec <- NULL
  if (spatial != "none") {
    if (!is.matrix(W_obj$graph)) {
      cli::cli_abort("{.code engine = \"jax\"} needs {.arg W} as a matrix, {.cls Matrix}, {.cls nb} or {.cls listw} object, not an INLA graph.")
    }
    if (spatial != "sar") spec <- .icar_spectral(W_obj$graph)
  }

  run_args <- list(
    engine,
    X = X_mat,
    y = y_fit,
    domain_idx = domain_idx,
    time_idx = time_idx,
    vardir = vardir_num,
    trials = trials_num,
    exposure = exposure_num,
    D = length(unique_domains),
    T = if (!is.null(unique_times)) length(unique_times) else 1L,
    family = family,
    spatial = if (spatial == "generic1") "leroux" else spatial,
    temporal = temporal,
    st_interaction = st_interaction,
    W_adj = if (!is.null(spec)) W_obj$graph else NULL,
    scale_factor = if (!is.null(spec)) spec$scale_factor else 1,
    eig_values = spec$eig_values,
    eig_vectors = spec$eig_vectors,
    W_sar = if (spatial == "sar") W_obj$W_mat else NULL,
    benchmark = FALSE
  )
  if (family == "extbeta") {
    run_args$households <- as.numeric(households)
    # uniform prior of the paper; "lognormal" (that of tipsae) is a developer option for
    # benchmarks/validation/extbeta_lambda_prior.R
    run_args$extbeta_lambda_prior <- match.arg(
      getOption("fastsae.extbeta_lambda_prior", "uniform"), c("uniform", "lognormal")
    )
  }
  if (family == "zib") run_args$zi_X <- zi_X
  run_args <- c(run_args, .me_jax_args(me, colnames(X_mat)))
  if (family == "nbinomial" && !is.null(vardir_num)) {
    # Two stages, as the INLA engine: the size of each area from the posterior mean of
    # a first fit that estimates one size (see .nb_size_from_vardir)
    stage1 <- do.call(.run_numpyro, run_args)
    mu_hat <- as.numeric(stage1$fit$hb_mean) * (if (!is.null(exposure_num)) exposure_num else 1)
    run_args$nb_size <- .nb_size_from_vardir(mu_hat, vardir_num)
  }
  if (family == "beta" && !is.null(vardir_num)) {
    # Two stages, as the INLA engine (see .beta_phi_from_vardir)
    stage1 <- do.call(.run_numpyro, run_args)
    run_args$beta_phi <- .beta_phi_from_vardir(as.numeric(stage1$fit$hb_mean), vardir_num)
  }
  run <- do.call(.run_numpyro, run_args)
  if (!is.null(me)) run$mcmc <- .me_rename_mcmc(run$mcmc, me$cov)
  fit_py <- run$fit
  draws <- run$draws
  estcoef <- run$estcoef
  elapsed <- run$elapsed

  hb_est <- as.numeric(fit_py$hb_mean)
  hb_sd <- as.numeric(fit_py$hb_sd)
  df_hb <- data.frame(domain = domain, stringsAsFactors = FALSE)
  if (!is.null(time)) df_hb$time <- time
  df_hb$y <- y
  df_hb$hb <- hb_est
  df_hb$linear_pred <- as.numeric(fit_py$linpred_mean)
  df_hb$sd <- hb_sd
  df_hb$mse <- hb_sd^2
  df_hb$rse <- ifelse(abs(hb_est) < .Machine$double.eps, NA_real_, (hb_sd / abs(hb_est)) * 100)
  df_hb$ci_lower <- as.numeric(fit_py$hb_ci_lower)
  df_hb$ci_upper <- as.numeric(fit_py$hb_ci_upper)
  df_hb$random_effect <- as.numeric(fit_py$rand_eff_mean)
  df_hb <- .hb_aux_columns(df_hb, family, y, vardir, trials, exposure, beta_phi = run_args$beta_phi)
  if (family == "extbeta") {
    df_hb$households <- households
    df_hb$mu <- as.numeric(fit_py$extbeta$mu)
    # posterior means of the probabilities of a 0 and a 1; NA for domains without a direct estimate
    df_hb$p0 <- ifelse(is.nan(fit_py$extbeta$p0), NA_real_, as.numeric(fit_py$extbeta$p0))
    df_hb$p1 <- ifelse(is.nan(fit_py$extbeta$p1), NA_real_, as.numeric(fit_py$extbeta$p1))
  }
  zi_estcoef <- NULL
  if (family == "zib") {
    # posterior means of the binomial probability p, of the zero-inflation probability pi
    # and of P(structural zero | data): 0 where the direct estimate is above 0, pi where
    # there is none
    df_hb$p <- as.numeric(fit_py$zib$p)
    df_hb$pi <- as.numeric(fit_py$zib$pi)
    df_hb$prob_struct <- as.numeric(fit_py$zib$prob_struct)
    zi_estcoef <- .zib_estcoef(fit_py$zib, colnames(zi_X))
  }

  hyper <- fit_py$hyperparameters
  if (!is.null(me)) names(hyper) <- .me_rename(names(hyper), me$cov)
  hyperpar <- if (length(hyper) > 0) {
    data.frame(Parameter = names(hyper), Estimate = as.numeric(unlist(hyper)), row.names = NULL)
  } else {
    data.frame(Parameter = character(0), Estimate = numeric(0))
  }
  measurement_error <- NULL
  if (!is.null(me)) {
    me_hyper <- function(key) {
      if (me$model == "structural") {
        vapply(me$cov, function(v) as.numeric(hyper[[paste0(key, "[", v, "]")]] %||% NA_real_), numeric(1))
      }
    }
    measurement_error <- list(model = me$model, covariates = me$cov, mu_x = me_hyper("mu_x"), sigma2_x = me_hyper("sigma2_x"))
  }

  model_label <- .hb_model_label(family, spatial, temporal, st_interaction, me_cov = me$cov)
  extras <- c(if (prior_beta == "horseshoe") "Horseshoe", if (isTRUE(robust)) "Student-t")
  if (length(extras) > 0) model_label <- paste0(model_label, " [", paste(extras, collapse = " + "), "]")

  rhat_max <- run$rhat_max

  out <- list(
    df_hb = df_hb,
    hb = df_hb,
    df_eblup = df_hb,
    estcoef = estcoef,
    hyperpar = hyperpar,
    random_effect_var = hyper$sigma2_u,
    random_effect_var_time = hyper$sigma2_t,
    random_effect_var_st = hyper$sigma2_st,
    phi = hyper$phi,
    rho = hyper$rho_spatial,
    rho_time = hyper$rho_t,
    lambda = hyper$lambda,
    zi_estcoef = zi_estcoef,
    measurement_error = measurement_error,
    goodness = c(
      DIC = as.numeric(fit_py$dic), pD = as.numeric(fit_py$p_dic),
      WAIC = as.numeric(fit_py$waic), pWAIC = as.numeric(fit_py$p_waic)
    ),
    family = family,
    spatial = spatial,
    temporal = temporal,
    st_interaction = st_interaction,
    level = "area",
    model = model_label,
    convergence = if (!is.null(rhat_max)) rhat_max < 1.05 else NULL,
    rhat_max = rhat_max,
    method = paste0("NumPyro NUTS (", ctrl$chains, " x ", ctrl$samples, " draws, ", fit_py$device_used, ")"),
    device = fit_py$device_used,
    elapsed_seconds = elapsed,
    prior_beta = prior_beta,
    robust = robust,
    engine_spec = engine,
    fit = fit_py,
    call = call
  )

  if (!is.null(sb_info)) {
    if (identical(sb_info$method, "posterior")) {
      draws <- .benchmark_adjust(draws, sb_info, .benchmark_type_for_family(family))
      df <- out$df_hb
      df$hb_unbenchmarked <- df$hb
      df$hb <- rowMeans(draws)
      df$sd <- apply(draws, 1, stats::sd)
      df$mse <- df$sd^2
      df$rse <- ifelse(abs(df$hb) < .Machine$double.eps, NA_real_, df$sd / abs(df$hb) * 100)
      df$ci_lower <- apply(draws, 1, stats::quantile, probs = 0.025, names = FALSE)
      df$ci_upper <- apply(draws, 1, stats::quantile, probs = 0.975, names = FALSE)
      if (!is.null(df$estimated_total)) df$estimated_total <- df$hb * trials
      if (!is.null(df$rate)) df$rate <- df$hb
      if (!is.null(df$estimated_count)) df$estimated_count <- df$hb * exposure
      out$df_hb <- out$hb <- out$df_eblup <- df
    }
    out$self_benchmark <- TRUE
    out$benchmark_method <- sb_info$method
    out$benchmark_weight <- benchmark_weight
    out$benchmark_target <- benchmark_target
    out$benchmark_group <- benchmark_group
    out$benchmark_summary <- .compute_benchmark_summary(
      unique_groups = sb_info$unique_groups,
      group_vec = sb_info$group_vec,
      w_norm = sb_info$w_norm,
      y = sb_info$original_y,
      target_vec = sb_info$target_vec,
      estimates = out$df_hb$hb
    )
    if (identical(sb_info$method, "wfq")) {
      out$df_hb$y <- sb_info$original_y
      out$hb <- out$df_eblup <- out$df_hb
    }
  }
  if (isTRUE(ctrl$keep_draws)) out$draws <- draws
  out <- c(out, .mcmc_fields(run))

  if (inherits(data, "sf") && requireNamespace("sf", quietly = TRUE) && nrow(out$df_hb) == nrow(data)) {
    out$df_hb <- sf::st_set_geometry(out$df_hb, sf::st_geometry(data))
  }

  class(out) <- c("fastsae_hb_area", "fastsae_hb", "fastsae")
  out
}

#' Arguments of the NumPyro backend for the covariates measured with error
#'
#' Per covariate (lists in the order of `me$cov`): its column of X (0-based), the
#' true value of each row (0-based, see .me_spec()), and the observed value and
#' error variance of each true value, floored at 1e-8 var(w) as for INLA
#' (.me_inla_terms()).
#' @noRd
.me_jax_args <- function(me, x_names) {
  if (is.null(me)) {
    return(list())
  }
  ks <- seq_along(me$cov)
  first <- lapply(ks, function(k) !duplicated(me$group[, k]))
  list(
    me_cols = as.list(match(me$cov, x_names) - 1L),
    me_group = lapply(ks, function(k) unname(me$group[, k]) - 1L),
    me_w = lapply(ks, function(k) unname(me$w[first[[k]], k])),
    me_var = lapply(ks, function(k) pmax(unname(me$var[first[[k]], k]), 1e-8 * stats::var(me$w[, k]))),
    me_model = me$model
  )
}

#' Name the backend's mu_x[k] and sigma2_x[k] after the covariates
#' @noRd
.me_rename <- function(p, cov) {
  pattern <- "^(mu_x|sigma2_x)\\[([0-9]+)\\]$"
  k <- suppressWarnings(as.integer(sub(pattern, "\\2", p)))
  hit <- grepl(pattern, p) & !is.na(k) & k <= length(cov)
  p[hit] <- paste0(sub("\\[.*$", "", p[hit]), "[", cov[k[hit]], "]")
  p
}

#' .me_rename() in the convergence table and trace of a NumPyro fit
#' @noRd
.me_rename_mcmc <- function(mcmc, cov) {
  if (!is.null(mcmc$table)) mcmc$table$parameter <- .me_rename(mcmc$table$parameter, cov)
  if (!is.null(mcmc$trace)) dimnames(mcmc$trace)$parameter <- .me_rename(dimnames(mcmc$trace)$parameter, cov)
  mcmc
}

#' Coefficient table of the zero-inflation probability of family = "zib"
#'
#' Posterior means, SDs and 95% intervals of the coefficients of logit(pi), in the
#' layout of `estcoef`.
#' @noRd
.zib_estcoef <- function(zib, zi_names) {
  est <- as.numeric(zib$zi_mean)
  se <- as.numeric(zib$zi_sd)
  zval <- est / pmax(se, 1e-8)
  data.frame(
    beta = est,
    std.error = se,
    zvalue = zval,
    pvalue = 2 * stats::pnorm(abs(zval), lower.tail = FALSE),
    ci_lower = as.numeric(zib$zi_ci_lower),
    ci_upper = as.numeric(zib$zi_ci_upper),
    row.names = zi_names
  )
}
