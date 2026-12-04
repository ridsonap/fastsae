# ============================================================================
# Utility functions for INLA integration in fastsae
# ============================================================================

# Is the package 'sn' (needed by INLA::inla.posterior.sample) available?
.has_sn <- function() requireNamespace("sn", quietly = TRUE)

#' Check if INLA package is available
#'
#' @noRd
.check_inla_installed <- function() {
  if (!requireNamespace("INLA", quietly = TRUE)) {
    cli::cli_abort(c(
      "Package {.pkg INLA} is required for this estimation method.",
      "i" = "Install it using: {.code install.packages('INLA', repos = c(getOption('repos'), INLA = 'https://inla.r-inla-download.org/R/stable'))}"
    ))
  }
}

#' Posterior mean of a variance from the marginal of its precision
#'
#' E[1 / tau | y] (the posterior mean of the variance), not 1 / E[tau | y],
#' which is smaller by Jensen's inequality. Falls back to 1 / E[tau | y] when
#' the marginal is not available.
#' @noRd
.post_mean_variance <- function(fit, row_name, prec_mean) {
  marg <- fit$marginals.hyperpar[[row_name]]
  v <- if (!is.null(marg)) {
    tryCatch(INLA::inla.emarginal(function(x) 1 / x, marg), error = function(e) NA_real_)
  } else {
    NA_real_
  }
  if (!is.finite(v) && !is.na(prec_mean) && prec_mean > 0) v <- 1 / prec_mean
  v
}


#' Number of hyperparameters of a Gaussian area model with a Knorr-Held interaction
#'
#' Mirrors the terms that hb_area() builds for st_interaction = "type1" to
#' "type4": the area effect (iid without a spatial effect, one precision for
#' besag, two for bym, bym2, Leroux and SLM), the temporal main effect (a
#' precision, plus the correlation of ar1) and the interaction (a precision,
#' plus the correlation of ar1 in type II and IV), the residual precision
#' when the sampling variances are not given, and `n_me` of the covariates
#' measured with error (.me_n_hyper()).
#' @noRd
.n_hyper_st <- function(spatial, temporal, st_interaction, vardir_known, n_me = 0L) {
  n_space <- if (spatial %in% c("none", "besag")) 1L else 2L
  n_time <- if (temporal == "ar1") 2L else 1L
  n_int <- if (temporal == "ar1" && st_interaction %in% c("type2", "type4")) 2L else 1L
  n_space + n_time + n_int + (if (vardir_known) 0L else 1L) + n_me
}

#' Knorr-Held space-time interaction with all identifiability constraints
#'
#' With a random walk in time the interaction is intrinsic in the direction "one
#' level per domain" (rw1) and also "one linear trend per domain" (rw2). INLA's
#' grouped models constrain only within each group, so those directions kept a
#' flat prior and a domain without direct estimates had a posterior SD of 36 or
#' more; extraconstr of a grouped model is also applied per group. The
#' interaction is therefore a generic0 model on the full domain x time index
#' with the scaled Kronecker structure of Knorr-Held (2000) and all constraints:
#'   type4: R_t (x) R_s, element (t - 1) * D + d; sum_d delta_dt = 0 per time and
#'          connected component of the graph, sum_t delta_dt = 0 (and
#'          sum_t (t - mean(t)) delta_dt = 0 for rw2) per domain, one domain per
#'          component dropped (those rows are implied by the others);
#'   type2: I_D (x) R_t, element (d - 1) * T + t; per-domain sum (and trend).
#' Each factor is scaled to a generalised variance of 1 as with scale.model:
#' R_t with its random-walk constraints, R_s per connected component. A domain
#' without neighbours gets a spatial factor of 1 (an iid term).
#' @return NULL when the grouped INLA model is already identified, else a list
#'   with Cmatrix, rankdef, extraconstr and the index of every observation.
#' @noRd
.st_generic0 <- function(st_interaction, temporal, domain_id, time_id, n_domains, n_times,
                         graph = NULL, scale_model = TRUE) {
  if (!temporal %in% c("rw1", "rw2")) {
    return(NULL)
  }
  if (!(st_interaction == "type4" || (st_interaction == "type2" && temporal == "rw2"))) {
    return(NULL)
  }
  D <- n_domains
  Tt <- n_times
  k_t <- if (temporal == "rw1") 1L else 2L
  tc <- seq_len(Tt) - (Tt + 1) / 2
  Dmat <- diff(diag(Tt), differences = k_t)
  R_t <- crossprod(Dmat)
  if (isTRUE(scale_model)) {
    A_t <- if (k_t == 1L) matrix(1, 1, Tt) else rbind(rep(1, Tt), tc)
    R_t <- as.matrix(INLA::inla.scale.model(R_t, constr = list(A = A_t, e = rep(0, nrow(A_t)))))
  }
  row_dt <- function(d, w) {
    a <- numeric(D * Tt)
    a[if (st_interaction == "type4") (seq_len(Tt) - 1) * D + d else (d - 1) * Tt + seq_len(Tt)] <- w
    a
  }
  if (st_interaction == "type4") {
    adj <- (as.matrix(graph) > 0) * 1
    diag(adj) <- 0
    R_s <- diag(rowSums(adj)) - adj
    comp <- .graph_components(adj)
    sizes <- table(comp)
    multi <- as.integer(names(sizes)[sizes > 1])
    for (k in unique(comp)) {
      m <- which(comp == k)
      if (length(m) == 1) {
        R_s[m, m] <- 1 # a domain without neighbours: iid term
      } else if (isTRUE(scale_model)) {
        R_s[m, m] <- as.matrix(INLA::inla.scale.model(R_s[m, m, drop = FALSE],
          constr = list(A = matrix(1, 1, length(m)), e = 0)
        ))
      }
    }
    Cmat <- kronecker(R_t, R_s)
    rows_time <- unlist(lapply(seq_len(Tt), function(t) {
      lapply(multi, function(k) {
        a <- numeric(D * Tt)
        a[(t - 1) * D + which(comp == k)] <- 1
        a
      })
    }), recursive = FALSE)
    doms <- setdiff(seq_len(D), vapply(multi, function(k) which(comp == k)[1], integer(1)))
    rows_dom <- lapply(doms, row_dt, w = 1)
    if (k_t == 2L) rows_dom <- c(rows_dom, lapply(doms, row_dt, w = tc))
    rows <- c(rows_time, rows_dom)
    rankdef <- k_t * D + Tt * length(multi) - k_t * length(multi)
    index <- (time_id - 1L) * D + domain_id
  } else {
    Cmat <- kronecker(diag(D), R_t)
    rows <- c(lapply(seq_len(D), row_dt, w = 1), lapply(seq_len(D), row_dt, w = tc))
    rankdef <- 2L * D
    index <- (domain_id - 1L) * Tt + time_id
  }
  A <- do.call(rbind, rows)
  list(
    Cmatrix = Matrix::Matrix(Cmat, sparse = TRUE), rankdef = rankdef,
    extraconstr = list(A = A, e = rep(0, nrow(A))), index = index
  )
}

#' Connected components of an adjacency matrix (breadth-first search)
#' @noRd
.graph_components <- function(adj) {
  adj <- as.matrix(adj) > 0
  n <- nrow(adj)
  comp <- integer(n)
  k <- 0L
  for (i in seq_len(n)) {
    if (comp[i] > 0) next
    k <- k + 1L
    queue <- i
    comp[i] <- k
    while (length(queue) > 0) {
      v <- queue[1]
      queue <- queue[-1]
      nb <- which(adj[v, ] & comp == 0)
      comp[nb] <- k
      queue <- c(queue, nb)
    }
  }
  comp
}

#' Posterior draws of an INLA fit with a reproducible seed
#'
#' INLA chooses the hyperparameter configurations of the draws with R's RNG,
#' so a seed given only to INLA::inla.posterior.sample() does not make them
#' reproducible: the seed is also set on the R side, and the session's random
#' number stream is restored afterwards. seed = 0 is INLA's random seed.
#' @noRd
.inla_draws <- function(fit, n, seed = 1L) {
  seed <- as.integer(seed)
  .with_seed(
    if (seed > 0) seed else -1L,
    INLA::inla.posterior.sample(n = n, result = fit, seed = seed)
  )
}

#' Posterior draws of the linear predictor from INLA's hyperparameter configurations
#'
#' With a seed, INLA::inla.posterior.sample() samples serially and runs the inla
#' program once per configuration (~0.3 s each; 36-143 configurations in
#' hb_twofold()). This picks the configurations as INLA does (R's RNG, by their
#' posterior weight) and draws the latent field of each in R from its Gaussian
#' approximation N(improved mean, Q^-1), conditioned on the linear constraints,
#' then maps it to the predictor (A x in INLA's compact mode, the Predictor rows
#' in classic mode). INLA's skewness correction of the marginals is not applied:
#' on hb_twofold() fits it moved the area aggregates less than the Monte Carlo
#' error of 20000 draws. Returns the n_pred x n matrix, or NULL when the fit has
#' no configurations (control.compute = list(config = TRUE)).
#' @noRd
.inla_predictor_draws <- function(fit, n, n_pred, seed = 1L) {
  cs <- fit$misc$configs
  if (is.null(cs) || length(cs$config) == 0L) {
    return(NULL)
  }
  A <- cs$A
  pred_rows <- NULL
  if (is.null(A) || nrow(A) == 0L) {
    i <- match("Predictor", cs$contents$tag)
    if (is.na(i)) {
      return(NULL)
    }
    pred_rows <- cs$contents$start[i] + seq_len(n_pred) - 1L
  } else if (nrow(A) != n_pred) {
    return(NULL)
  }
  seed <- as.integer(seed)
  .with_seed(if (seed > 0) seed else -1L, {
    lp <- vapply(cs$config, function(cfg) cfg$log.posterior, numeric(1))
    k_of <- sample.int(length(lp), n, replace = TRUE, prob = exp(lp - max(lp)))
    out <- matrix(NA_real_, n_pred, n)
    for (k in sort(unique(k_of))) {
      j <- which(k_of == k)
      cfg <- cs$config[[k]]
      # INLA stores the upper triangle of Q
      L <- Matrix::Cholesky(Matrix::forceSymmetric(cfg$Q, uplo = "U"), perm = TRUE, LDL = FALSE)
      z <- matrix(stats::rnorm(nrow(cfg$Q) * length(j)), nrow(cfg$Q))
      x <- Matrix::solve(L, Matrix::solve(L, z, system = "Lt"), system = "Pt") +
        (cfg$improved.mean %||% cfg$mean)
      if (!is.null(cs$constr)) {
        Ac <- cs$constr$A
        QiA <- Matrix::solve(L, t(Ac))
        x <- x - QiA %*% Matrix::solve(Ac %*% QiA, Ac %*% x - cs$constr$e)
      }
      out[, j] <- as.matrix(if (is.null(pred_rows)) A %*% x else x[pred_rows, , drop = FALSE])
    }
    out
  })
}

#' Convert and validate spatial proximity / weight matrix for INLA models
#'
#' @param W Matrix, Matrix object, `spdep` `nb`, or `listw` object.
#' @param n_domains Expected number of unique domains.
#' @param spatial Spatial model type ("bym2", "bym", "besag", "generic1", "sar", "slm", "none").
#' @param domain_names Optional vector of unique domain names for alignment.
#'
#' @return A list with `graph` (symmetric adjacency matrix or inla graph object)
#'   and `W_mat` (numeric matrix for SLM/Leroux).
#' @noRd
.convert_spatial_weights <- function(W, n_domains, spatial = "bym2", domain_names = NULL) {
  if (is.null(W)) {
    cli::cli_abort("Spatial weight/proximity matrix {.arg W} must be provided when {.code spatial != 'none'}.")
  }

  # If W is an spdep nb or listw object
  if (inherits(W, "listw")) {
    if (requireNamespace("spdep", quietly = TRUE)) {
      W_mat <- spdep::listw2mat(W)
    } else {
      cli::cli_abort("Package {.pkg spdep} is required to convert a {.cls listw} object.")
    }
  } else if (inherits(W, "nb")) {
    if (requireNamespace("spdep", quietly = TRUE)) {
      W_mat <- spdep::nb2mat(W, style = "B", zero.policy = TRUE)
    } else {
      cli::cli_abort("Package {.pkg spdep} is required to convert an {.cls nb} object.")
    }
  } else if (is.matrix(W) || inherits(W, "Matrix")) {
    W_mat <- as.matrix(W)
  } else if (inherits(W, "inla.graph")) {
    return(list(graph = W, W_mat = NULL))
  } else {
    cli::cli_abort("Unsupported spatial object type for {.arg W}. Expected matrix, Matrix, nb, or listw.")
  }

  # If domain_names provided and W has row/colnames, reorder W to match domain order
  if (!is.null(domain_names) && !is.null(rownames(W_mat))) {
    dom_chr <- as.character(domain_names)
    if (all(dom_chr %in% rownames(W_mat))) {
      W_mat <- W_mat[dom_chr, dom_chr, drop = FALSE]
    }
  }

  # Validate dimensions
  if (nrow(W_mat) != n_domains || ncol(W_mat) != n_domains) {
    cli::cli_abort(c(
      "{.arg W} must be a square matrix with dimensions equal to total number of domains ({n_domains} x {n_domains}).",
      "x" = "Got a {nrow(W_mat)} x {ncol(W_mat)} matrix."
    ))
  }

  # For graph-based spatial models (BYM2, BYM, Besag, Leroux/generic1)
  # INLA requires a symmetric binary adjacency matrix (or symmetric weights)
  # with zero on the diagonal.
  adj_mat <- (W_mat > 0 | t(W_mat) > 0) * 1
  diag(adj_mat) <- 0

  # CAR models (besag, bym, bym2, leroux/generic1) use only the pattern W > 0. A
  # dense matrix such as distance-decay weights becomes a (nearly) complete
  # graph, on which the "spatial" effect is almost exchangeable.
  n_adj <- nrow(adj_mat)
  density <- if (n_adj > 1) sum(adj_mat) / (n_adj * (n_adj - 1)) else 0
  if (!spatial %in% c("sar", "slm") && n_adj >= 4 && density > 0.5) {
    cli::cli_warn(c(
      "{.arg W} links {round(100 * density)}% of all pairs of domains. The {.val {spatial}} model uses only the pattern {.code W > 0}, not the weights, so a dense matrix (e.g. distance-decay weights) gives an almost unstructured spatial effect.",
      "i" = "Use a neighbourhood graph: {.code create_weights(method = \"queen\")} for polygons or {.code create_weights(coords, method = \"knn\")} for centroids."
    ))
  }

  # Check if disconnected components or isolated nodes exist
  degree <- rowSums(adj_mat)
  if (any(degree == 0)) {
    isolated_idx <- which(degree == 0)
    cli::cli_warn(
      "{length(isolated_idx)} domain(s) have no spatial neighbors in {.arg W} (isolated nodes): {paste(isolated_idx, collapse = ', ')}."
    )
  }

  # SAR: the weights of eblup_sfh(), which expects a row-standardised W
  if (spatial == "sar") {
    rs <- rowSums(W_mat)
    if (any(rs > 0 & abs(rs - 1) > 1e-8)) {
      cli::cli_inform("{.code spatial = \"sar\"}: {.arg W} is row-standardised.")
      W_mat <- W_mat / ifelse(rs > 0, rs, 1)
    }
  }

  return(list(
    graph = adj_mat,
    W_mat = W_mat
  ))
}

#' Extract and format results from an INLA model fit
#'
#' @noRd
.extract_inla_results <- function(
  fit,
  data,
  y,
  domain,
  time = NULL,
  family,
  spatial,
  temporal = "none",
  st_interaction = "none",
  vardir = NULL,
  trials = NULL,
  exposure = NULL,
  X_mat = NULL,
  rho_range = NULL,
  domain_id = NULL,
  time_id = NULL,
  unique_domains = NULL,
  unique_times = NULL,
  call = NULL,
  beta_phi = NULL,
  me = NULL
) {
  n_obs <- length(y)
  n_domains <- if (!is.null(unique_domains)) length(unique_domains) else length(unique(domain))
  n_times <- if (!is.null(unique_times)) length(unique_times) else (if (!is.null(time)) length(unique(time)) else 1)

  # 1. Fixed effects coefficients
  if (spatial == "slm" && !is.null(X_mat)) {
    p_cov <- ncol(X_mat)
    colnames_X <- colnames(X_mat)
    rf_df <- as.data.frame(fit$summary.random[[1]])
    coef_rows <- rf_df[(n_domains + 1):(n_domains + p_cov), ]
    estcoef <- data.frame(
      beta = coef_rows$mean,
      std.error = coef_rows$sd,
      zvalue = coef_rows$mean / ifelse(coef_rows$sd > 0, coef_rows$sd, NA_real_),
      pvalue = 2 * stats::pnorm(abs(coef_rows$mean / ifelse(coef_rows$sd > 0, coef_rows$sd, NA_real_)), lower.tail = FALSE),
      ci_lower = coef_rows[["0.025quant"]],
      ci_upper = coef_rows[["0.975quant"]],
      row.names = colnames_X
    )
  } else {
    fixed_summary <- as.data.frame(fit$summary.fixed)
    estcoef <- data.frame(
      beta = fixed_summary$mean,
      std.error = fixed_summary$sd,
      zvalue = fixed_summary$mean / ifelse(fixed_summary$sd > 0, fixed_summary$sd, NA_real_),
      pvalue = 2 * stats::pnorm(abs(fixed_summary$mean / ifelse(fixed_summary$sd > 0, fixed_summary$sd, NA_real_)), lower.tail = FALSE),
      ci_lower = fixed_summary[["0.025quant"]],
      ci_upper = fixed_summary[["0.975quant"]],
      row.names = rownames(fixed_summary)
    )
  }
  # Coefficients of covariates measured with error are hyperparameters of their
  # 'mec' terms; all coefficients in the order of the design matrix
  me_res <- if (!is.null(me)) .me_inla_summary(fit, me) else NULL
  if (!is.null(me_res)) {
    estcoef <- rbind(estcoef, me_res$estcoef)
    ord <- c(intersect(me$coef_order, rownames(estcoef)), setdiff(rownames(estcoef), me$coef_order))
    estcoef <- estcoef[ord, , drop = FALSE]
  }

  # 2. Hyperparameters
  hyper_summary <- if (!is.null(fit$summary.hyperpar)) as.data.frame(fit$summary.hyperpar) else NULL

  # Extract variance component(s) and spatial/temporal correlation parameters
  random_effect_var <- NULL
  random_effect_var_time <- NULL
  random_effect_var_st <- NULL
  phi <- NULL
  rho <- NULL
  rho_time <- NULL

  if (!is.null(hyper_summary) && nrow(hyper_summary) > 0) {
    hyper_names <- rownames(hyper_summary)
    # Interaction terms on copied indices (..domain_id2.., ..time_id2..) are not main effects
    main_rows <- function(pattern) {
      rows <- grep(pattern, hyper_names, value = TRUE)
      rows[!grepl("_id2\\.\\.", rows)]
    }

    # Spatial / Area random effect precision
    prec_rows <- main_rows("Precision for (\\.\\.domain_id\\.\\.|domain)")
    # bym: report the structured (spatial) component, not the iid one
    spat_comp <- grep("spatial component", prec_rows, value = TRUE)
    if (length(spat_comp) > 0) prec_rows <- spat_comp
    if (length(prec_rows) == 0 && spatial == "none" && temporal == "none") {
      # Fallback for simple IID; never the precision of the observations
      prec_rows <- main_rows("^Precision for")
      prec_rows <- prec_rows[!grepl("observations", prec_rows)]
    }
    if (length(prec_rows) > 0) {
      prec_est <- hyper_summary[prec_rows[1], "mean"]
      if (!is.na(prec_est) && prec_est > 0) {
        random_effect_var <- .post_mean_variance(fit, prec_rows[1], prec_est)
      }
    }

    # Temporal precision
    prec_time_rows <- main_rows("Precision for (\\.\\.time_id\\.\\.|time)")
    if (length(prec_time_rows) > 0) {
      prec_time_est <- hyper_summary[prec_time_rows[1], "mean"]
      if (!is.na(prec_time_est) && prec_time_est > 0) {
        random_effect_var_time <- .post_mean_variance(fit, prec_time_rows[1], prec_time_est)
      }
    }

    # Knorr-Held interaction (type1 to type4): the term on the observation index or on
    # the copied indices of hb_area(); "domain-specific" and "separable" have no
    # separate interaction term (their variance is the temporal or the area one)
    if (st_interaction %in% c("type1", "type2", "type3", "type4")) {
      st_rows <- grep("^Precision for \\.\\.(obs_id|time_id2|domain_id2|st_id2)\\.\\.$", hyper_names, value = TRUE)
      if (length(st_rows) > 0) {
        prec_st_est <- hyper_summary[st_rows[1], "mean"]
        if (!is.na(prec_st_est) && prec_st_est > 0) {
          random_effect_var_st <- .post_mean_variance(fit, st_rows[1], prec_st_est)
        }
      }
    }

    # Look for Phi (spatial proportion in BYM2), Beta (generic1 / Leroux), or Rho (sar, slm)
    phi_rows <- main_rows("Phi for")
    beta_rows <- main_rows("^(Beta|Lambda) for")
    rho_rows <- main_rows("^Rho for (\\.\\.domain_id\\.\\.|domain)")
    rho_time_rows <- main_rows("^Rho for (\\.\\.time_id\\.\\.|time)")
    # separable: the AR(1) of the spatial field over time is a group correlation
    if (length(rho_time_rows) == 0) rho_time_rows <- main_rows("^GroupRho for")

    if (length(phi_rows) > 0) {
      phi <- hyper_summary[phi_rows[1], "mean"]
      rho <- phi
    } else if (length(beta_rows) > 0) {
      # In generic1 / Leroux CAR, Beta represents spatial autocorrelation parameter rho
      phi <- hyper_summary[beta_rows[1], "mean"]
      rho <- phi
    } else if (length(rho_rows) > 0) {
      # In SAR and SLM, Rho is the spatial autocorrelation, reported by INLA on (0, 1)
      rho_raw <- hyper_summary[rho_rows[1], "mean"]
      if (!is.null(rho_range)) {
        rho <- rho_range[1] + rho_raw * (rho_range[2] - rho_range[1])
      } else {
        rho <- rho_raw
      }
      phi <- rho
    }

    if (length(rho_time_rows) > 0) {
      rho_time <- hyper_summary[rho_time_rows[1], "mean"]
    }
  }

  # 3. Random effects extraction per observation
  rand_eff <- NULL
  rand_eff_spatial <- NULL
  rand_eff_temporal <- NULL

  if (!is.null(fit$summary.random) && length(fit$summary.random) > 0) {
    rand_names <- names(fit$summary.random)

    # Spatial random effect
    if ("..domain_id.." %in% rand_names) {
      rf_df_spat <- fit$summary.random[["..domain_id.."]]
      if ("mean" %in% names(rf_df_spat)) {
        spat_vals <- rf_df_spat$mean[seq_len(n_domains)]
        if (!is.null(domain_id)) {
          rand_eff_spatial <- spat_vals[domain_id]
        } else if (length(spat_vals) == n_obs) {
          rand_eff_spatial <- spat_vals
        }
      }
    }

    # Temporal random effect
    if ("..time_id.." %in% rand_names) {
      rf_df_time <- fit$summary.random[["..time_id.."]]
      if ("mean" %in% names(rf_df_time)) {
        if (st_interaction == "domain-specific" || length(rf_df_time$mean) == n_domains * n_times) {
          # Domain-specific temporal dynamics (indexed by (time, domain) or group)
          # In INLA, group = domain_id with time_id creates n_times * n_domains rows
          # INLA group ordering: for each domain, all time periods
          if (!is.null(domain_id) && !is.null(time_id)) {
            # INLA groups time_id by domain_id: index is (domain_id - 1) * n_times + time_id
            group_idx <- (domain_id - 1) * n_times + time_id
            rand_eff_temporal <- rf_df_time$mean[group_idx]
          }
        } else {
          # Main temporal trend (length n_times)
          time_vals <- rf_df_time$mean[seq_len(n_times)]
          if (!is.null(time_id)) {
            rand_eff_temporal <- time_vals[time_id]
          }
        }
      }
    }

    # Total random effect
    if (!is.null(rand_eff_spatial) && !is.null(rand_eff_temporal)) {
      rand_eff <- rand_eff_spatial + rand_eff_temporal
    } else if (!is.null(rand_eff_spatial)) {
      rand_eff <- rand_eff_spatial
    } else if (!is.null(rand_eff_temporal)) {
      rand_eff <- rand_eff_temporal
    } else {
      # Fallback to first random effect
      rf_first <- fit$summary.random[[1]]$mean
      if (length(rf_first) >= n_obs) {
        rand_eff <- rf_first[seq_len(n_obs)]
      } else if (!is.null(domain_id) && length(rf_first) >= n_domains) {
        rand_eff <- rf_first[domain_id]
      }
    }
  }

  if (is.null(rand_eff) || length(rand_eff) != n_obs) {
    rand_eff <- rep(NA_real_, n_obs)
  }

  # 4. Fitted values (Predictions on original response scale)
  fitted_summary <- as.data.frame(fit$summary.fitted.values[seq_len(n_obs), , drop = FALSE])
  linpred_summary <- as.data.frame(fit$summary.linear.predictor[seq_len(n_obs), , drop = FALSE])

  hb_est <- fitted_summary$mean
  hb_sd <- fitted_summary$sd
  hb_mse <- hb_sd^2
  hb_rse <- ifelse(abs(hb_est) < .Machine$double.eps, NA_real_, (hb_sd / abs(hb_est)) * 100)
  ci_lower <- fitted_summary[["0.025quant"]]
  ci_upper <- fitted_summary[["0.975quant"]]
  linpred <- linpred_summary$mean

  # Assemble df_hb
  if (!is.null(time)) {
    df_hb <- data.frame(
      domain = domain,
      time = time,
      y = y,
      hb = hb_est,
      linear_pred = linpred,
      sd = hb_sd,
      mse = hb_mse,
      rse = hb_rse,
      ci_lower = ci_lower,
      ci_upper = ci_upper,
      random_effect = rand_eff,
      stringsAsFactors = FALSE
    )
    if (!is.null(rand_eff_spatial)) df_hb$random_effect_spatial <- rand_eff_spatial
    if (!is.null(rand_eff_temporal)) df_hb$random_effect_temporal <- rand_eff_temporal
  } else {
    df_hb <- data.frame(
      domain = domain,
      y = y,
      hb = hb_est,
      linear_pred = linpred,
      sd = hb_sd,
      mse = hb_mse,
      rse = hb_rse,
      ci_lower = ci_lower,
      ci_upper = ci_upper,
      random_effect = rand_eff,
      stringsAsFactors = FALSE
    )
  }

  df_hb <- .hb_aux_columns(df_hb, family, y, vardir, trials, exposure, beta_phi = beta_phi)

  # 5. Goodness of fit measures
  goodness <- c(
    DIC = if (!is.null(fit$dic$dic)) fit$dic$dic else NA_real_,
    pD = if (!is.null(fit$dic$p.eff)) fit$dic$p.eff else NA_real_,
    WAIC = if (!is.null(fit$waic$waic)) fit$waic$waic else NA_real_,
    pWAIC = if (!is.null(fit$waic$p.eff)) fit$waic$p.eff else NA_real_,
    Marginal_LogLik = if (!is.null(fit$mlik)) fit$mlik[1, 1] else NA_real_
  )

  model_label <- .hb_model_label(family, spatial, temporal, st_interaction, me_cov = me$cov)
  if (!is.null(me_res)) hyper_summary <- me_res$hyperpar

  out <- list(
    df_hb = df_hb,
    hb = df_hb,
    df_eblup = df_hb, # compatibility with eblup methods
    estcoef = estcoef,
    hyperpar = hyper_summary,
    random_effect_var = random_effect_var,
    random_effect_var_time = random_effect_var_time,
    random_effect_var_st = random_effect_var_st,
    phi = phi,
    rho = rho,
    rho_time = rho_time,
    measurement_error = me_res$measurement_error,
    goodness = goodness,
    family = family,
    spatial = spatial,
    temporal = temporal,
    st_interaction = st_interaction,
    level = "area",
    model = model_label,
    convergence = .inla_convergence(fit),
    inla_mode_status = fit$mode$mode.status,
    fit = fit,
    call = call
  )

  class(out) <- c("fastsae_hb_area", "fastsae_hb", "fastsae")
  return(out)
}


#' Posterior (Bayesian) self-benchmarking of an INLA area-level fit
#'
#' Draws from the joint posterior of the linear predictor, maps them to the
#' response scale, adjusts every draw so that the benchmark constraint holds
#' exactly (see `.benchmark_adjust()`), and summarises the adjusted draws.
#' Because the constraint holds draw by draw it also holds for the posterior
#' mean, and the reported SD and credible interval account for it (Bayesian
#' benchmarking, cf. Datta et al., 2011).
#'
#' @param res Result of `.extract_inla_results()` (needs `res$fit`, `res$df_hb`).
#' @param sb_info List from `.setup_self_benchmark()`.
#' @param family Response family.
#' @param n_draws Number of posterior draws.
#' @param seed Seed passed to `INLA::inla.posterior.sample()` (0 = random).
#' @param link Link function (`NULL`: canonical link of `family`).
#' @return `res` with benchmarked `df_hb` columns; the unbenchmarked estimate
#'   is kept in `hb_unbenchmarked`.
#' @noRd
.posterior_benchmark <- function(res, sb_info, family, n_draws = 1000, seed = 0L, link = NULL) {
  n <- nrow(res$df_hb)
  smp <- .inla_draws(res$fit, n_draws, seed)
  rn <- rownames(smp[[1]]$latent)
  pred_rows <- grep("^Predictor:", rn)[seq_len(n)]
  eta <- vapply(smp, function(s) s$latent[pred_rows, 1], numeric(n))
  theta <- .inla_inv_link(eta, family, link)
  theta_bm <- .benchmark_adjust(theta, sb_info, .benchmark_type_for_family(family))
  df <- res$df_hb
  df$hb_unbenchmarked <- df$hb
  df$hb <- rowMeans(theta_bm)
  df$sd <- apply(theta_bm, 1, stats::sd)
  df$mse <- df$sd^2
  df$rse <- ifelse(abs(df$hb) < .Machine$double.eps, NA_real_, df$sd / abs(df$hb) * 100)
  df$ci_lower <- apply(theta_bm, 1, stats::quantile, probs = 0.025, names = FALSE)
  df$ci_upper <- apply(theta_bm, 1, stats::quantile, probs = 0.975, names = FALSE)
  res$df_hb <- df
  res$hb <- df
  if (!is.null(res$df_eblup)) res$df_eblup <- df
  res$benchmark_draws <- n_draws
  res
}

#' Model description shared by the hb_area() engines
#'
#' `me_cov`: covariates measured with error, listed after the structure.
#' @noRd
.hb_model_label <- function(family, spatial, temporal, st_interaction, me_cov = NULL) {
  model_label <- paste0("HB-", toupper(family))
  if (temporal != "none" || spatial != "none") {
    comps <- c()
    if (spatial != "none") comps <- c(comps, toupper(spatial))
    if (temporal != "none") comps <- c(comps, toupper(temporal))
    if (st_interaction != "none") comps <- c(comps, paste0("ST:", toupper(st_interaction)))
    model_label <- paste0(model_label, " (", paste(comps, collapse = " + "), ")")
  } else {
    model_label <- paste0(model_label, " (Non-spatial)")
  }
  if (length(me_cov) > 0) model_label <- paste0(model_label, " [ME: ", paste(me_cov, collapse = ", "), "]")
  model_label
}

#' Auxiliary df_hb columns shared by the hb_area() engines
#'
#' Sampling variances / precisions, binomial totals and count rates, computed
#' from the HB estimate already in `df_hb$hb`. `beta_phi` is the beta precision
#' the model was fitted with (second stage of .beta_phi_from_vardir()).
#' @noRd
.hb_aux_columns <- function(df_hb, family, y, vardir = NULL, trials = NULL, exposure = NULL,
                            beta_phi = NULL) {
  hb_est <- df_hb$hb
  # If vardir provided (Gaussian FH, Beta, or Gamma)
  if (!is.null(vardir)) {
    df_hb$vardir <- vardir
    if (family == "beta") {
      df_hb$precision <- if (!is.null(beta_phi)) beta_phi else pmax(y * (1 - y) / vardir - 1, 1, na.rm = TRUE)
    } else if (family == "gamma") {
      s_dir <- (y^2) / vardir
      df_hb$precision <- s_dir
      df_hb$cv_dir <- sqrt(vardir) / y
    }
  }

  # If trials provided (Binomial or Beta)
  if (!is.null(trials)) {
    df_hb$trials <- trials
    if (family %in% c("binomial", "zib")) {
      df_hb <- .direct_on_hb_scale(df_hb, y, family, trials)
      df_hb$estimated_total <- hb_est * trials
    } else if (family %in% c("beta", "extbeta") && is.null(vardir)) {
      df_hb$precision <- pmax(trials - 1, 1, na.rm = TRUE)
    }
  }

  # If exposure provided (Poisson / NegBinom)
  if (!is.null(exposure)) {
    df_hb <- .direct_on_hb_scale(df_hb, y, family, exposure = exposure)
    df_hb$exposure <- exposure
    df_hb$rate <- hb_est
    df_hb$estimated_count <- hb_est * exposure
  }
  df_hb
}

#' Direct estimates on the scale of the HB estimates
#'
#' Binomial responses are fitted as numbers of cases and count responses with an
#' exposure as counts, while `hb` is a proportion or a rate per unit exposure. The
#' direct estimate `y` is put on the scale of `hb` (so that `y - hb`, the calibration
#' plots and the diagnostics compare like with like), and the fitted cases or counts
#' are kept in `cases` / `count`. Other families are unchanged.
#' @noRd
.direct_on_hb_scale <- function(df_hb, y, family, trials = NULL, exposure = NULL) {
  if (family %in% c("binomial", "zib") && !is.null(trials)) {
    df_hb$y <- y / trials
    df_hb$cases <- y
  } else if (family %in% c("poisson", "nbinomial") && !is.null(exposure)) {
    df_hb$y <- y / exposure
    df_hb$count <- y
  }
  df_hb
}

#' Numbers of cases and trials of a binomial response
#'
#' `y` holds counts, or proportions (all in [0, 1], at least one not a whole number), which
#' become `y * trials` without rounding: with effective sample sizes in `trials`
#' (n / deff), that is the effective number of cases of Chen, Wakefield and Lumley (2014),
#' which need not be a whole number. Whole numbers (up to rounding error) are rounded, so
#' integer data keep INLA's binomial likelihood. `non_integer` tells whether the fit needs
#' the "xbinomial" likelihood.
#' @noRd
.binomial_cases <- function(y, trials, unit = "area") {
  y <- as.numeric(y)
  trials <- as.numeric(trials)
  obs <- !is.na(y)
  if (any(!is.finite(trials[obs]) | trials[obs] <= 0)) {
    cli::cli_abort("{.arg trials} must be finite and strictly positive for every sampled {unit}.")
  }
  if (any(obs) && all(y[obs] >= 0 & y[obs] <= 1) && any(y[obs] %% 1 != 0)) {
    cli::cli_alert_info("Response {.arg y} appears to be proportions; using {.code y * trials} as the number of cases (not rounded).")
    y <- y * trials
  }
  whole <- obs & .is_whole(y)
  y[whole] <- round(y[whole])
  if (any(y[obs] < 0 | y[obs] > trials[obs])) {
    cli::cli_abort(c(
      "The binomial response must lie between 0 and {.arg trials} (counts) or between 0 and 1 (proportions).",
      "x" = "{sum(y[obs] < 0 | y[obs] > trials[obs])} sampled {unit}{?s} outside that range."
    ))
  }
  list(y = y, non_integer = .binomial_non_integer(y, trials))
}

#' Whole numbers up to rounding error
#' @noRd
.is_whole <- function(x) abs(x - round(x)) <= 1e-8 * pmax(1, abs(x))

#' Does a binomial response have non-integer cases or trials among its sampled rows?
#' @noRd
.binomial_non_integer <- function(y, trials) {
  obs <- !is.na(y)
  !all(.is_whole(c(y[obs], trials[obs])))
}

#' Is a likelihood available in the installed INLA?
#' @noRd
.inla_has_likelihood <- function(name) name %in% names(INLA::inla.models()$likelihood)

#' INLA likelihood of a binomial response
#'
#' "xbinomial" accepts non-integer numbers of cases and trials (effective sample sizes);
#' on whole numbers it gives the same posterior as "binomial", which is kept for them.
#' @noRd
.inla_binomial_family <- function(non_integer) {
  if (!non_integer) {
    return("binomial")
  }
  if (!.inla_has_likelihood("xbinomial")) {
    cli::cli_abort(c(
      "Non-integer numbers of cases or trials (effective sample sizes) need INLA's {.val xbinomial} likelihood, which the installed {.pkg INLA} does not have.",
      "i" = "Update {.pkg INLA}, or use {.code engine = \"jax\"}."
    ))
  }
  "xbinomial"
}

#' Link functions supported per response family (INLA names)
#'
#' The first entry is the canonical link used when `link = NULL`.
#' @noRd
.inla_links <- function(family) {
  switch(family,
    gaussian = "identity",
    binomial = ,
    beta = c("logit", "probit", "cloglog", "loglog"),
    "log" # poisson, nbinomial, gamma
  )
}

#' Validate `inla_engine(link = )` against the response family
#' @return The link to use (canonical when `link` is `NULL`).
#' @noRd
.check_inla_link <- function(link, family) {
  ok <- .inla_links(family)
  if (is.null(link)) {
    return(ok[1])
  }
  link <- tolower(link)
  if (!link %in% ok) {
    cli::cli_abort(c(
      "{.code link = \"{link}\"} is not available for {.code family = \"{family}\"}.",
      "i" = "Use {.or {.val {ok}}}."
    ))
  }
  link
}

#' Inverse link: linear predictor to the mean scale
#' @noRd
.inla_inv_link <- function(eta, family, link = NULL) {
  link <- link %||% .inla_links(family)[1]
  switch(link,
    identity = eta,
    logit = stats::plogis(eta),
    probit = stats::pnorm(eta),
    cloglog = 1 - exp(-exp(eta)),
    loglog = exp(-exp(-eta)),
    log = exp(eta)
  )
}

#' Link: mean scale to the linear predictor (inverse of .inla_inv_link())
#' @noRd
.inla_link <- function(mu, family, link = NULL) {
  link <- link %||% .inla_links(family)[1]
  switch(link,
    identity = mu,
    logit = stats::qlogis(mu),
    probit = stats::qnorm(mu),
    cloglog = log(-log(1 - mu)),
    loglog = -log(-log(mu)),
    log = log(mu)
  )
}

#' Convergence of an INLA fit
#'
#' INLA returns a fit, not an error, when the search for the posterior mode of
#' the hyperparameters fails: it then reports \code{ok = FALSE} or a non-zero
#' \code{mode$mode.status}. A failure is reported as a warning.
#' @noRd
.inla_convergence <- function(fit) {
  status <- fit$mode$mode.status
  ok <- !isFALSE(fit$ok) && (is.null(status) || isTRUE(status == 0))
  if (!ok) {
    cli::cli_warn(c(
      "INLA did not locate the posterior mode of the hyperparameters reliably{if (!is.null(status)) paste0(' (mode status ', status, ')') else ''}.",
      "i" = "The estimates are returned but are not reliable; try a more informative prior, rescaled covariates or {.code inla_engine(strategy = \"laplace\")}."
    ))
  }
  ok
}

# ---- Covariates measured with error (hb_area(var_x = )) ------------------------

#' INLA terms of the covariates measured with error
#'
#' One classical measurement error term per covariate (INLA's "mec"; Muff et al.,
#' 2015): with w = x + e, e ~ N(0, C) and x ~ N(mu, sigma^2), the term is beta x,
#' where x | w is Gaussian with precision 1 / sigma^2 + 1 / C, and beta is a
#' hyperparameter with the prior of the other coefficients (control.fixed). The
#' functional model fixes 1 / sigma^2 at 1e-8 / var(w), a flat prior on x. The
#' structural model fixes mu and sigma at their posterior mode given w
#' (.me_x_mode()): y adds little information on them, and as two more
#' hyperparameters they moved the posterior means of the area parameters by up to
#' 0.22 posterior SD against Stan, which integrates them out (INLA's CCD over four
#' hyperparameters; a grid matched Stan, but the system killed INLA on a binomial
#' model with 500 areas), while at their mode the means were within 0.03 SD
#' (benchmarks/validation/me_area.R). INLA's defaults do not fit these models:
#' beta ~ N(1, 1000), and a log-gamma(1, 1e4) prior that pulls 1 / sigma^2 towards 0
#' (sigma^2 about 250 for a true 4 in a test).
#'
#' Inside the term the covariate is divided by s = sd(w), so that beta s, mu / s and
#' sigma / s are of order one in any unit (the intercept is unchanged), and the
#' initial value of beta comes from least squares on the link scale (INLA starts at
#' 1, and beta = 0 is a singular point of the term). A variance of 0 (a value
#' without error) is floored at 1e-8 var(w): the fit then matched the one with the
#' covariate as a fixed effect to 7.5e-4 in the posterior means and 0.5% in the
#' SDs. INLA maps equal values of w to one true value, so rows that do not share
#' one (see .me_spec()) get values a few ulps apart.
#' @return A list with `terms` (per covariate: the `index` column, its per-row
#'   values `x`, the `values`, `scale` and `hyper` of the term, the scale factor
#'   `s`, and for the structural model `mu_x` and `sigma2_x` in the unit of the
#'   covariate), `cov`, `model`, and `coef_order` (the columns of `X`).
#' @noRd
.me_inla_terms <- function(me, y, X, family, trials = NULL, exposure = NULL, link = NULL,
                           control_fixed = NULL) {
  b_ls <- .me_initial_beta(X, y, family, trials, exposure, link)
  terms <- lapply(seq_along(me$cov), function(k) {
    s <- stats::sd(me$w[, k])
    first <- !duplicated(me$group[, k])
    wg <- me$w[first, k] / s
    cg <- me$var[first, k] / s^2
    values <- .me_jitter_ties(wg)
    prior <- .me_beta_prior(control_fixed, me$cov[k])
    b_init <- b_ls[[me$cov[k]]] * s
    floor_b <- 0.01 * attr(b_ls, "scale")
    if (!is.finite(b_init) || abs(b_init) < floor_b) b_init <- if (isTRUE(b_init < 0)) -floor_b else floor_b
    hyper <- list(
      beta = list(prior = "gaussian", param = c(prior[["mean"]] * s, max(prior[["prec"]], 1e-10) / s^2), initial = b_init, fixed = FALSE),
      prec.u = list(initial = 0, fixed = TRUE)
    )
    xm <- if (me$model == "structural") .me_x_mode(wg, cg) else c(mu = mean(wg), sigma2 = 1e8)
    hyper$mean.x <- list(initial = xm[["mu"]], fixed = TRUE)
    hyper$prec.x <- list(initial = -log(xm[["sigma2"]]), fixed = TRUE)
    list(
      index = paste0("..me_", k, ".."), x = values[me$group[, k]], values = values,
      scale = 1 / pmax(cg, 1e-8), hyper = hyper, s = s,
      mu_x = if (me$model == "structural") xm[["mu"]] * s,
      sigma2_x = if (me$model == "structural") xm[["sigma2"]] * s^2
    )
  })
  list(terms = terms, cov = me$cov, model = me$model, coef_order = colnames(X))
}

#' Prior mean and precision of a coefficient from INLA's control.fixed
#'
#' `mean` and `prec` are numbers or lists by covariate name with a "default"
#' (INLA's defaults: 0 and 0.001).
#' @noRd
.me_beta_prior <- function(control_fixed, cov) {
  pick <- function(x, default) {
    if (is.null(x)) {
      return(default)
    }
    if (is.list(x)) {
      return(as.numeric(x[[cov]] %||% x[["default"]] %||% default))
    }
    as.numeric(x)[1]
  }
  c(mean = pick(control_fixed$mean, 0), prec = pick(control_fixed$prec, 0.001))
}

#' Make repeated values distinct by a few ulps (64 eps relative), in order of appearance
#' @noRd
.me_jitter_ties <- function(x) {
  repeat {
    id <- match(x, unique(x))
    k <- stats::ave(id, id, FUN = seq_along) - 1L
    if (all(k == 0L)) {
      return(x)
    }
    x <- x + k * 64 * .Machine$double.eps * pmax(1, abs(x))
  }
}

#' Least-squares coefficients on the link scale, as initial values
#'
#' The direct estimates of the sampled rows on the link scale (proportions kept
#' inside (0, 1), counts + 0.5 per unit exposure) regressed on X; attribute
#' `scale` is the SD of that response.
#' @noRd
.me_initial_beta <- function(X, y, family, trials = NULL, exposure = NULL, link = NULL) {
  z <- switch(family,
    gaussian = y,
    binomial = {
      n <- pmax(trials, 1)
      .inla_link(pmin(pmax(y / n, 0.5 / n), 1 - 0.5 / n), family, link)
    },
    beta = .inla_link(pmin(pmax(y, 1e-4), 1 - 1e-4), family, link),
    gamma = log(y),
    log((y + 0.5) / (if (is.null(exposure)) 1 else exposure))
  )
  ok <- !is.na(y) & is.finite(z)
  b <- stats::lm.fit(X[ok, , drop = FALSE], z[ok])$coefficients
  b[!is.finite(b)] <- 0
  names(b) <- colnames(X)
  sz <- stats::sd(z[ok])
  structure(b, scale = if (is.finite(sz) && sz > 0) sz else 1)
}

#' Coefficients and hyperparameters of the measurement error terms of an INLA fit
#'
#' The rows "MEC beta for ..me_k.." are put back in the unit of the covariate
#' (beta / s; the quantiles are monotone in it) and named after it. The mean and
#' variance of the true values of the structural model are the fixed values of
#' .me_inla_terms().
#' @return A list with the `estcoef` rows, the `hyperpar` table and the
#'   `measurement_error` element of the fit.
#' @noRd
.me_inla_summary <- function(fit, me) {
  hs <- as.data.frame(fit$summary.hyperpar)
  num <- vapply(hs, is.numeric, logical(1))
  coef_rows <- vector("list", length(me$terms))
  for (k in seq_along(me$terms)) {
    tm <- me$terms[[k]]
    rn <- paste("MEC beta for", tm$index)
    hs[rn, num] <- hs[rn, num] / tm$s
    b <- hs[rn, , drop = FALSE]
    z <- b$mean / ifelse(b$sd > 0, b$sd, NA_real_)
    coef_rows[[k]] <- data.frame(
      beta = b$mean,
      std.error = b$sd,
      zvalue = z,
      pvalue = 2 * stats::pnorm(abs(z), lower.tail = FALSE),
      ci_lower = b[["0.025quant"]],
      ci_upper = b[["0.975quant"]],
      row.names = me$cov[k]
    )
    rownames(hs)[rownames(hs) == rn] <- paste("MEC beta for", me$cov[k])
  }
  structural <- me$model == "structural"
  term_value <- function(name) stats::setNames(vapply(me$terms, `[[`, numeric(1), name), me$cov)
  list(
    estcoef = do.call(rbind, coef_rows),
    hyperpar = hs,
    measurement_error = list(
      model = me$model,
      covariates = me$cov,
      mu_x = if (structural) term_value("mu_x"),
      sigma2_x = if (structural) term_value("sigma2_x")
    )
  )
}

#' Posterior mode of the mean and variance of the true values given the observed ones
#'
#' w_g ~ N(mu, sigma^2 + C_g) for the (scaled) observed values of the true values g,
#' with the priors of the structural model on the scaled covariate: mu ~ N(mean w,
#' 100^2) and sigma ~ half-normal(1); the mode of (mu, log sigma).
#' @noRd
.me_x_mode <- function(w, C) {
  lp <- function(p) {
    sig <- exp(p[2])
    sum(stats::dnorm(w, p[1], sqrt(sig^2 + C), log = TRUE)) +
      stats::dnorm(p[1], mean(w), 100, log = TRUE) + stats::dnorm(sig, 0, 1, log = TRUE) + p[2]
  }
  vw <- stats::var(w)
  init <- c(mean(w), 0.5 * log(max(vw - mean(C), 0.05 * vw)))
  opt <- stats::optim(init, function(p) -lp(p), method = "BFGS")
  c(mu = opt$par[1], sigma2 = exp(2 * opt$par[2]))
}
