#' Hierarchical Bayes for Unit-Level Small Area Estimation
#'
#' @description
#' Estimates small area parameters using unit-level Hierarchical Bayesian models
#' (Battese-Harter-Fuller model and generalized linear mixed models)
#' with Integrated Nested Laplace Approximations (\pkg{INLA}) or by full MCMC
#' (\code{\link{jax_engine}()}, NumPyro NUTS). Supports Gaussian,
#' Binomial (logistic regression for binary unit responses), and Poisson likelihoods,
#' with optional spatial random effect structures (BYM2, Besag) and finite
#' population adjustments.
#'
#' @param formula An object of class \code{formula} specifying the unit-level
#'   fixed-effects model (e.g., \code{y ~ x1 + x2}). Factors, interactions, transformed
#'   covariates such as \code{log(x)} and a model without an intercept (\code{y ~ 0 + x}) are
#'   allowed, \code{offset()} is not.
#' @param unit_data A \code{data.frame} containing the unit-level survey sample data.
#' @param Xpop A \code{data.frame} containing auxiliary population information for all
#'   domains (either domain population means or unit-level population records). Must contain
#'   the domain identifier specified by \code{domain_var}. See Details for transformed
#'   covariates and factors.
#' @param domain_var Character string specifying the column name for the domain identifier
#'   in both \code{unit_data} and \code{Xpop}.
#' @param popsize_var Optional character string specifying the column name for domain population
#'   sizes (\eqn{N_d}) in \code{Xpop} (in a unit-level \code{Xpop} the same value in all rows
#'   of a domain; its rows are not counted). If provided, finite population adjustment
#'   \eqn{\hat{\bar{Y}}_d = f_d \bar{y}_{d,s} + (1 - f_d) \hat{\mu}_{d,r}} is computed,
#'   where \eqn{f_d = n_d / N_d}. If \code{NULL}, the superpopulation expectation
#'   \eqn{\hat{\bar{Y}}_d = \bar{X}_d^\top \hat{\beta} + \hat{u}_d} is reported.
#' @param family Character string specifying the response likelihood. Options:
#'   \itemize{
#'     \item \code{"gaussian"}: Continuous response (Battese-Harter-Fuller model, default).
#'     \item \code{"binomial"}: Binary / Bernoulli response (0 or 1, e.g. poverty indicator).
#'     \item \code{"poisson"}: Count response (non-negative integer).
#'   }
#'   The domain means of \code{"binomial"} and \code{"poisson"} are approximate and biased; see
#'   Details.
#' @param spatial Character string specifying the spatial random effect structure across domains:
#'   \itemize{
#'     \item \code{"none"}: Non-spatial independent and identically distributed (IID) domain effects (default).
#'     \item \code{"bym2"}: Scaled Besag-York-Molli\enc{é}{e} 2 spatial model (Riebler et al., 2016).
#'     \item \code{"besag"}: Intrinsic Conditional Autoregressive (ICAR) spatial model.
#'   }
#' @param W Proximity or spatial adjacency matrix. Can be a square \code{matrix},
#'   \code{Matrix}, or \code{spdep} \code{nb} or \code{listw} object. Dimensions must
#'   match the total number of unique domains in \code{Xpop}. Required when \code{spatial != "none"}.
#' @param popnmean_xpop Optional matrix or data frame of the population means of the
#'   covariates: one row per domain, in the order in which the domains appear in \code{Xpop},
#'   with the columns of the design matrix (matched by name if all names are there, otherwise by
#'   position, with or without the intercept). If \code{NULL} (default), they are taken from
#'   \code{Xpop}.
#' @param engine Estimation engine: \code{"inla"} (default) or an \code{\link{inla_engine}()}
#'   object, or \code{"jax"} or a \code{\link{jax_engine}()} object for MCMC (see the section
#'   Engines). An \code{inla_engine()} holds the approximation strategy, the priors (\code{prior_prec}, default
#'   half-normal with the scale of the unit responses for \code{family = "gaussian"}, see
#'   \code{\link{inla_engine}()}; \code{prior_phi} for BYM2),
#'   \code{scale_model} and further \code{INLA::inla()} arguments. The Gaussian model is
#'   fitted in INLA's \code{"classic"} mode, the binomial and Poisson models in INLA's default
#'   \code{"compact"} mode (for them classic was much slower: 72 s against 2.6 s for 4000
#'   binary units); \code{inla_engine(inla.mode = )} selects a mode.
#' @param scale Logical. If \code{TRUE} (default), the model is fitted to the response divided by
#'   its standard deviation (\code{family = "gaussian"} only) and to the
#'   columns of the design matrix divided by theirs, and all results are returned in the units
#'   of the data, so they do not depend on those units (rupiah or millions of rupiah, a
#'   proportion or a percentage). \code{FALSE} fits the data as they are. See the section Units
#'   of the data in \code{\link{hb_area}}.
#' @param print_result Logical. If \code{TRUE} (default), prints a summary of results.
#'
#' @returns An object of class \code{c("fastsae_hb_unit", "fastsae_hb", "fastsae")} containing:
#' \itemize{
#'   \item \code{df_hb}: Data frame with domain estimates, including:
#'     \itemize{
#'       \item \code{domain}: Domain identifier.
#'       \item \code{hb}: Estimated domain mean or proportion.
#'       \item \code{linear_pred}: Posterior mean of domain linear predictor.
#'       \item \code{sd}: Posterior standard deviation (standard error).
#'       \item \code{mse}: Posterior variance (\eqn{\text{sd}^2}), named as in the EBLUP results.
#'       \item \code{rse}: Relative Standard Error (\%).
#'       \item \code{ci_lower}: 2.5\% quantile of posterior credible interval.
#'       \item \code{ci_upper}: 97.5\% quantile of posterior credible interval.
#'       \item \code{samp_size}: Sample size (\eqn{n_d}) in the domain (0 for unsampled).
#'       \item \code{pop_size}: Population size (\eqn{N_d}), if \code{popsize_var} is provided.
#'       \item \code{estimated_total}: Estimated domain population total (if \code{popsize_var} is provided).
#'       \item \code{sample_mean}: Direct sample mean (\eqn{\bar{y}_{d,s}}).
#'       \item \code{random_effect}: Posterior mean of domain random effect (\eqn{\hat{u}_d}).
#'     }
#'   \item \code{estcoef}: Data frame of estimated regression coefficients (posterior mean, sd, z-value, p-value, credible intervals).
#'   \item \code{hyperpar}: Data frame of hyperparameter posterior estimates.
#'   \item \code{random_effect_var}: Posterior mean of the domain random effect variance
#'     (\eqn{\sigma_u^2}). With few domains its posterior is skewed and INLA's summary
#'     of it can be inaccurate (on \code{cornsoybean}, 12 counties: about 115 against an exact
#'     posterior mean of 100 and median of 68, while the county means and SDs agree with the
#'     exact posterior). Do not read it as a REML
#'     estimate; the domain estimates in \code{df_hb} are the reliable output.
#'   \item \code{residual_var}: Estimated residual variance (\eqn{\sigma_e^2}, for Gaussian).
#'   \item \code{phi}: Estimated spatial variance proportion (for BYM2).
#'   \item \code{goodness}: Model fit metrics (DIC, WAIC, Marginal Log-Likelihood).
#'   \item \code{family}: Response family used.
#'   \item \code{spatial}: Spatial model type used.
#'   \item \code{unsampled_domains}: Character vector of unsampled domain identifiers.
#'   \item \code{scaling}: Scales of the response (\code{y}) and of the design columns (\code{x})
#'     used with \code{scale = TRUE}, as in \code{\link{hb_area}}.
#'   \item \code{fit}: Fitted INLA model object, in the units of the data as described in
#'     \code{\link{hb_area}} (the NumPyro output for \code{jax_engine()}).
#'   \item \code{engine}, \code{engine_spec}: Engine name (\code{"inla"} or \code{"jax"}) and its settings.
#'   \item \code{draws}, \code{rhat_max}, \code{device}, \code{elapsed_seconds}: With
#'     \code{jax_engine()}, the domains x draws matrix of the domain means (if
#'     \code{keep_draws = TRUE}), the largest split R-hat (\code{convergence} is
#'     \code{rhat_max < 1.05}), the device used and the sampling time.
#'   \item \code{call}: Matched function call.
#' }
#'
#' @details
#' \strong{Population means.} The domain means are predicted at the population means of the
#' columns of the design matrix (Battese, Harter and Fuller, 1988). For a transformed covariate
#' this is the mean of \code{log(x)}, not the logarithm of the mean of \code{x}, and for a factor
#' the share of each level. With unit-level records in \code{Xpop} they are computed from
#' the records. With one row per domain, \code{Xpop} needs a column with the name of each such
#' column (\code{`log(x)`}, \code{gb} for level \code{b} of \code{g}); a term is computed from the
#' covariates in \code{Xpop} only if this gives its mean, as for \code{I(x / 1000)} or a factor
#' that is constant within the domains, and is an error otherwise.
#'
#' \strong{Non-Gaussian families.} The non-sampled part of a domain mean is predicted at the
#' mean covariates of the non-sampled units, \eqn{g^{-1}(\bar x_{d,r}^\top\beta + u_d)}. For the
#' identity link of \code{"gaussian"} this is the mean of \eqn{x_j^\top\beta + u_d} over the
#' units. For the logit and log links of \code{"binomial"} and \code{"poisson"} it is not: the
#' mean of \eqn{g^{-1}(x_j^\top\beta + u_d)} over the units differs from it whenever the
#' covariates vary within the domain (for the log link it is larger by the factor
#' \eqn{E[\exp((x_j - \bar x)^\top\beta)] > 1}). In a simulation with one normal covariate of
#' within-domain variance 1, the domain means of the sampled domains were biased by -8\%
#' (binomial, slope 1.2) and -16\% (Poisson, slope 0.6), and the 95\% credible intervals
#' covered the true means in 90\% and 78\% of the cases. Unbiased estimation needs the covariates
#' of every population unit, as in the empirical best predictor of Molina and Rao (2010); a
#' unit-level \code{Xpop} is currently averaged per domain. A warning is given for these families.
#'
#' @section Engines:
#' Both engines fit the same model from the sampled units, with the same default priors, and
#' return the same structure. The standard deviations of the domain effect and, for
#' \code{"gaussian"}, of the unit errors have half-normal priors with scale \eqn{s_y}, the
#' standard deviation of the sampled unit responses (scale 1 on the link scale for
#' \code{"binomial"} and \code{"poisson"}), and the coefficients
#' \eqn{N(0, 1000)} priors on the scale of the standardised data (see \code{scale}).
#' \code{jax_engine(priors = "weakly_informative")} uses half-normal(1) standard deviations and
#' \eqn{N(0, 10^2)} coefficients (\eqn{N(0, 2.5^2)} for \code{"binomial"}) on that scale instead. See \code{vignette("hb-priors", package = "fastsae")}. The domain means, SDs and 2.5\%/97.5\% quantiles are computed from the MCMC
#' draws; with \code{popsize_var} each draw of the Gaussian domain mean includes the mean error of
#' the non-sampled units, \eqn{N(0, \sigma_e^2 / (N_d - n_d))} for that draw of \eqn{\sigma_e^2}
#' (the INLA engine adds its posterior mean to the variance and gives a normal interval).
#'
#' The following comparisons were made with the earlier default priors (half-normal(1) on the
#' standardised scale for \code{jax_engine()}, INLA's log-gamma priors on the precisions). On simulated data (30 domains, three unsampled) a Stan fit of the same model and priors gave
#' domain means within 0.04 posterior SD and SDs within 5\% for the Gaussian (also with BYM2),
#' Bernoulli and Poisson models. With their own priors, \code{hbsae::fSAE(method = "HB")}
#' (Gaussian, numerical integration over the variance ratio, flat priors) and the INLA engine
#' gave domain means within 0.1 and 0.06 posterior SD. With few domains the prior of the domain
#' variance matters: on \code{cornsoybean} (12 counties) the county SDs of the JAX engine were
#' 1.1-1.4 times those of INLA under these earlier priors. With the current shared priors they
#' are 0.98-1.06 times those of INLA, and both engines match the exact posterior (INLA within
#' 0.06 and JAX within 0.14 posterior SD).
#'
#' @references
#' \enumerate{
#'   \item Molina, I., & Rao, J. N. K. (2010). Small area estimation of poverty indicators.
#'     \emph{Canadian Journal of Statistics}, 38(3), 369-385.
#'   \item Battese, G. E., Harter, R. M., & Fuller, W. A. (1988). An error-components model
#'     for prediction of county crop areas using survey and satellite data.
#'     \emph{Journal of the American Statistical Association}, 83(401), 28-36.
#'   \item Rao, J. N. K., & Molina, I. (2015). \emph{Small Area Estimation} (2nd ed.). John Wiley & Sons.
#'   \item Riebler, A., S\enc{ø}{o}rbye, S. H., Simpson, D., & Rue, H. (2016). An intuitive Bayesian spatial model
#'     for disease mapping that accounts for scaling. \emph{Statistical Methods in Medical Research}, 25(4), 1145-1165.
#'   \item Rue, H., Martino, S., & Chopin, N. (2009). Approximate Bayesian inference for latent Gaussian
#'     models by using integrated nested Laplace approximations.
#'     \emph{Journal of the Royal Statistical Society: Series B}, 71(2), 319-392.
#' }
#'
#' @export
#' @examples
#' \donttest{
#' if (requireNamespace("INLA", quietly = TRUE)) {
#'   library(fastsae)
#'   data(cornsoybean)
#'   data(cornsoybeanmeans)
#'
#'   # Prepare auxiliary population means
#'   df_pop <- cornsoybeanmeans
#'   names(df_pop)[names(df_pop) == "MeanCornPixPerSeg"] <- "CornPix"
#'   names(df_pop)[names(df_pop) == "MeanSoyBeansPixPerSeg"] <- "SoyBeansPix"
#'
#'   # Unit survey data
#'   df_sample <- cornsoybean
#'   names(df_sample)[names(df_sample) == "County"] <- "CountyIndex"
#'
#'   # Fit unit-level Hierarchical Bayes model
#'   fit_hb_u <- hb_unit(
#'     formula = CornHec ~ CornPix + SoyBeansPix,
#'     unit_data = df_sample,
#'     Xpop = df_pop,
#'     domain_var = "CountyIndex",
#'     popsize_var = "PopnSegments"
#'   )
#'   print(fit_hb_u)
#' }
#' }
hb_unit <- function(
  formula,
  unit_data,
  Xpop,
  domain_var,
  popsize_var = NULL,
  family = c("gaussian", "binomial", "poisson"),
  spatial = c("none", "bym2", "besag"),
  W = NULL,
  popnmean_xpop = NULL,
  engine = "inla",
  scale = TRUE,
  print_result = TRUE
) {
  family <- match.arg(family)
  .check_flag(scale, "scale")
  engine <- .resolve_inla_engine(
    engine, "hb_unit",
    defaults = list(
      prior_prec = .default_prior_prec(.response_or_null(formula, unit_data), family),
      prior_phi = list(prior = "pc", param = c(0.5, 0.5))
    ),
    used = c("scale_model", "prior_prec", "prior_phi")
  )
  strategy <- engine$strategy
  scale_model <- engine$scale_model
  # referenced by name in the INLA formula
  prior_prec <- engine$prior_prec
  prior_phi <- engine$prior_phi

  # 1. Dependency checks
  if (engine$name == "inla") .check_inla_installed()

  spatial <- match.arg(spatial)
  if (family != "gaussian") {
    cli::cli_warn(c(
      "For {.code family = \"{family}\"} the domain means are predicted at the mean covariates of the non-sampled units, which is biased for a nonlinear link.",
      "i" = "In a simulation the bias was -8% (binomial) to -16% (Poisson), with 78-90% coverage of the 95% intervals; see the Details of {.fn hb_unit}."
    ))
  }

  # 2. Input validation
  if (!inherits(formula, "formula")) {
    cli::cli_abort("{.arg formula} must be a valid formula object.")
  }
  if (!is.data.frame(unit_data)) {
    cli::cli_abort("{.arg unit_data} must be a data frame.")
  }
  if (!is.data.frame(Xpop)) {
    cli::cli_abort("{.arg Xpop} must be a data frame.")
  }
  if (!is.character(domain_var) || length(domain_var) != 1) {
    cli::cli_abort("{.arg domain_var} must be a single character string.")
  }
  if (!domain_var %in% names(unit_data)) {
    cli::cli_abort("Domain identifier {.val {domain_var}} not found in {.arg unit_data}.")
  }
  if (!domain_var %in% names(Xpop)) {
    cli::cli_abort("Domain identifier {.val {domain_var}} not found in {.arg Xpop}.")
  }
  if (!is.null(popsize_var) && !popsize_var %in% names(Xpop)) {
    cli::cli_abort("Population size variable {.val {popsize_var}} not found in {.arg Xpop}.")
  }

  # 3. Process unit sample data
  if (length(attr(stats::terms(formula), "term.labels")) == 0) {
    cli::cli_abort("Formula must contain at least one predictor variable.")
  }
  .check_no_offset(formula)
  # logical covariates are 0/1, so that Xpop can hold their shares
  covariates <- all.vars(stats::delete.response(stats::terms(formula)))
  unit_data <- .logical_to_numeric(unit_data, covariates)
  Xpop <- .logical_to_numeric(Xpop, covariates)

  formuladata_s <- stats::model.frame(
    formula,
    na.action = stats::na.omit, data = unit_data, drop.unused.levels = TRUE
  )
  if (!is.null(attr(formuladata_s, "na.action"))) {
    unit_data <- unit_data[-attr(formuladata_s, "na.action"), , drop = FALSE]
  }
  dom_s <- unit_data[[domain_var]]

  y_s <- stats::model.response(formuladata_s)
  n_sample <- nrow(formuladata_s)
  if (family == "binomial" && !all(y_s %in% c(0, 1))) {
    cli::cli_abort("For {.code family = \"binomial\"} the unit responses must be 0 or 1.")
  }
  if (family == "poisson" && any(y_s < 0 | y_s %% 1 != 0)) {
    cli::cli_abort("For {.code family = \"poisson\"} the unit responses must be non-negative integer counts.")
  }

  # 4. Domains and population means of the design columns
  all_domains <- unique(Xpop[[domain_var]])
  n_domains <- length(all_domains)

  # Check if any sample domain is missing in Xpop
  missing_in_pop <- setdiff(unique(dom_s), all_domains)
  if (length(missing_in_pop) > 0) {
    cli::cli_abort(
      "The following domain(s) in {.arg unit_data} are missing from {.arg Xpop}: {paste(missing_in_pop, collapse = ', ')}"
    )
  }

  # Unsampled domains
  unsampled_domains <- setdiff(all_domains, unique(dom_s))

  unit_dom_id <- match(as.character(dom_s), as.character(all_domains))
  pop_dom_id <- match(Xpop[[domain_var]], all_domains)
  design_s <- .unit_design(formuladata_s, unit_data, unit_dom_id, Xpop, pop_dom_id, n_domains, popnmean_xpop)
  X_s <- design_s$sample
  X_p <- design_s$population
  .check_xpop_na(X_p, all_domains)
  .check_unit_finite(X_s, "unit_data")
  .check_unit_finite(X_p, "Xpop")

  # One row per domain, with the population sizes
  Xpop_domain <- Xpop[match(all_domains, Xpop[[domain_var]]), , drop = FALSE]
  if (!is.null(popsize_var)) {
    Xpop_domain[[popsize_var]] <- .domain_sizes(Xpop[[popsize_var]], pop_dom_id, all_domains)
  }

  # 5. Spatial matrix preparation
  adj_graph <- NULL
  if (spatial != "none") {
    adj_res <- .convert_spatial_weights(W, n_domains = n_domains, spatial = spatial, domain_names = all_domains)
    adj_graph <- adj_res$graph
  }

  # 6. Sampled units, then one prediction row per domain (response NA)
  # With a finite population (popsize_var), the domain mean is
  #   Ybar_d = f_d * ybar_{d,s} + (1 - f_d) * Ybar_{d,r},
  # and Ybar_{d,r} must be predicted at the NON-SAMPLED covariate mean
  #   xbar_{d,r} = (N_d * Xbar_d - n_d * xbar_{d,s}) / (N_d - n_d),
  # not at the population mean Xbar_d (cf. the BHF EBLUP in eblup_bhf()).
  if (!is.null(popsize_var)) {
    N_pop <- as.numeric(Xpop_domain[[popsize_var]])
    n_samp <- tabulate(unit_dom_id, n_domains)
    has_r <- n_samp > 0 & !is.na(N_pop) & N_pop > n_samp
    xbar_s <- .domain_means(X_s, unit_dom_id, n_domains)
    X_p[has_r, ] <- (N_pop[has_r] * X_p[has_r, ] - n_samp[has_r] * xbar_s[has_r, ]) /
      (N_pop[has_r] - n_samp[has_r])
  }
  X_fit <- rbind(X_s, X_p)
  combined_df <- data.frame(
    y = c(as.numeric(y_s), rep(NA_real_, n_domains)),
    ..dom_id.. = c(unit_dom_id, seq_len(n_domains))
  )

  if (engine$name == "jax") {
    cl <- match.call()
    result <- .fit_jax_unit(
      formula = formula, X_mat = X_fit, combined_df = combined_df,
      n_sample = n_sample, y_s = y_s, dom_s = dom_s, all_domains = all_domains,
      Xpop_domain = Xpop_domain, popsize_var = popsize_var, family = family,
      spatial = spatial, adj_graph = adj_graph, unsampled_domains = unsampled_domains,
      engine = engine, scale = scale, call = cl
    )
    if (print_result) {
      print(result)
      if (length(unsampled_domains) > 0) {
        cli::cli_alert_info("{length(unsampled_domains)} domain(s) are unsampled (synthetic prediction applied).")
      }
    }
    return(invisible(result))
  }

  # Units of the response and the covariates (sampled units); the priors are given in the
  # unit of the response. INLA gets the columns of the design, also with scale = FALSE: the
  # prediction rows are means of these columns, not values of the covariates.
  sc <- .hb_scaling(scale, combined_df$y, X_fit, family)
  design <- .inla_design(scale, X_fit, sc, always = TRUE)
  if (scale) .check_scaled_inla_args(engine$inla_args, sc, design)
  combined_df[names(design$data)] <- design$data
  prior_prec <- .scale_prec_prior(prior_prec, sc$y, "prior_prec")

  # 7. Construct INLA formula
  fixed_str <- .inla_fixed_str(formula, design$cols)
  rand_str <- switch(spatial,
    "none" = "f(..dom_id.., model = 'iid', hyper = list(prec = prior_prec))",
    "bym2" = paste0(
      "f(..dom_id.., model = 'bym2', graph = adj_graph, scale.model = ",
      scale_model, ", hyper = list(prec = prior_prec, phi = prior_phi))"
    ),
    "besag" = paste0(
      "f(..dom_id.., model = 'besag', graph = adj_graph, scale.model = ",
      scale_model, ", hyper = list(prec = prior_prec))"
    )
  )

  inla_form <- stats::as.formula(paste("y ~", fixed_str, "+", rand_str))

  # Thread control for numerical determinism
  old_inla_threads <- tryCatch(INLA::inla.getOption("num.threads"), error = function(e) NULL)
  if (!is.null(old_inla_threads)) {
    INLA::inla.setOption("num.threads", "1:1")
    on.exit(INLA::inla.setOption("num.threads", old_inla_threads), add = TRUE)
  }

  inla_args <- list(
    formula = inla_form,
    data = combined_df,
    family = family,
    control.predictor = list(compute = TRUE, link = 1),
    control.inla = list(strategy = strategy),
    control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE, mlik = TRUE),
    num.threads = 1
  )
  # With few domains the posterior of sigma_u^2 can have a near-flat ridge towards 0
  # (it did under the earlier vague log-gamma prior), on which INLA's mode search can stall (sigma_u^2 ~ 1 instead of ~ 60 on
  # cornsoybean, depending on threads); start it at the REML estimates.
  if (family == "gaussian" && spatial == "none") {
    theta0 <- .hb_unit_reml_start(X_s, y_s, unit_dom_id, n_domains)
    if (!is.null(theta0)) inla_args$control.mode <- list(theta = theta0 + 2 * log(sc$y), restart = TRUE)
  }
  # INLA's default "compact" mode gave different county means and SDs on
  # identical calls (cornsoybean), with SDs 8-15% above the exact posterior
  # (numerical integration over the two variances); "classic" matched it and is
  # far more stable (calls differ by < 0.1% in the means, < 2% in the SDs). inla_engine(inla.mode = ) overrides.
  # Gaussian only: for binomial and Poisson units classic was much slower
  # (binomial, 4000 units: 72 s against 2.6 s).
  if (family == "gaussian" && "inla.mode" %in% names(formals(INLA::inla))) inla_args$inla.mode <- "classic"
  # Unit error SD: half-normal(sd y), the prior of the domain SD and of jax_engine(),
  # instead of INLA's vague loggamma(1, 5e-5) on the precision
  if (family == "gaussian") {
    inla_args$control.family <- list(hyper = list(prec = .half_normal_prec(.prior_sd_scale(y_s))))
  }
  # inla_engine(...) settings override; control.* lists are merged
  inla_args <- utils::modifyList(inla_args, engine$inla_args)
  inla_args$control.fixed <- .scale_control_fixed(inla_args$control.fixed, sc, design)
  inla_args <- .scale_inla_args(inla_args, sc, "y")

  # 8. Fit INLA model
  fit <- tryCatch(
    do.call(INLA::inla, inla_args),
    error = function(e) {
      cli::cli_abort(c(
        "Fitting model with INLA failed.",
        "x" = e$message
      ))
    }
  )

  fit <- .unscale_inla_fit(fit, sc, design)

  # 9. Extract domain predictions
  pred_indices <- (n_sample + 1):nrow(combined_df)
  pred_summary <- fit$summary.fitted.values[pred_indices, , drop = FALSE]
  linear_pred_summary <- fit$summary.linear.predictor[pred_indices, , drop = FALSE]

  hb_pred <- pred_summary$mean
  hb_sd <- pred_summary$sd
  hb_lower <- pred_summary[["0.025quant"]]
  hb_upper <- pred_summary[["0.975quant"]]
  eta_mean <- linear_pred_summary$mean

  # Sample sizes and sample means per domain
  dom_factor <- factor(dom_s, levels = all_domains)
  samp_size <- as.integer(table(dom_factor))
  samp_mean_list <- tapply(y_s, dom_factor, mean, na.rm = TRUE)
  sample_mean_y <- as.numeric(samp_mean_list)

  # Finite population adjustment if popsize_var is present
  if (!is.null(popsize_var)) {
    pop_size <- as.numeric(Xpop_domain[[popsize_var]])
    f_d <- samp_size / pop_size
    f_d[is.na(f_d) | f_d < 0] <- 0
    f_d[f_d > 1] <- 1

    # Adjusted domain estimator: f_d * y_bar_s + (1 - f_d) * pred_mean
    # For domains with samp_size == 0, f_d == 0 so hb_adj = hb_pred
    hb_adj <- ifelse(samp_size > 0, f_d * sample_mean_y + (1 - f_d) * hb_pred, hb_pred)

    # Variance adjustment: Var(Ybar_d | y) = (1 - f_d)^2 Var(Ybar_{d,r} | y), and
    # for the Gaussian model Ybar_{d,r} = mu_{d,r} + ebar_{d,r} with
    # Var(ebar_{d,r}) = sigma_e^2 / (N_d - n_d).
    var_r <- hb_sd^2
    if (family == "gaussian") {
      obs_idx <- grep("Gaussian", names(fit$marginals.hyperpar))
      if (length(obs_idx) > 0) {
        s2e_post <- .post_mean_variance(
          fit, names(fit$marginals.hyperpar)[obs_idx[1]], fit$summary.hyperpar$mean[obs_idx[1]]
        )
        n_r <- pop_size - samp_size
        var_r <- var_r + ifelse(!is.na(n_r) & n_r > 0, s2e_post / n_r, 0)
      }
    }
    sd_adj <- ifelse(samp_size > 0, (1 - f_d) * sqrt(var_r), sqrt(var_r))
    # Ensure minimum standard deviation
    sd_adj[sd_adj < .Machine$double.eps] <- hb_sd[sd_adj < .Machine$double.eps]

    ci_lower_adj <- hb_adj - 1.96 * sd_adj
    ci_upper_adj <- hb_adj + 1.96 * sd_adj

    if (family == "binomial") {
      ci_lower_adj <- pmax(0, ci_lower_adj)
      ci_upper_adj <- pmin(1, ci_upper_adj)
    } else if (family == "poisson") {
      ci_lower_adj <- pmax(0, ci_lower_adj)
    }

    final_hb <- hb_adj
    final_sd <- sd_adj
    final_lower <- ci_lower_adj
    final_upper <- ci_upper_adj
  } else {
    pop_size <- rep(NA_real_, n_domains)
    final_hb <- hb_pred
    final_sd <- hb_sd
    final_lower <- hb_lower
    final_upper <- hb_upper
  }

  # 10. Extract random effects
  u_summary <- fit$summary.random$..dom_id..
  u_mean <- if (!is.null(u_summary)) u_summary$mean[1:n_domains] else rep(0, n_domains)

  # 11. Extract fixed coefficients
  fixed_sum <- fit$summary.fixed
  estcoef <- data.frame(
    beta = fixed_sum$mean,
    std.error = fixed_sum$sd,
    zvalue = fixed_sum$mean / fixed_sum$sd,
    pvalue = 2 * stats::pnorm(abs(fixed_sum$mean / fixed_sum$sd), lower.tail = FALSE),
    ci_lower = fixed_sum[["0.025quant"]],
    ci_upper = fixed_sum[["0.975quant"]],
    row.names = rownames(fixed_sum)
  )

  # 12. Hyperparameters
  hyp_sum <- fit$summary.hyperpar
  sigma2_u <- NA_real_
  sigma2_e <- NA_real_
  phi_val <- NA_real_

  if (!is.null(hyp_sum) && nrow(hyp_sum) > 0) {
    hyp_names <- rownames(hyp_sum)

    # Random effect variance
    re_idx <- grep("..dom_id..", hyp_names)
    if (length(re_idx) > 0) {
      prec_u <- hyp_sum$mean[re_idx[1]]
      sigma2_u <- .post_mean_variance(fit, hyp_names[re_idx[1]], prec_u)
    }

    # Observation / residual variance (Gaussian)
    if (family == "gaussian") {
      obs_idx <- grep("Gaussian", hyp_names)
      if (length(obs_idx) > 0) {
        prec_e <- hyp_sum$mean[obs_idx[1]]
        sigma2_e <- .post_mean_variance(fit, hyp_names[obs_idx[1]], prec_e)
      }
    }

    # Spatial mixing parameter (BYM2)
    phi_idx <- grep("Phi", hyp_names, ignore.case = TRUE)
    if (length(phi_idx) > 0) {
      phi_val <- hyp_sum$mean[phi_idx[1]]
    }
  }

  vardir_val <- .hb_unit_vardir(family, sigma2_e, samp_size, sample_mean_y)

  # 13. Build df_hb results table
  mse_val <- final_sd^2
  rse_val <- ifelse(abs(final_hb) < .Machine$double.eps, NA_real_, (final_sd / abs(final_hb)) * 100)

  df_hb <- data.frame(
    domain = all_domains,
    y = sample_mean_y,
    hb = final_hb,
    linear_pred = eta_mean,
    vardir = vardir_val,
    sd = final_sd,
    mse = mse_val,
    rse = rse_val,
    ci_lower = final_lower,
    ci_upper = final_upper,
    samp_size = samp_size,
    sample_mean = sample_mean_y,
    random_effect = u_mean,
    stringsAsFactors = FALSE
  )

  if (!is.null(popsize_var)) {
    df_hb$pop_size <- pop_size
    df_hb$estimated_total <- final_hb * pop_size
  }

  # Model goodness of fit
  goodness <- list(
    dic = fit$dic$dic,
    p_eff_dic = fit$dic$p.eff,
    waic = fit$waic$waic,
    p_eff_waic = fit$waic$p.eff,
    mlik = fit$mlik[1, 1]
  )

  model_label <- paste0(
    "HB-UNIT-", toupper(family),
    if (spatial != "none") paste0(" (", toupper(spatial), ")") else " (Non-spatial)"
  )

  result <- list(
    df_hb = df_hb,
    estcoef = estcoef,
    hyperpar = hyp_sum,
    random_effect_var = sigma2_u,
    residual_var = sigma2_e,
    phi = phi_val,
    goodness = goodness,
    family = family,
    spatial = spatial,
    unsampled_domains = unsampled_domains,
    model = model_label,
    method = paste0("INLA (", strategy, ")"),
    convergence = .inla_convergence(fit),
    inla_mode_status = fit$mode$mode.status,
    level = "unit",
    formula = formula,
    scaling = sc,
    fit = fit,
    engine = "inla",
    engine_spec = engine,
    call = match.call()
  )

  class(result) <- c("fastsae_hb_unit", "fastsae_hb", "fastsae")

  if (print_result) {
    print(result)
    if (length(unsampled_domains) > 0) {
      cli::cli_alert_info("{length(unsampled_domains)} domain(s) are unsampled (synthetic prediction applied).")
    }
  }

  return(invisible(result))
}

#' Design matrices of a unit-level model: sampled units and population means
#'
#' On the link scale the model is linear in the columns of the design matrix, so a domain
#' needs the mean of each column over its population units (Battese, Harter and Fuller,
#' 1988): the mean of log(x), not the log of the mean of x, and the share of each level of a
#' factor. They come from `popnmean_xpop`, from a unit-level `Xpop` (the columns averaged by
#' domain) or from a domain-level one: its columns with the names of the design columns, and
#' for other terms their value at the means, if that is the mean of the term (see
#' `.keeps_means()`).
#'
#' @param mf_s Model frame of the sampled units (rows of `unit_data`, without NA).
#' @param dom_id,pop_id Index of the domain of each row of `unit_data` and `Xpop`.
#' @return List of `sample` (units x columns) and `population` (domains x columns).
#' @noRd
.unit_design <- function(mf_s, unit_data, dom_id, Xpop, pop_id, n_domains, popnmean_xpop) {
  # the terms of the model frame keep the basis of poly(), scale(), ... of the sample
  terms_x <- stats::delete.response(attr(mf_s, "terms"))
  X_s <- stats::model.matrix(terms_x, mf_s)
  cols <- colnames(X_s)
  covariates <- intersect(all.vars(terms_x), names(unit_data))
  design_of <- function(data) {
    mf <- stats::model.frame(terms_x, data, na.action = stats::na.pass, xlev = stats::.getXlevels(terms_x, mf_s))
    stats::.checkMFClasses(attr(terms_x, "dataClasses"), mf)
    stats::model.matrix(terms_x, mf, contrasts.arg = attr(X_s, "contrasts"))
  }
  design_xpop <- function() {
    tryCatch(design_of(Xpop), error = function(e) {
      cli::cli_abort(c(
        "The auxiliary variables of {.arg formula} cannot be computed from {.arg Xpop}.",
        "x" = conditionMessage(e)
      ), call = NULL)
    })
  }

  if (!is.null(popnmean_xpop)) {
    X_p <- .popnmean_design(popnmean_xpop, cols, n_domains)
  } else if (nrow(Xpop) > n_domains) {
    absent <- setdiff(covariates, names(Xpop))
    if (length(absent) > 0) {
      cli::cli_abort("Covariate{?s} {.val {absent}} not found in {.arg Xpop}.", call = NULL)
    }
    X_p <- design_xpop()
    ok <- stats::complete.cases(X_p)
    X_p <- .domain_means(X_p[ok, , drop = FALSE], pop_id[ok], n_domains)
  } else {
    X_p <- matrix(1, n_domains, length(cols), dimnames = list(NULL, cols))
    given <- intersect(cols, names(Xpop)[vapply(Xpop, is.numeric, logical(1))])
    X_p[, given] <- as.matrix(Xpop[given])
    other <- setdiff(cols, c("(Intercept)", given))
    if (length(other) > 0) {
      # covariates of the terms of these columns that are not in Xpop
      term <- attr(terms_x, "term.labels")[attr(X_s, "assign")[match(other, cols)]]
      absent <- setdiff(covariates, names(Xpop))
      lacks <- vapply(term, function(l) any(all.vars(str2lang(l)) %in% absent), logical(1))
      no_mean <- other[lacks | !.keeps_means(design_of, X_s, unit_data, dom_id, covariates)[other]]
      if (length(no_mean) > 0) {
        cli::cli_abort(c(
          "{.arg Xpop} does not give the population means of {.val {no_mean}}.",
          "x" = "With one row per domain, a transformed covariate or an interaction needs the mean of its values (not its value at the mean), and a factor the share of each level.",
          "i" = "Add columns with these names to {.arg Xpop}, use a unit-level {.arg Xpop}, or set {.arg popnmean_xpop}."
        ), call = NULL)
      }
      Xpop[absent] <- unit_data[rep(1, n_domains), absent] # not used by these columns
      X_p[, other] <- design_xpop()[, other]
    }
  }
  list(sample = X_s, population = X_p)
}

#' Which design columns, computed at the domain means of the covariates, are domain means?
#'
#' True for terms that are linear in the covariates that vary within the domains: x,
#' I(x / 1000), log(z) and x:z with z constant in each domain, a factor for the region of
#' the domain. Checked on the sample, with the first value of a non-numeric covariate.
#' @return Logical vector named by the columns of `X_s`.
#' @noRd
.keeps_means <- function(design_of, X_s, unit_data, dom_id, covariates) {
  sampled <- sort(unique(dom_id))
  at_mean <- unit_data[match(sampled, dom_id), , drop = FALSE]
  for (v in covariates) {
    if (is.numeric(unit_data[[v]])) at_mean[[v]] <- as.numeric(tapply(unit_data[[v]], dom_id, mean))
  }
  X_m <- tryCatch(design_of(at_mean), error = function(e) NULL) # factor(x) at the mean of x
  if (is.null(X_m)) {
    return(stats::setNames(rep(FALSE, ncol(X_s)), colnames(X_s)))
  }
  gap <- abs(X_m - .domain_means(X_s, dom_id, max(dom_id))[sampled, , drop = FALSE])
  ok <- apply(gap, 2, max) <= 1e-8 * apply(abs(X_s), 2, max)
  ok & !is.na(ok) # x / z at 0 / 0
}

#' Population means given by the user as a design matrix with the columns `cols`
#'
#' Matched by name if all names are there, otherwise by position, with or without the
#' column of the intercept.
#' @noRd
.popnmean_design <- function(popnmean_xpop, cols, n_domains) {
  X_p <- as.matrix(popnmean_xpop)
  slopes <- setdiff(cols, "(Intercept)")
  if (all(slopes %in% colnames(X_p))) {
    X_p <- X_p[, slopes, drop = FALSE]
  }
  if (ncol(X_p) == length(slopes) && length(slopes) < length(cols)) {
    X_p <- cbind(1, X_p)
  }
  if (!is.numeric(X_p) || nrow(X_p) != n_domains || ncol(X_p) != length(cols)) {
    cli::cli_abort(c(
      "{.arg popnmean_xpop} must be numeric with one row per domain ({n_domains}) and the columns {.val {slopes}}.",
      "x" = "It has {nrow(X_p)} row{?s} and {ncol(as.matrix(popnmean_xpop))} column{?s}."
    ), call = NULL)
  }
  dimnames(X_p) <- list(NULL, cols)
  X_p
}

#' Means of the columns of `X` by domain, NA for domains without rows
#' @noRd
.domain_means <- function(X, id, n_domains) {
  n <- tabulate(id, n_domains)
  out <- matrix(NA_real_, n_domains, ncol(X), dimnames = list(NULL, colnames(X)))
  out[n > 0, ] <- rowsum(X, id) / n[n > 0]
  out
}

#' Population size of each domain, given on every row of `Xpop`
#'
#' The number of rows of a domain is not used: the frame may be a sample of the population.
#' @param pop_id Index of the domain of each row.
#' @noRd
.domain_sizes <- function(size, pop_id, domains) {
  sizes <- size[match(seq_along(domains), pop_id)]
  same <- size == sizes[pop_id] | (is.na(size) & is.na(sizes[pop_id]))
  differs <- domains[unique(pop_id[!same %in% TRUE])]
  if (length(differs) > 0) {
    cli::cli_abort(
      "The population size {.arg popsize_var} differs between the rows of a domain in {.arg Xpop}: {.val {utils::head(differs, 10)}}.",
      call = NULL
    )
  }
  as.numeric(sizes)
}

#' Logical columns `vars` of a data frame as 0/1
#' @noRd
.logical_to_numeric <- function(data, vars) {
  vars <- vars[vapply(vars, function(v) is.logical(data[[v]]), logical(1))]
  data[vars] <- lapply(data[vars], as.numeric)
  data
}

#' Stop on infinite design columns, such as log(0)
#' @noRd
.check_unit_finite <- function(X, arg) {
  bad <- colnames(X)[!is.finite(colSums(X))]
  if (length(bad) > 0) {
    cli::cli_abort("Infinite values of {.val {bad}} in {.arg {arg}}.", call = NULL)
  }
  invisible(TRUE)
}

#' Sampling variance of the domain sample means
#'
#' sigma2_e / n_d for the Gaussian model, the binomial and Poisson variances of
#' the sample mean otherwise; NA for unsampled domains.
#' @noRd
.hb_unit_vardir <- function(family, sigma2_e, samp_size, sample_mean_y) {
  if (!is.na(sigma2_e)) {
    ifelse(samp_size > 0, sigma2_e / samp_size, NA_real_)
  } else if (family == "binomial") {
    ifelse(samp_size > 0 & !is.na(sample_mean_y), (sample_mean_y * (1 - sample_mean_y)) / samp_size, NA_real_)
  } else if (family == "poisson") {
    ifelse(samp_size > 0 & !is.na(sample_mean_y), sample_mean_y / samp_size, NA_real_)
  } else {
    rep(NA_real_, length(samp_size))
  }
}

#' INLA starting values for the Gaussian nested error model
#'
#' REML estimates of the Battese-Harter-Fuller model (the compiled fit behind
#' eblup_bhf()) as log precisions, in INLA's hyperparameter order: the
#' Gaussian likelihood first, then the domain effect. NULL when REML fails or
#' sits on the boundary sigma_u^2 = 0, leaving INLA's default start.
#' @noRd
.hb_unit_reml_start <- function(X_s, y_s, unit_dom_id, n_domains) {
  fit <- tryCatch(
    .bhf_fit(X_s, y_s, unit_dom_id - 1L, n_domains, "REML"),
    error = function(e) NULL
  )
  if (is.null(fit)) {
    return(NULL)
  }
  s2 <- c(fit$sigma2_e, fit$sigma2_u)
  if (!all(is.finite(s2) & s2 > 0)) {
    return(NULL)
  }
  -log(s2)
}
