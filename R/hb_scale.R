# ============================================================================
# scale = TRUE of the HB models: results that do not depend on the units
# ============================================================================

#' Scales of the response and of the design columns
#'
#' With `scale = TRUE` the HB models are those of y / sd(y) (Gaussian family) with the
#' prior N(0, 1000) on the coefficients of x / sd(x), i.e. N(0, 1000 (sd(y) / sd(x))^2)
#' on the coefficients in the unit of the data. Two things depended on the units before:
#' * INLA starts every log precision at 4 (an SD of 0.14), whatever the response. For
#'   incomes in rupiah the mode search did not find the area variance: it returned
#'   sigma_u^2 near 0 without a warning, and 95% intervals that covered no true mean.
#' * N(0, 1000) on the raw coefficients, INLA's default, shrinks the coefficient of a
#'   covariate with a small SD (a proportion) or of a response in large units to 0.
#'
#' The SDs are those of the sampled rows. Columns with two values (dummies) are divided by
#' their range, so 0/1 dummies keep their coefficients (the binary inputs of Gelman et al.,
#' 2008, also differ by 1). The columns of the design are scaled, not the inputs as in
#' Gelman et al.: this covers transformations, factors and interactions.
#'
#' @param y,X Response and design matrix, one row per observation.
#' @return `y` (1 for the other families, whose response has no unit to remove) and `x`,
#'   named by the columns of `X` without the intercept. All 1 with `scale = FALSE`.
#' @noRd
.hb_scaling <- function(scale, y, X, family) {
  cols <- setdiff(colnames(X), "(Intercept)")
  s_x <- stats::setNames(rep(1, length(cols)), cols)
  if (!scale) {
    return(list(y = 1, x = s_x))
  }
  obs <- !is.na(y)
  s_x[] <- vapply(cols, function(v) {
    x <- X[obs, v]
    s <- if (length(unique(x)) == 2) diff(range(x)) else stats::sd(x)
    if (is.finite(s) && s > 0) s else 1
  }, numeric(1))
  list(y = if (family == "gaussian") .prior_sd_scale(y) else 1, x = s_x)
}

#' Scales of all columns of a design matrix, for the NumPyro backend
#'
#' NULL with `scale = FALSE`: the backend then leaves the design as it is.
#' @noRd
.jax_x_scale <- function(scale, sc, X) {
  if (!scale) {
    return(NULL)
  }
  out <- unname(sc$x[colnames(X)])
  out[is.na(out)] <- 1
  out
}

#' Prior of a precision for the response divided by `s_y`
#'
#' The precision of y / s is s^2 times that of y, so theta = log(precision) moves by
#' 2 log(s): the prior of the user (or the default one) is on the unit of the data, and
#' this is the same prior for the scaled model. `prior` is a list in INLA syntax.
#' @noRd
.scale_prec_prior <- function(prior, s_y, arg) {
  if (is.null(prior) || s_y == 1) {
    return(prior)
  }
  shift <- 2 * log(s_y)
  if (isTRUE(prior$fixed)) {
    prior$initial <- (prior$initial %||% 4) + shift # 4: INLA's default
    return(prior)
  }
  name <- if (is.character(prior$prior) && length(prior$prior) == 1) prior$prior else ""
  p <- prior$param
  if (grepl("^expression:", name)) {
    prior$prior <- gsub("\\btheta\\b", paste0("(theta - (", format(shift, digits = 15), "))"), name, perl = TRUE)
  } else if (grepl("^table:", name)) {
    v <- scan(text = sub("^table:", "", name), quiet = TRUE)
    k <- length(v) / 2
    prior$prior <- paste("table:", paste(format(c(v[seq_len(k)] + shift, v[k + seq_len(k)]), digits = 15, trim = TRUE), collapse = " "))
  } else if (name %in% c("loggamma", "pc.prec", "gaussian", "normal", "laplace", "logtnormal", "logtgaussian") && length(p) == 2) {
    prior$param <- switch(name,
      loggamma = c(p[1], p[2] / s_y^2),
      pc.prec = c(p[1] / s_y, p[2]),
      logtnormal = ,
      logtgaussian = c(p[1] / s_y, p[2] * s_y^2), # of the SD
      c(p[1] + shift, p[2]) # gaussian, normal, laplace: of theta
    )
  } else if (!name %in% c("flat", "logflat", "logiflat")) {
    cli::cli_abort(c(
      "The prior of {.arg {arg}} cannot be converted to the scale on which the model is fitted.",
      "x" = "{.code scale = TRUE} divides the response by its standard deviation and needs a complete prior ({.field prior} and {.field param}) of a type it can convert.",
      "i" = "Use {.val loggamma}, {.val pc.prec}, {.val gaussian}, {.val logtnormal}, {.val flat}, an {.val expression:} or {.val table:} prior, or set {.code scale = FALSE}."
    ))
  }
  if (!is.null(prior$initial)) prior$initial <- prior$initial + shift
  prior
}

#' The fixed effects of an INLA formula, as scaled design columns
#'
#' With `scale = TRUE` the formula has the columns of the design matrix divided by their
#' scales, under the names ..x1.., ..x2.., instead of the terms of the user. Changing only
#' the prior of the coefficients was not enough: with SD(x) of 1e4 and more, INLA's mode
#' search left the means of binomial, Poisson, beta and gamma models up to 0.16 posterior SD
#' from those with SD(x) = 1.
#' @param skip Columns that enter through another term (covariates with measurement error).
#' @param always Also with `scale = FALSE`, where the columns keep their names if INLA can use
#'   them in a formula (a `lincomb` of the user refers to them).
#' @return NULL with `scale = FALSE` (unless `always`), otherwise `data` (a list of columns)
#'   and `cols`, their names in the formula, named by the columns of `X`.
#' @noRd
.inla_design <- function(scale, X, sc, skip = NULL, always = FALSE) {
  if (!scale && !always) {
    return(NULL)
  }
  cols <- setdiff(names(sc$x), skip)
  name <- stats::setNames(sprintf("..x%d..", seq_along(cols)), cols)
  if (!scale) {
    keep <- cols == make.names(cols) & cols != "y" # y: the response
    name[keep] <- cols[keep]
  }
  list(data = stats::setNames(lapply(cols, function(v) unname(X[, v]) / sc$x[[v]]), name), cols = name)
}

#' Right-hand side of the fixed effects, with or without the intercept as in `formula`
#' @noRd
.inla_fixed_str <- function(formula, labels) {
  paste(c(attr(stats::terms(formula), "intercept"), labels), collapse = " + ")
}

#' INLA's control.fixed for the scaled model
#'
#' Priors given by the user are on the coefficients in the unit of the data: the coefficient
#' of x / s_x for y / s_y is b s_x / s_y. The others get mean 0 and the precision `prec` on
#' that scale. A covariate with measurement error keeps its unit in its own term
#' (.me_inla_terms()), so its prior is that of b / s_y. The intercept keeps INLA's flat prior
#' unless given.
#' @noRd
.scale_control_fixed <- function(control_fixed, sc, design, prec = 0.001) {
  if (is.null(design)) {
    return(control_fixed)
  }
  cf <- as.list(control_fixed)
  own <- function(x, v) if (is.list(x)) x[[v]] %||% x[["default"]] else x
  cf_mean <- cf$mean
  cf_prec <- cf$prec
  cf$mean <- list(default = 0)
  cf$prec <- list(default = prec)
  for (v in names(sc$x)) {
    s <- sc$x[[v]]
    m <- (own(cf_mean, v) %||% 0) * s / sc$y
    q <- own(cf_prec, v)
    q <- if (is.null(q)) prec else q * (sc$y / s)^2
    if (v %in% names(design$cols)) {
      cf$mean[[design$cols[[v]]]] <- m
      cf$prec[[design$cols[[v]]]] <- q
    } else {
      cf$mean[[v]] <- m / s
      cf$prec[[v]] <- q * s^2
    }
  }
  if (!is.null(cf$mean.intercept)) cf$mean.intercept <- cf$mean.intercept / sc$y
  if (!is.null(cf$prec.intercept)) cf$prec.intercept <- cf$prec.intercept * sc$y^2
  cf
}

#' INLA arguments of the user that refer to the unscaled model
#' @noRd
.check_scaled_inla_args <- function(user_args, sc, design) {
  bad <- intersect(names(user_args), c("lincomb", "selection", if (sc$y != 1) "control.mode"))
  if (!is.null(design) && length(bad) > 0) {
    cli::cli_abort(c(
      "{.arg {bad}} of {.fn inla_engine} cannot be used with {.code scale = TRUE}.",
      "x" = "INLA then fits the model of the scaled response and covariates, under other names.",
      "i" = "Set {.code scale = FALSE} to fit the model in the units of the data."
    ))
  }
}

#' Arguments of INLA::inla() for the response divided by its scale
#'
#' `inla_args` hold the model in the unit of the data; this divides the response (column
#' `response` of the data) and an offset by s_y, and converts the prior or the fixed value
#' of the Gaussian precision. With known sampling variances `scale` = 1 / vardir stays and
#' the fixed precision factor 1 becomes s_y^2.
#' @noRd
.scale_inla_args <- function(inla_args, sc, response) {
  if (sc$y == 1) {
    return(inla_args)
  }
  inla_args$data[[response]] <- inla_args$data[[response]] / sc$y
  if (!is.null(inla_args$offset)) inla_args$offset <- inla_args$offset / sc$y
  hyper <- inla_args$control.family$hyper
  for (nm in intersect(names(hyper), c("prec", "theta", "theta1"))) {
    inla_args$control.family$hyper[[nm]] <- .scale_prec_prior(hyper[[nm]], sc$y, "control.family")
  }
  inla_args
}

#' An INLA fit of the scaled response in the unit of the data
#'
#' Converts the summaries and marginals of the fixed and random effects, predictors, linear
#' combinations and hyperparameters, and the criteria (the density of y is that of y / s
#' divided by s), and names the fixed effects after the columns of the design. `misc` (the
#' configurations that INLA::inla.posterior.sample() draws from), `mode`, `model.matrix` and
#' `.args` stay those of the scaled model.
#' @noRd
.unscale_inla_fit <- function(fit, sc, design) {
  if (is.null(design)) {
    return(fit)
  }
  s_y <- sc$y
  tab <- function(d, f, shift = 0, rows = TRUE) {
    if (is.null(d) || nrow(d) == 0) {
      return(d)
    }
    loc <- setdiff(names(d), c("ID", "sd", "kld"))
    d[rows, loc] <- d[rows, loc] * f + shift
    if ("sd" %in% names(d)) d[rows, "sd"] <- d[rows, "sd"] * f
    d
  }
  marg <- function(m, f, shift = 0) {
    if (is.null(m) || length(m) == 0) {
      return(m)
    }
    m[, 1] <- m[, 1] * f + shift
    m[, 2] <- m[, 2] / f
    m
  }

  if (NROW(fit$summary.fixed) > 0) {
    v <- match(rownames(fit$summary.fixed), design$cols)
    f <- ifelse(is.na(v), s_y, s_y / sc$x[names(design$cols)[v]])
    name <- ifelse(is.na(v), rownames(fit$summary.fixed), names(design$cols)[v])
    fit$summary.fixed <- tab(fit$summary.fixed, unname(f))
    rownames(fit$summary.fixed) <- name
    if (length(fit$marginals.fixed) == length(f)) {
      fit$marginals.fixed[] <- Map(marg, fit$marginals.fixed, f)
      names(fit$marginals.fixed) <- name
    }
    if (length(fit$names.fixed) == length(name)) fit$names.fixed <- name
  }
  if (s_y == 1) {
    return(fit)
  }

  for (nm in c("lincomb", "lincomb.derived", "linear.predictor", "fitted.values")) {
    s <- paste0("summary.", nm)
    m <- paste0("marginals.", nm)
    if (!is.null(fit[[s]])) fit[[s]] <- tab(fit[[s]], s_y)
    if (length(fit[[m]]) > 0) fit[[m]][] <- lapply(fit[[m]], marg, f = s_y)
  }
  for (k in seq_along(fit$summary.random)) {
    d <- fit$summary.random[[k]]
    # the second half of a BYM2 term (of each group) is its unit-variance spatial part
    unit <- if (isTRUE(grepl("BYM2", fit$model.random[k]))) d$ID <= max(d$ID) / 2 else rep(TRUE, nrow(d))
    fit$summary.random[[k]] <- tab(d, s_y, rows = unit)
    m <- fit$marginals.random[[k]]
    if (length(m) == length(unit)) m[unit] <- lapply(m[unit], marg, f = s_y)
    if (!is.null(m)) fit$marginals.random[[k]] <- m
  }

  # hyperparameters: precisions, and the coefficients of covariates with measurement error
  hyper <- function(name, pattern, f, shift = 0) {
    s <- paste0(name, "summary.hyperpar")
    m <- paste0(name, "marginals.hyperpar")
    if (!is.null(fit[[s]])) {
      fit[[s]] <<- tab(fit[[s]], f, shift, rows = grep(pattern, rownames(fit[[s]])))
    }
    for (i in grep(pattern, names(fit[[m]]))) fit[[m]][[i]] <<- marg(fit[[m]][[i]], f, shift)
  }
  hyper("", "^Precision for", 1 / s_y^2)
  hyper("internal.", "^Log precision for", 1, -2 * log(s_y))
  for (name in c("", "internal.")) hyper(name, "^MEC beta", s_y)

  n <- sum(!is.na(fit$.args$data[[all.vars(fit$.args$formula)[1]]]))
  dev <- 2 * log(s_y)
  if (!is.null(fit$mlik)) fit$mlik[] <- fit$mlik - n * log(s_y)
  for (nm in intersect(c("dic", "mean.deviance", "deviance.mean", "family.dic"), names(fit$dic))) {
    fit$dic[[nm]] <- fit$dic[[nm]] + n * dev
  }
  if (!is.null(fit$dic$local.dic)) fit$dic$local.dic <- fit$dic$local.dic + dev
  if (!is.null(fit$waic$waic)) fit$waic$waic <- fit$waic$waic + n * dev
  if (!is.null(fit$waic$local.waic)) fit$waic$local.waic <- fit$waic$local.waic + dev
  if (!is.null(fit$cpo$cpo)) fit$cpo$cpo <- fit$cpo$cpo / s_y
  fit
}

#' Draws of the linear predictor of the first `n` rows, in the unit of the data
#'
#' `smp` comes from INLA::inla.posterior.sample(), which draws from the scaled model.
#' @noRd
.inla_eta <- function(smp, n, s_y = 1) {
  rows <- grep("^Predictor:", rownames(smp[[1]]$latent))[seq_len(n)]
  s_y * vapply(smp, function(s) s$latent[rows, 1], numeric(n))
}
