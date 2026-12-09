# ============================================================================
# Unified Spatial Choropleth Mapping Interface for fastsae (map_sae)
# ============================================================================

#' Unified Spatial Choropleth Mapping for Small Area Estimates
#'
#' @description
#' Choropleth maps of the estimates of one model fitted with \pkg{fastsae} (e.g.
#' \code{eblup_fh}, \code{eblup_sfh}, \code{eblup_stfh}, \code{eblup_bhf}, \code{hb_area}),
#' of the result of \code{\link{benchmark_sae}} (the benchmarked estimates and the RSE from
#' their MSE), or of a data frame of domain estimates:
#' \itemize{
#'   \item point estimates (\code{"estimate"}), relative standard errors (\code{"rse"}) and
#'     the reliability classes (\code{"reliability"}: green for reliable, amber for use with
#'     caution, red for unreliable; cut-offs from \code{thresholds}, see
#'     \code{\link{add_reliability_flags}});
#'   \item direct and model estimates side by side (\code{"comparison"}).
#' }
#' The domain identifier shared by the model and \code{sf_geom} is detected automatically,
#' or set with \code{key}.
#'
#' @param object A fitted \code{fastsae} model object, a \code{\link{benchmark_sae}} result,
#'   or a data frame containing domain estimates.
#' @param sf_geom Spatial polygon geometry of class \code{sf}. Optional if the model was
#'   fitted on data that already inherits from \code{sf}.
#' @param key Optional character string or named vector specifying the column(s) used to match
#'   model domain identifiers with the spatial geometry in \code{sf_geom}.
#'   \itemize{
#'     \item If \code{NULL} (default), automatically detects the matching key by evaluating
#'       common column names or the highest set intersection overlap between domain IDs and \code{sf_geom} columns.
#'     \item If a single string (e.g. \code{key = "kd_kab"}), specifies the column in \code{sf_geom}
#'       to match with model domain IDs.
#'     \item If a named string (e.g. \code{key = c("domain" = "kd_kab")}), explicitly pairs the model's
#'       domain column with the spatial column in \code{sf_geom}.
#'   }
#' @param type Character string specifying the visualization type:
#'   \itemize{
#'     \item \code{"estimate"}: Choropleth map of small area point estimates (HB or EBLUP).
#'     \item \code{"rse"}: Choropleth map of Relative Standard Errors / CV (\%).
#'     \item \code{"reliability"}: 3-color traffic light map of the reliability tiers
#'       (by default RSE \eqn{\le 25\%} reliable, 25--50\% use with caution, \eqn{> 50\%} unreliable).
#'     \item \code{"comparison"}: Side-by-side facet choropleth map of the direct and model estimates.
#'   }
#' @param indicator Optional alias for \code{type}. If supplied, overrides \code{type}.
#' @param palette Character string specifying a color palette. Default is automatically selected
#'   based on \code{type}: \code{"viridis"} for estimates, \code{"magma"} for RSE, official traffic-light
#'   colors for reliability.
#' @param thresholds Numeric vector of length 2 defining the RSE (\%) thresholds for reliability
#'   classification (see \code{\link{add_reliability_flags}}). Default is \code{c(25, 50)}, the
#'   BPS-Statistics Indonesia criteria.
#' @param facet_scales Character string passed to \code{ggplot2::facet_wrap(scales = ...)}. Default is \code{"fixed"}.
#' @param title Optional title for the plot. If \code{NULL}, a descriptive title is generated automatically.
#' @param subtitle Optional subtitle for the plot.
#' @param ... Additional arguments passed to \code{ggplot2} layers.
#'
#' @return A \code{ggplot} object containing the thematic choropleth map.
#'
#' @export
#' @examples
#' library(fastsae)
#' data(mys)
#'
#' # Create a synthetic spatial grid for demonstration
#' if (requireNamespace("sf", quietly = TRUE)) {
#'   grid_sf <- sf::st_make_grid(
#'     sf::st_polygon(list(matrix(c(0, 0, 6, 0, 6, 7, 0, 7, 0, 0), ncol = 2, byrow = TRUE))),
#'     cellsize = c(1, 1),
#'     what = "polygons"
#'   )[seq_len(nrow(mys))]
#'   mys_sf <- sf::st_sf(area = mys$area, geometry = grid_sf)
#'
#'   # 1. Fit Fay-Herriot model
#'   fit_fh <- eblup_fh(y ~ x1 + x2, vardir = "vardir", data = mys)
#'
#'   # 2. Single model point estimate map (auto-detected key)
#'   p1 <- map_sae(fit_fh, sf_geom = mys_sf)
#'
#'   # 3. Explicit key matching
#'   p2 <- map_sae(fit_fh, sf_geom = mys_sf, key = "area")
#'
#'   # 4. Reliability classification map (BPS criteria: RSE <= 25%, 25-50%, > 50%)
#'   p3 <- map_sae(fit_fh, sf_geom = mys_sf, type = "reliability")
#'
#'   # 5. Side-by-side comparison map: Direct Survey vs Model SAE
#'   p4 <- map_sae(fit_fh, sf_geom = mys_sf, type = "comparison")
#' }
map_sae <- function(object, ...) {
  UseMethod("map_sae")
}

#' @rdname map_sae
#' @export
map_sae.fastsae <- function(
  object,
  sf_geom = NULL,
  key = NULL,
  type = c("estimate", "rse", "reliability", "comparison"),
  indicator = NULL,
  palette = NULL,
  thresholds = c(25, 50),
  facet_scales = "fixed",
  title = NULL,
  subtitle = NULL,
  ...
) {
  if (!requireNamespace("sf", quietly = TRUE)) {
    cli::cli_abort("Package {.pkg sf} is required for spatial choropleth mapping.")
  }

  if ("model2" %in% names(list(...))) {
    cli::cli_abort(c(
      "{.fn map_sae} maps one model; {.arg model2} was removed in fastsae 1.0.0.",
      "i" = "Map each model separately, or compare them with {.code autoplot(list(m1, m2))}."
    ))
  }
  type_chosen <- if (!is.null(indicator)) indicator else match.arg(type)

  # Extract single model estimation data
  df_model <- .extract_model_data_for_map(object)

  # Check if sf_geom is embedded in object$data
  sf_obj <- sf_geom
  if (is.null(sf_obj)) {
    if (!is.null(object$data) && inherits(object$data, "sf")) {
      sf_obj <- object$data
    } else if (inherits(object$df_hb, "sf")) {
      sf_obj <- object$df_hb
    } else if (inherits(object$df_eblup, "sf")) {
      sf_obj <- object$df_eblup
    }
  }

  if (is.null(sf_obj)) {
    cli::cli_abort(c(
      "Spatial polygon geometry {.arg sf_geom} must be provided when model data is not an {.cls sf} object.",
      "i" = "Pass your spatial polygons via {.code map_sae(fit, sf_geom = your_sf_polygons)}."
    ))
  }

  # Perform smart key matching
  keys <- .match_spatial_keys(model_df = df_model, sf_geom = sf_obj, key = key, domain_col = "domain")
  matched_sf <- .merge_model_with_sf(df_model, sf_obj, keys)

  # Plot according to type
  .generate_sae_map(
    matched_sf = matched_sf,
    type = type_chosen,
    model_name = attr(df_model, "model_name") %||% "SAE Model",
    palette = palette,
    thresholds = thresholds,
    title = title,
    subtitle = subtitle,
    ...
  )
}

#' @rdname map_sae
#' @export
map_sae.default <- function(
  object,
  sf_geom = NULL,
  key = NULL,
  type = c("estimate", "rse", "reliability"),
  indicator = NULL,
  palette = NULL,
  thresholds = c(25, 50),
  title = NULL,
  subtitle = NULL,
  ...
) {
  if (!is.data.frame(object)) {
    cli::cli_abort("{.arg object} must be a {.cls fastsae} object or a data frame.")
  }

  type_chosen <- if (!is.null(indicator)) indicator else match.arg(type)

  # Check required columns
  df <- as.data.frame(object)
  if (inherits(object, "fastsae_benchmark")) {
    # the benchmarked estimates with their own MSE
    df$estimate <- df$benchmarked
    if (!is.null(df$rse_benchmarked)) df$rse <- df$rse_benchmarked
  }
  domain_candidates <- c("domain", "area", "id", "code", "kd_kab")
  found_dom <- intersect(domain_candidates, names(df))
  if (length(found_dom) == 0) {
    df$domain <- seq_len(nrow(df))
  } else {
    df$domain <- df[[found_dom[1]]]
  }

  est_candidates <- c("estimate", "hb", "eblup", "est", "y_hat", "pred")
  found_est <- intersect(est_candidates, names(df))
  if (length(found_est) == 0) {
    cli::cli_abort("Data frame must contain an estimate column (e.g. {.code hb}, {.code eblup}, or {.code estimate}).")
  }
  df$estimate <- df[[found_est[1]]]

  if (!"rse" %in% names(df)) {
    if ("mse" %in% names(df)) {
      df$rse <- (sqrt(df$mse) / abs(df$estimate)) * 100
    } else {
      df$rse <- rep(NA_real_, nrow(df))
    }
  }

  attr(df, "model_name") <- "Estimates"

  sf_obj <- sf_geom %||% (if (inherits(object, "sf")) object else NULL)
  if (is.null(sf_obj)) {
    cli::cli_abort("Please provide spatial polygons via {.arg sf_geom}.")
  }

  keys <- .match_spatial_keys(model_df = df, sf_geom = sf_obj, key = key, domain_col = "domain")
  matched_sf <- .merge_model_with_sf(df, sf_obj, keys)

  .generate_sae_map(
    matched_sf = matched_sf,
    type = type_chosen,
    model_name = "Estimates",
    palette = palette,
    thresholds = thresholds,
    title = title,
    subtitle = subtitle,
    ...
  )
}

# ------------------------------------------------------------------------------
# Internal Helpers for Map Processing
# ------------------------------------------------------------------------------

#' Internal extractor of standardized prediction data frame
#' @noRd
.extract_model_data_for_map <- function(object) {
  df_est <- .sae_table(object)
  if (is.null(df_est)) {
    cli::cli_abort("Model object does not contain estimation data ({.code df_hb} or {.code df_eblup}).")
  }

  dom_col <- intersect(c("domain", "area", "id"), names(df_est))[1]
  domain_vals <- df_est[[dom_col]] %||% seq_len(nrow(df_est))

  y_raw <- if ("y" %in% names(df_est)) df_est$y else NA_real_
  est_col <- .sae_est_col(df_est)
  y_hat <- df_est[[est_col]]
  if (anyDuplicated(as.character(domain_vals))) {
    cli::cli_abort(c(
      "{.fn map_sae} needs one row per domain, but the estimates repeat domains (panel or sub-area data).",
      "i" = "Map one period or level at a time, e.g. {.code map_sae(fit$df_eblup[fit$df_eblup$time == 2024, ], sf_geom = ...)}."
    ))
  }
  mse_val <- df_est$mse %||% (if (!is.null(df_est$sd)) df_est$sd^2 else NA_real_)

  rse_val <- df_est$rse
  if (is.null(rse_val) && !all(is.na(mse_val))) {
    rse_val <- (sqrt(mse_val) / abs(y_hat)) * 100
  }

  res <- data.frame(
    domain = as.character(domain_vals),
    direct = as.numeric(y_raw),
    estimate = as.numeric(y_hat),
    mse = as.numeric(mse_val),
    rse = as.numeric(rse_val),
    stringsAsFactors = FALSE
  )


  model_label <- switch(object$model %||% "SAE",
    "FH" = "Fay-Herriot EBLUP",
    "Log-FH" = "Log Fay-Herriot EBLUP",
    "SFH" = "Spatial FH EBLUP",
    "ST" = "Spatio-Temporal FH EBLUP",
    "S" = "Spatio-Temporal FH EBLUP",
    "BHF" = "Battese-Harter-Fuller EBLUP",
    "TWOFOLD" = "Two-fold FH EBLUP",
    object$model %||% "SAE Model"
  )
  attr(res, "model_name") <- model_label

  return(res)
}

#' Smart Key Matching between model data and spatial geometry
#' @noRd
.match_spatial_keys <- function(model_df, sf_geom, key = NULL, domain_col = "domain") {
  sf_cols <- setdiff(names(sf_geom), attr(sf_geom, "sf_column"))
  model_doms <- as.character(model_df[[domain_col]])

  matched_sf_col <- NULL
  matched_model_col <- domain_col

  if (!is.null(key)) {
    if (is.character(key) && length(key) == 1 && is.null(names(key))) {
      # Single string specifies column in sf_geom
      if (!key %in% names(sf_geom)) {
        cli::cli_abort("Specified key column {.val {key}} was not found in {.arg sf_geom}.")
      }
      matched_sf_col <- key
    } else if (is.character(key) && !is.null(names(key))) {
      # Named key c(model_col = sf_col)
      m_col <- names(key)[1]
      s_col <- unname(key)[1]
      if (!m_col %in% names(model_df)) {
        cli::cli_abort("Model domain column {.val {m_col}} was not found in model results.")
      }
      if (!s_col %in% names(sf_geom)) {
        cli::cli_abort("Spatial key column {.val {s_col}} was not found in {.arg sf_geom}.")
      }
      matched_model_col <- m_col
      matched_sf_col <- s_col
    }
  }

  # Automatic key detection if not provided
  if (is.null(matched_sf_col)) {
    # 1. Exact name match
    if (domain_col %in% sf_cols) {
      matched_sf_col <- domain_col
    } else {
      # 2. Check candidate standard names
      cand_names <- c("domain", "area", "id", "code", "kd_kab", "kode", "kabupaten", "provinsi", "district", "region")
      found_cand <- intersect(cand_names, tolower(sf_cols))
      if (length(found_cand) > 0) {
        idx <- which(tolower(sf_cols) == found_cand[1])
        matched_sf_col <- sf_cols[idx[1]]
      }

      # 3. Best overlap matching (set intersection)
      best_overlap <- 0
      best_col <- NULL
      for (col in sf_cols) {
        col_vals <- as.character(sf_geom[[col]])
        common <- length(intersect(model_doms, col_vals))
        if (common > best_overlap) {
          best_overlap <- common
          best_col <- col
        }
      }

      # If best overlap matches at least 40% of domains, adopt it
      if (best_overlap >= (0.4 * length(model_doms))) {
        matched_sf_col <- best_col
      }
    }
  }

  if (is.null(matched_sf_col)) {
    cli::cli_abort(c(
      "Could not automatically match model domain IDs with any column in {.arg sf_geom}.",
      "i" = "Please specify the matching key explicitly via {.code key = 'column_name_in_sf'}."
    ))
  }

  list(model_col = matched_model_col, sf_col = matched_sf_col)
}

#' Merge model results with sf geometry
#' @noRd
.merge_model_with_sf <- function(model_df, sf_geom, keys) {
  m_col <- keys$model_col
  s_col <- keys$sf_col

  sf_work <- sf_geom
  sf_work$..merge_key.. <- as.character(sf_work[[s_col]])
  model_df$..merge_key.. <- as.character(model_df[[m_col]])

  # Merge
  merged <- merge(sf_work, model_df, by = "..merge_key..", all.x = TRUE)
  merged$..merge_key.. <- NULL
  return(merged)
}

#' Plotting engine for map_sae
#' @noRd
.generate_sae_map <- function(
  matched_sf,
  type,
  model_name = "SAE Model",
  palette = NULL,
  thresholds = c(25, 50),
  title = NULL,
  subtitle = NULL,
  ...
) {
  if (type == "estimate") {
    matched_sf$plot_val <- matched_sf$estimate
    pal <- palette %||% "viridis"

    p <- ggplot2::ggplot(matched_sf) +
      ggplot2::geom_sf(ggplot2::aes(fill = .data$plot_val), color = "gray30", linewidth = 0.2) +
      ggplot2::scale_fill_viridis_c(option = pal, name = "Estimate", na.value = "gray90") +
      ggplot2::theme_minimal(base_size = 11) +
      ggplot2::labs(
        title = title %||% paste("Small Area Estimates (", model_name, ")", sep = ""),
        subtitle = subtitle %||% "Model-based predictions across domains"
      ) +
      ggplot2::theme(axis.text = ggplot2::element_blank(), axis.ticks = ggplot2::element_blank())
  } else if (type == "rse") {
    matched_sf$plot_val <- matched_sf$rse
    pal <- palette %||% "magma"

    p <- ggplot2::ggplot(matched_sf) +
      ggplot2::geom_sf(ggplot2::aes(fill = .data$plot_val), color = "gray30", linewidth = 0.2) +
      ggplot2::scale_fill_viridis_c(option = pal, direction = -1, name = "RSE (%)", na.value = "gray90") +
      ggplot2::theme_minimal(base_size = 11) +
      ggplot2::labs(
        title = title %||% paste("Relative Standard Error (%) \u2014", model_name),
        subtitle = subtitle %||% "Sampling error and precision distribution across domains"
      ) +
      ggplot2::theme(axis.text = ggplot2::element_blank(), axis.ticks = ggplot2::element_blank())
  } else if (type == "reliability") {
    # 3-color traffic light scale (BPS / Eurostat guidelines)
    matched_sf$reliability <- .reliability_tier(matched_sf$rse, thresholds)
    colors_traffic <- stats::setNames(c("#198754", "#ffc107", "#dc3545"), levels(matched_sf$reliability))

    p <- ggplot2::ggplot(matched_sf) +
      ggplot2::geom_sf(ggplot2::aes(fill = .data$reliability), color = "gray30", linewidth = 0.2) +
      ggplot2::scale_fill_manual(values = colors_traffic, na.value = "gray90", name = "Status") +
      ggplot2::theme_minimal(base_size = 11) +
      ggplot2::labs(
        title = title %||% paste("Statistical Reliability Classification \u2014", model_name),
        subtitle = subtitle %||% "Evaluation against official statistical publication thresholds"
      ) +
      ggplot2::theme(axis.text = ggplot2::element_blank(), axis.ticks = ggplot2::element_blank())
  } else if (type == "comparison") {
    # Faceted: Direct Survey vs Model SAE
    if (all(is.na(matched_sf$direct))) {
      cli::cli_warn("Direct estimates are not available in model object; displaying model estimate map instead.")
      return(.generate_sae_map(matched_sf, type = "estimate", model_name = model_name, palette = palette, title = title, subtitle = subtitle))
    }

    long_data <- rbind(
      .geom_frame(matched_sf, Source = "Direct Survey", Value = matched_sf$direct),
      .geom_frame(matched_sf, Source = paste("SAE (", model_name, ")", sep = ""), Value = matched_sf$estimate)
    )
    long_sf <- long_data

    p <- ggplot2::ggplot(long_sf) +
      ggplot2::geom_sf(ggplot2::aes(fill = .data$Value), color = "gray30", linewidth = 0.2) +
      ggplot2::facet_wrap(~Source) +
      ggplot2::scale_fill_viridis_c(option = palette %||% "viridis", name = "Estimate", na.value = "gray90") +
      ggplot2::theme_minimal(base_size = 11) +
      ggplot2::labs(
        title = title %||% "Direct Survey vs Small Area Estimation",
        subtitle = subtitle %||% "Side-by-side geographical comparison of domain values"
      ) +
      ggplot2::theme(axis.text = ggplot2::element_blank(), axis.ticks = ggplot2::element_blank())
  } else {
    cli::cli_abort("Unknown map type: {.val {type}}.")
  }

  return(p)
}

#' Long-format sf rows of the matched geometry (whatever the name of its
#' geometry column) with extra columns
#' @noRd
.geom_frame <- function(matched_sf, ...) {
  sf::st_sf(domain = matched_sf$domain, ..., geometry = sf::st_geometry(matched_sf))
}
