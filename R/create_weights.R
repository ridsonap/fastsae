#' Create Spatial Proximity and Weights Matrix
#'
#' @description
#' Constructs spatial proximity, contiguity, and weight matrices (\eqn{\mathbf{W}})
#' from spatial data (\code{sf} polygon or point objects, coordinate matrices, or neighbor lists).
#' Supports Queen and Rook contiguity, \eqn{k}-nearest neighbors (\eqn{k}-NN) and
#' distance bands, with automatic fallback handling for isolated islands and disconnected
#' domains. The two styles are the inputs of the spatial models: row-standardised weights
#' for the SAR models (\code{\link{eblup_sfh}}, \code{\link{eblup_stfh}},
#' \code{hb_area(spatial = "sar")}) and the binary neighbourhood graph of the CAR models of
#' \code{\link{hb_area}} (\code{"besag"}, \code{"bym2"}, \code{"leroux"}), which use only
#' the pattern \code{W > 0}.
#'
#' @param data An \code{sf} polygon or point object, a numeric matrix or data frame of
#'   2D coordinates (with columns \code{x}/\code{y} or \code{lon}/\code{lat}), or an
#'   \code{spdep} \code{nb} or \code{listw} object.
#' @param method Character string specifying the spatial weight method:
#'   \itemize{
#'     \item \code{"queen"}: Queen contiguity (sharing at least one vertex or boundary edge).
#'     \item \code{"rook"}: Rook contiguity (sharing a common linear boundary edge).
#'     \item For \code{sf} polygons, both are computed by \code{spdep::poly2nb()} (boundary
#'       points within its snapping distance), so that boundaries that overlap slightly, as
#'       digitised boundaries often do, still count. Without \pkg{spdep}, queen contiguity uses
#'       \code{sf::st_intersects()} and rook contiguity a shared line in \code{sf::st_relate()}.
#'     \item \code{"knn"}: \eqn{k}-nearest neighbors based on centroid/point distances.
#'     \item \code{"distance"}: Distance band where domains within \code{d_max} are neighbors.
#'   }
#' @param style Character string specifying the normalization style:
#'   \itemize{
#'     \item \code{"W"}: Row-standardized (row sums equal 1), as the SAR models expect.
#'     \item \code{"B"}: Binary adjacency (0/1 values), the graph of the CAR models.
#'   }
#' @param k Integer. Number of nearest neighbors when \code{method = "knn"} (default is 4).
#' @param d_max Numeric. Distance threshold when \code{method = "distance"}, in the units of
#'   the coordinates (kilometres for longitude/latitude, see \code{longlat}). If \code{NULL},
#'   it is automatically set to the minimum distance ensuring no disconnected domains.
#' @param longlat Logical or \code{NULL}. For coordinates given as a matrix or data frame:
#'   \code{TRUE} reads the two columns as longitude and latitude in degrees and uses
#'   great-circle distances in kilometres (as \code{spdep::knearneigh(longlat = TRUE)});
#'   \code{FALSE} uses planar Euclidean distances. \code{NULL} (default) is \code{TRUE} when
#'   the columns are named \code{lon}/\code{long}/\code{longitude} and
#'   \code{lat}/\code{latitude}, whatever their order. For \code{sf} input the distances
#'   follow its coordinate reference system (great-circle for geographic coordinates).
#' @param island_fallback Logical. If \code{TRUE} (default), disconnected domains or islands
#'   with zero contiguous neighbors are automatically connected to their nearest neighbor(s)
#'   based on centroid distance.
#' @param k_fallback Integer. Number of nearest neighbors to connect for isolated islands
#'   when \code{island_fallback = TRUE} (default is 1).
#' @param domain Optional vector, column name, or one-sided formula referencing domain IDs.
#'   If provided, used as row and column names for the resulting matrix.
#'
#' @return A square numeric matrix of class \code{c("fastsae_weights", "matrix")} of dimension
#'   \eqn{m \times m}. Attributes include \code{method}, \code{style}, \code{n_domains},
#'   \code{n_islands}, and \code{call}.
#'
#' @details
#' When working with real administrative boundaries (such as Indonesian provinces, regencies,
#' or municipalities), island regencies (e.g. Kepulauan Seribu, Natuna, Sabang, Mentawai,
#' Sangihe) lack contiguous land borders. If \code{island_fallback = TRUE}, \code{create_weights}
#' detects these zero-neighbor domains and connects each to its closest \code{k_fallback}
#' neighbor(s) based on centroid distances, ensuring a connected spatial graph without
#' computational singularities.
#'
#' @examples
#' if (requireNamespace("sf", quietly = TRUE) && requireNamespace("spdep", quietly = TRUE)) {
#'   # North Carolina counties, an sf polygon data set shipped with 'sf'
#'   nc <- sf::st_read(system.file("shape/nc.shp", package = "sf"), quiet = TRUE)
#'   W_queen <- create_weights(nc, method = "queen", style = "W")
#'   W_knn <- create_weights(nc, method = "knn", k = 5, style = "W")
#'   W_bin <- create_weights(nc, method = "queen", style = "B")
#'   W_queen
#' }
#'
#' # Create spatial weights from 2D coordinates
#' coords <- matrix(runif(40), ncol = 2)
#' W_coord <- create_weights(coords, method = "knn", k = 3, style = "W")
#' dim(W_coord)
#'
#' @export
create_weights <- function(
  data,
  method = c("queen", "rook", "knn", "distance"),
  style = c("W", "B"),
  k = 4,
  d_max = NULL,
  longlat = NULL,
  island_fallback = TRUE,
  k_fallback = 1,
  domain = NULL
) {
  call <- match.call()
  method <- match.arg(method)
  style <- match.arg(style)

  # 1. Determine domain names if provided
  dom_names <- NULL
  if (!is.null(domain)) {
    if (is.character(domain) && length(domain) == 1 && is.data.frame(data) && domain %in% names(data)) {
      dom_names <- as.character(data[[domain]])
    } else if (inherits(domain, "formula")) {
      dom_names <- as.character(stats::model.frame(domain, data = as.data.frame(data))[[1]])
    } else {
      n_exp <- if (inherits(data, "nb")) {
        length(data)
      } else if (inherits(data, "listw")) {
        length(data$neighbours)
      } else {
        nrow(data)
      }
      if (length(domain) == n_exp) {
        dom_names <- as.character(domain)
      } else {
        cli::cli_abort("Length of {.arg domain} ({length(domain)}) must match number of domains ({n_exp}).")
      }
    }
  }

  n <- 0
  adj_list <- NULL
  # Points used for distances: an sfc of centroids/points or an n x 2 coordinate
  # matrix. Distances are computed in row blocks (.dist_rows), never as a full
  # n x n matrix.
  dist_src <- NULL

  # 2. Extract spatial adjacency or coordinates based on data type
  if (inherits(data, "sf")) {
    if (!requireNamespace("sf", quietly = TRUE)) {
      cli::cli_abort("Package {.pkg sf} is required to process {.cls sf} objects.")
    }

    n <- nrow(data)
    geom_types <- unique(as.character(sf::st_geometry_type(data)))
    is_polygon <- any(geom_types %in% c("POLYGON", "MULTIPOLYGON"))

    if (method %in% c("queen", "rook")) {
      if (!is_polygon) {
        cli::cli_abort("Method {.val {method}} requires polygon geometry, but got {.val {geom_types}}.")
      }

      # Contiguity as spdep::poly2nb(): polygons are neighbours when their boundaries
      # share a point (queen) or two points (rook) within its snapping distance. Unlike
      # sf::st_touches(), this also holds for digitised boundaries that overlap slightly.
      if (requireNamespace("spdep", quietly = TRUE)) {
        # isolated domains are reported below; the CAR models of hb_area() handle
        # disconnected sub-graphs themselves
        nb <- suppressWarnings(spdep::poly2nb(data, queen = method == "queen"))
        adj_list <- lapply(seq_len(n), function(i) {
          nbrs <- nb[[i]]
          if (length(nbrs) == 1 && nbrs[1] == 0) integer(0) else setdiff(as.integer(nbrs), i)
        })
      } else {
        # Queen: any common point, including overlaps; rook: a shared line (DE-9IM)
        rel_mat <- if (method == "queen") {
          sf::st_intersects(data, data, sparse = TRUE)
        } else {
          sf::st_relate(data, data, pattern = "F***1****", sparse = TRUE)
        }
        adj_list <- lapply(seq_len(n), function(i) setdiff(as.integer(rel_mat[[i]]), i))
      }
      # Centroids are evaluated lazily, only if the island fallback is needed
    } else {
      # Distance-based methods (knn, distance) for sf
      suppressWarnings({
        dist_src <- if (is_polygon) sf::st_centroid(sf::st_geometry(data)) else sf::st_geometry(data)
      })
    }
  } else if (inherits(data, "listw")) {
    if (requireNamespace("spdep", quietly = TRUE)) {
      W_mat <- spdep::listw2mat(data)
      n <- nrow(W_mat)
      adj_list <- lapply(seq_len(n), function(i) which(W_mat[i, ] > 0))
      rm(W_mat)
    } else {
      cli::cli_abort("Package {.pkg spdep} is required to process {.cls listw} objects.")
    }
  } else if (inherits(data, "nb")) {
    n <- length(data)
    adj_list <- lapply(seq_len(n), function(i) {
      nbrs <- data[[i]]
      if (length(nbrs) == 1 && nbrs[1] == 0) integer(0) else setdiff(as.integer(nbrs), i)
    })
  } else if (is.matrix(data) || is.data.frame(data)) {
    # Matrix / data.frame of coordinates
    df_coords <- as.data.frame(data)
    # Known coordinate column names, matched case-insensitively (e.g. "X"/"Y"
    # from sf::st_coordinates()); the x (longitude) column first, whatever the order
    nm <- tolower(names(df_coords))
    x_col <- match(TRUE, nm %in% c("x", "lon", "long", "longitude"))
    y_col <- match(TRUE, nm %in% c("y", "lat", "latitude"))
    if (!is.na(x_col) && !is.na(y_col)) {
      coords_mat <- as.matrix(df_coords[, c(x_col, y_col)])
      named_ll <- nm[x_col] %in% c("lon", "long", "longitude") && nm[y_col] %in% c("lat", "latitude")
    } else if (ncol(df_coords) >= 2) {
      coords_mat <- as.matrix(df_coords[, 1:2])
      named_ll <- FALSE
    } else {
      cli::cli_abort("Coordinate data must have at least 2 numeric columns.")
    }
    if (is.null(longlat)) longlat <- named_ll
    if (!is.logical(longlat) || length(longlat) != 1 || is.na(longlat)) {
      cli::cli_abort("{.arg longlat} must be {.code NULL}, {.code TRUE} or {.code FALSE}.")
    }

    n <- nrow(coords_mat)
    if (method %in% c("queen", "rook")) {
      cli::cli_alert_warning("Contiguity methods (Queen/Rook) require polygon geometry. Automatically falling back to k-NN (k = {k}).")
      method <- "knn"
    }
    storage.mode(coords_mat) <- "double"
    if (longlat && any(abs(coords_mat[, 2]) > 90 | abs(coords_mat[, 1]) > 360, na.rm = TRUE)) {
      cli::cli_abort("With {.code longlat = TRUE} the coordinates must be longitude and latitude in degrees.")
    }
    attr(coords_mat, "longlat") <- longlat
    dist_src <- coords_mat
  } else {
    cli::cli_abort("Unsupported input type for {.arg data}. Expected an {.cls sf} object, coordinate matrix, or {.cls nb}/{.cls listw} object.")
  }

  # Set default domain names if not yet set
  if (is.null(dom_names)) {
    if (!is.null(rownames(data)) && !all(rownames(data) == as.character(seq_len(n)))) {
      dom_names <- rownames(data)
    } else {
      dom_names <- as.character(seq_len(n))
    }
  }

  # 3. Handle Distance-Based Methods
  # (distances are computed per block of rows; plain loops so that the
  # sub-assignments below modify the objects in place)
  W_out <- NULL
  blocks <- .row_blocks(n)
  if (method == "knn") {
    k_eff <- min(max(1L, as.integer(k)), n - 1L)
    adj_list <- vector("list", n)
    for (rows in blocks) {
      d <- .dist_rows(dist_src, rows)
      d[cbind(seq_along(rows), rows)] <- Inf
      for (j in seq_along(rows)) adj_list[[rows[j]]] <- order(d[j, ])[seq_len(k_eff)]
    }
  } else if (method == "distance") {
    d_all <- if (length(blocks) == 1L) .dist_rows(dist_src, blocks[[1]]) else NULL
    if (!is.null(d_all)) diag(d_all) <- Inf
    if (is.null(d_max)) {
      # Compute minimum distance ensuring every node has at least 1 neighbor
      min_dists <- numeric(n)
      for (rows in blocks) {
        d <- d_all
        if (is.null(d)) {
          d <- .dist_rows(dist_src, rows)
          d[cbind(seq_along(rows), rows)] <- Inf
        }
        min_dists[rows] <- apply(d, 1, min)
      }
      d_max <- max(min_dists) * 1.001
      cli::cli_alert_info("Distance threshold {.code d_max} set automatically to {.val {round(d_max, 2)}} to guarantee connectivity.")
    }
    adj_list <- vector("list", n)
    for (rows in blocks) {
      d <- d_all
      if (is.null(d)) {
        d <- .dist_rows(dist_src, rows)
        d[cbind(seq_along(rows), rows)] <- Inf
      }
      for (j in seq_along(rows)) adj_list[[rows[j]]] <- which(d[j, ] <= d_max)
    }
    rm(d_all)
  }

  # 4. Handle Isolated Islands (Zero Neighbors) if Contiguity / Distance
  n_islands <- 0
  island_idx <- integer(0)

  {
    degrees <- lengths(adj_list)
    island_idx <- which(degrees == 0)
    n_islands <- length(island_idx)

    if (n_islands > 0) {
      if (isTRUE(island_fallback)) {
        k_conn <- min(k_fallback, n - 1L)
        isl_src <- dist_src
        if (is.null(isl_src) && inherits(data, "sf")) {
          cli::cli_alert_info(
            "{n_islands} island/isolated domain(s) detected with zero neighbors ({paste(dom_names[island_idx], collapse = ', ')}). Automatically connecting to nearest neighbor(s) via centroid distance."
          )
          suppressWarnings({
            isl_src <- sf::st_centroid(sf::st_geometry(data))
          })
        } else if (!is.null(isl_src)) {
          cli::cli_alert_info(
            "{n_islands} island/isolated domain(s) detected with zero neighbors ({paste(dom_names[island_idx], collapse = ', ')}). Automatically connecting to nearest neighbor(s) via distance matrix."
          )
        } else {
          cli::cli_alert_warning(
            "{n_islands} domain(s) have zero neighbors in the spatial graph ({paste(dom_names[island_idx], collapse = ', ')}). Island fallback could not connect them because {.arg data} has no coordinate/geometric spatial information."
          )
        }
        if (!is.null(isl_src)) {
          dist_islands <- .dist_rows(isl_src, island_idx)
          for (k_i in seq_along(island_idx)) {
            idx <- island_idx[k_i]
            dists_i <- dist_islands[k_i, ]
            dists_i[idx] <- Inf
            nearest_k <- order(dists_i)[seq_len(k_conn)]
            adj_list[[idx]] <- nearest_k
            for (k_neighbor in nearest_k) {
              adj_list[[k_neighbor]] <- sort(unique(c(adj_list[[k_neighbor]], idx)))
            }
          }
        }
      } else {
        cli::cli_alert_warning(
          "{n_islands} domain(s) have zero neighbors in the spatial matrix (isolated nodes). Consider setting {.code island_fallback = TRUE} or using {.code method = 'knn'}."
        )
      }
    }

    # 5a. Weight matrix filled once from the neighbour pairs (no intermediate
    # dense 0/1 matrix): duplicated pairs and self-pairs are dropped
    lens <- lengths(adj_list)
    rows <- rep.int(seq_len(n), lens)
    cols <- as.integer(unlist(adj_list, use.names = FALSE))
    keep <- rows != cols & !duplicated(rows + (cols - 1) * as.double(n))
    rows <- rows[keep]
    cols <- cols[keep]
    deg <- tabulate(rows, nbins = n)
    vals <- switch(style,
      "W" = 1 / deg[rows],
      "B" = rep(1, length(rows))
    )
    W_out <- matrix(0, nrow = n, ncol = n)
    if (length(rows) > 0) W_out[cbind(rows, cols)] <- vals
  }

  # Attach domain names
  rownames(W_out) <- dom_names
  colnames(W_out) <- dom_names

  # Set metadata attributes
  attr(W_out, "method") <- method
  attr(W_out, "style") <- style
  attr(W_out, "k") <- if (method == "knn") k else NULL
  attr(W_out, "d_max") <- if (method == "distance") d_max else NULL
  attr(W_out, "longlat") <- if (!is.null(dist_src) && is.matrix(dist_src)) attr(dist_src, "longlat") else NULL
  attr(W_out, "n_domains") <- n
  attr(W_out, "n_islands") <- n_islands
  attr(W_out, "island_domains") <- if (n_islands > 0) dom_names[island_idx] else character(0)
  attr(W_out, "call") <- call

  class(W_out) <- c("fastsae_weights", "matrix")
  return(W_out)
}

# Rows per block so that a block of distances has at most ~1M entries (8 MB)
#' @noRd
.row_block_size <- function(n, max_cells = 2^20) max(1L, as.integer(floor(max_cells / max(n, 1))))

#' @noRd
.row_blocks <- function(n) {
  bs <- .row_block_size(n)
  lapply(seq(1L, n, by = bs), function(st) st:min(n, st + bs - 1L))
}

# Distances from the points `idx` to all points of `src`: an sfc, or an n x 2
# coordinate matrix with Euclidean distances (computed exactly as stats::dist),
# or great-circle distances in km when it has attr(, "longlat") = TRUE
#' @noRd
.dist_rows <- function(src, idx) {
  if (inherits(src, "sfc")) {
    d <- sf::st_distance(src[idx], src)
    return(matrix(as.numeric(d), nrow = length(idx)))
  }
  if (isTRUE(attr(src, "longlat"))) {
    return(.gc_dist_rows(src[idx, 1], src[idx, 2], src[, 1], src[, 2]))
  }
  sqrt(outer(src[idx, 1], src[, 1], "-")^2 + outer(src[idx, 2], src[, 2], "-")^2)
}

# Great-circle distances (km) between points given in degrees: the formula of
# spdep/sp (gcdist), Lambert's approximation on the WGS84 ellipsoid
#' @noRd
.gc_dist_rows <- function(lon1, lat1, lon2, lat2) {
  a <- 6378.137
  f <- 1 / 298.257223563
  rad <- pi / 180
  ff <- outer(lat1, lat2, "+") * rad / 2
  gg <- outer(lat1, lat2, "-") * rad / 2
  ll <- outer(lon1, lon2, "-") * rad / 2
  sg <- sin(gg)^2
  sl <- sin(ll)^2
  sf_ <- sin(ff)^2
  s <- sg * (1 - sl) + (1 - sf_) * sl
  c <- (1 - sg) * (1 - sl) + sf_ * sl
  w <- atan(sqrt(s / c))
  r <- sqrt(s * c) / w
  d <- 2 * w * a
  h1 <- (3 * r - 1) / (2 * c)
  h2 <- (3 * r + 1) / (2 * s)
  out <- d * (1 + f * h1 * sf_ * (1 - sg) - f * h2 * (1 - sf_) * sg)
  out[w == 0] <- 0
  out
}


#' @export
print.fastsae_weights <- function(x, ...) {
  n <- attr(x, "n_domains") %||% nrow(x)
  meth <- attr(x, "method") %||% "unknown"
  sty <- attr(x, "style") %||% "unknown"
  n_isl <- attr(x, "n_islands") %||% 0

  cli::cli_h1("Spatial Weights Matrix (fastsae)")
  cli::cli_bullets(c(
    "*" = "Dimensions: {.val {n}} x {.val {n}} domains",
    "*" = "Construction Method: {.field {toupper(meth)}}",
    "*" = "Standardization Style: {.val {sty}} ({.emph {switch(sty, 'W'='Row-standardized', 'B'='Binary', sty)}})",
    "*" = "Sparsity: {.val {round((1 - sum(x != 0) / (n * n)) * 100, 1)}}% zeros"
  ))

  if (n_isl > 0) {
    isl_names <- attr(x, "island_domains")
    cli::cli_alert_info("Island domains connected: {.val {length(isl_names)}} ({paste(utils::head(isl_names, 5), collapse = ', ')}{if (length(isl_names) > 5) '...' else ''})")
  }

  cat("\nMatrix preview (top-left 5x5):\n")
  p_rows <- seq_len(min(5, n))
  print(round(x[p_rows, p_rows, drop = FALSE], 4))
  if (n > 5) {
    cat(sprintf("... and %d more rows/columns.\n", n - 5))
  }
  invisible(x)
}

#' @export
summary.fastsae_weights <- function(object, ...) {
  n <- nrow(object)
  degree <- rowSums(object > 0)

  cli::cli_h2("Spatial Neighbor Distribution Summary")
  cat("Neighbors per domain (non-zero entries):\n")
  print(summary(degree))

  isolated <- sum(degree == 0)
  if (isolated > 0) {
    cli::cli_alert_warning("{isolated} domain(s) have zero neighbors.")
  } else {
    cli::cli_alert_success("All domains are connected (minimum {min(degree)} neighbor(s)).")
  }
  invisible(summary(degree))
}

#' @export
plot.fastsae_weights <- function(x, ...) {
  degree <- rowSums(x > 0)
  df_deg <- data.frame(Neighbors = degree)

  p <- ggplot2::ggplot(df_deg, ggplot2::aes(x = .data$Neighbors)) +
    ggplot2::geom_histogram(binwidth = 1, fill = "#2C3E50", color = "white", alpha = 0.85) +
    ggplot2::geom_vline(xintercept = mean(degree), color = "#E74C3C", linetype = "dashed", linewidth = 1) +
    ggplot2::labs(
      title = "Distribution of Spatial Neighbors per Domain",
      subtitle = sprintf("Mean: %.1f neighbors (Method: %s, Style: %s)", mean(degree), toupper(attr(x, "method")), attr(x, "style")),
      x = "Number of Neighbors",
      y = "Domain Count"
    ) +
    ggplot2::theme_minimal() +
    ggplot2::theme(plot.title = ggplot2::element_text(face = "bold", hjust = 0.5))

  print(p)
  invisible(p)
}
