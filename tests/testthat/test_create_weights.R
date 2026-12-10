test_that("create_weights works correctly with coordinate matrix", {
  set.seed(42)
  coords <- matrix(runif(40), ncol = 2)
  rownames(coords) <- paste0("Area_", 1:20)

  # 1. k-NN method with row-standardization
  W_knn <- create_weights(coords, method = "knn", k = 4, style = "W")
  expect_s3_class(W_knn, "fastsae_weights")
  expect_equal(dim(W_knn), c(20, 20))
  expect_equal(rownames(W_knn), rownames(coords))
  expect_equal(colnames(W_knn), rownames(coords))
  expect_equal(as.numeric(diag(W_knn)), rep(0, 20))
  expect_equal(unname(rowSums(W_knn)), rep(1, 20), tolerance = 1e-7)

  # 2. k-NN method with binary adjacency
  W_bin <- create_weights(coords, method = "knn", k = 3, style = "B")
  expect_true(all(W_bin %in% c(0, 1)))
  expect_equal(unname(rowSums(W_bin)), rep(3, 20))
  expect_equal(as.numeric(diag(W_bin)), rep(0, 20))

  # 3. Distance band method
  W_dist <- create_weights(coords, method = "distance", style = "W")
  expect_s3_class(W_dist, "fastsae_weights")
  expect_true(all(rowSums(W_dist) > 0))

  # 4. Only the styles and methods of the spatial models are offered
  expect_error(create_weights(coords, method = "idw"), "should be one of")
  expect_error(create_weights(coords, style = "C"), "should be one of")
  expect_error(create_weights(coords, longlat = NA), "must be")
  expect_error(create_weights(coords * 1000, longlat = TRUE), "degrees")

  # 5. S3 methods print and summary
  expect_message(print(W_knn), "Spatial Weights Matrix")
  expect_output(print(W_knn), "Matrix preview")
  expect_message(summary(W_knn), "Spatial Neighbor Distribution")
})

test_that("create_weights handles isolated islands with fallback", {
  # Create coordinates where 1 area is far away (isolated island)
  coords_clustered <- matrix(runif(18, min = 0, max = 1), ncol = 2)
  coords_island <- matrix(c(100, 100), ncol = 2)
  coords_all <- rbind(coords_clustered, coords_island)
  rownames(coords_all) <- paste0("Dom_", 1:10)

  # With distance threshold that leaves the island isolated
  W_fallback <- create_weights(
    coords_all,
    method = "distance",
    d_max = 2.0,
    island_fallback = TRUE,
    k_fallback = 1,
    style = "W"
  )

  expect_s3_class(W_fallback, "fastsae_weights")
  # Island should have at least 1 neighbor connected via fallback
  expect_gt(rowSums(W_fallback)[10], 0)
  expect_equal(attr(W_fallback, "n_islands"), 1)
  expect_equal(attr(W_fallback, "island_domains"), "Dom_10")
})

test_that("create_weights works with sf polygon data and Queen/Rook", {
  skip_if_not_installed("sf")

  # Create a simple 3x3 regular grid of polygons
  grid_geom <- sf::st_make_grid(
    sf::st_polygon(list(matrix(c(0, 0, 3, 0, 3, 3, 0, 3, 0, 0), ncol = 2, byrow = TRUE))),
    cellsize = c(1, 1)
  )
  sf_grid <- sf::st_sf(id = paste0("G", 1:9), geometry = grid_geom)

  # 1. Queen contiguity
  W_queen <- create_weights(sf_grid, method = "queen", style = "W")
  expect_s3_class(W_queen, "fastsae_weights")
  expect_equal(dim(W_queen), c(9, 9))
  expect_equal(unname(rowSums(W_queen)), rep(1, 9), tolerance = 1e-7)
  # Center cell (index 5) in a 3x3 grid has 8 Queen neighbors
  expect_equal(sum(W_queen[5, ] > 0), 8)

  # 2. Rook contiguity
  W_rook <- create_weights(sf_grid, method = "rook", style = "W")
  expect_s3_class(W_rook, "fastsae_weights")
  # Center cell in a 3x3 grid has 4 Rook neighbors (only edges, no corners)
  expect_equal(sum(W_rook[5, ] > 0), 4)

  # Queen must have >= neighbors than Rook for all cells
  expect_true(all(rowSums(W_queen > 0) >= rowSums(W_rook > 0)))

  # 3. Binary adjacency for BYM2 (style = "B")
  W_bym2 <- create_weights(sf_grid, method = "queen", style = "B")
  expect_true(all(W_bym2 %in% c(0, 1)))
  # Must be symmetric for INLA
  expect_equal(W_bym2, t(W_bym2))
})

# Four polygons as digitised boundaries often are: B shares the vertices (1, 0) and (1, 1)
# with A but its edge between them bulges into A, so the two overlap; B and C share an
# edge exactly; C and D meet at the corner (3, 1) only.
overlap_polys <- function() {
  sq <- function(...) sf::st_polygon(list(matrix(c(...), ncol = 2, byrow = TRUE)))
  sf::st_sf(
    id = c("A", "B", "C", "D"),
    geometry = sf::st_sfc(
      sq(0, 0, 1, 0, 1, 1, 0, 1, 0, 0),
      sq(1, 0, 2, 0, 2, 1, 1, 1, 0.98, 0.5, 1, 0),
      sq(2, 0, 3, 0, 3, 1, 2, 1, 2, 0),
      sq(3, 1, 4, 1, 4, 2, 3, 2, 3, 1)
    )
  )
}
as_plain <- function(m) matrix(as.numeric(m), nrow(m))

test_that("queen contiguity finds neighbours whose boundaries overlap slightly, as spdep", {
  skip_if_not_installed("sf")
  skip_if_not_installed("spdep")
  polys <- overlap_polys()
  # st_touches() sees no contact between A and B, because their interiors overlap
  expect_length(sf::st_touches(polys)[[1]], 0)

  W <- create_weights(polys, method = "queen", style = "B", island_fallback = FALSE)
  ref <- spdep::nb2mat(spdep::poly2nb(polys, queen = TRUE), style = "B")
  expect_equal(as_plain(W), as_plain(ref))
  expect_equal(attr(W, "n_islands"), 0)
  expect_equal(unname(W[1, ]), c(0, 1, 0, 0))
  expect_equal(unname(W[3, ]), c(0, 1, 0, 1)) # the corner neighbour D

  W_rook <- create_weights(polys, method = "rook", style = "B", island_fallback = FALSE)
  # D has no rook neighbour, which spdep reports with warnings
  ref_rook <- suppressWarnings(spdep::nb2mat(spdep::poly2nb(polys, queen = FALSE), style = "B", zero.policy = TRUE))
  expect_equal(as_plain(W_rook), as_plain(ref_rook))
})

test_that("without spdep, queen contiguity counts overlapping boundaries and rook a shared line", {
  skip_if_not_installed("sf")
  polys <- overlap_polys()
  W <- with_mocked_bindings(
    requireNamespace = function(pkg, ...) if (pkg == "spdep") FALSE else TRUE,
    .package = "base",
    create_weights(polys, method = "queen", style = "B", island_fallback = FALSE)
  )
  expect_equal(as_plain(W), rbind(c(0, 1, 0, 0), c(1, 0, 1, 0), c(0, 1, 0, 1), c(0, 0, 1, 0)))

  # Rook falls back to a shared line (DE-9IM), which only B and C have: A and B
  # overlap, C and D meet at a corner
  W_rook <- with_mocked_bindings(
    requireNamespace = function(pkg, ...) if (pkg == "spdep") FALSE else TRUE,
    .package = "base",
    create_weights(polys, method = "rook", style = "B", island_fallback = FALSE)
  )
  expect_equal(as_plain(W_rook), rbind(c(0, 0, 0, 0), c(0, 0, 1, 0), c(0, 1, 0, 0), c(0, 0, 0, 0)))
  expect_equal(attr(W_rook, "n_islands"), 2)
})

test_that("eblup_sfh automatically constructs weights when data is sf and W is NULL", {
  skip_if_not_installed("sf")

  # Create 9-polygon dataset with simulated variables (3x3 grid)
  grid_geom <- sf::st_make_grid(
    sf::st_polygon(list(matrix(c(0, 0, 3, 0, 3, 3, 0, 3, 0, 0), ncol = 2, byrow = TRUE))),
    cellsize = c(1, 1)
  )
  set.seed(123)
  df_sf <- sf::st_sf(
    domain = 1:9,
    y = c(10.2, 12.5, 9.8, 14.1, 11.0, 13.2, 8.9, 15.0, 12.1),
    x = c(1.1, 2.0, 0.9, 2.5, 1.8, 2.2, 0.8, 2.9, 1.9),
    vardir = rep(0.5, 9),
    geometry = grid_geom
  )

  # Run eblup_sfh without passing W
  fit_auto_w <- eblup_sfh(
    formula = y ~ x,
    vardir = "vardir",
    data = df_sf,
    print_result = FALSE
  )

  expect_s3_class(fit_auto_w, "fastsae")
  expect_true(!is.null(fit_auto_w$W))
  expect_equal(dim(fit_auto_w$W), c(9, 9))
  # Check that geometry is preserved on df_eblup
  expect_s3_class(fit_auto_w$df_eblup, "sf")
})

test_that("create_weights validates domain argument length correctly", {
  coords <- matrix(runif(20), ncol = 2)

  # Length mismatch must throw error
  expect_error(
    create_weights(coords, domain = c("A", "B")),
    "Length of .*domain.* must match"
  )

  # Correct length should set row/colnames
  doms <- paste0("D", 1:10)
  W <- create_weights(coords, domain = doms)
  expect_equal(rownames(W), doms)
  expect_equal(colnames(W), doms)
})

test_that("print.fastsae_weights formats sparsity percentage cleanly", {
  coords <- matrix(runif(20), ncol = 2)
  W <- create_weights(coords, method = "knn", k = 2)
  # Ensure no escaped '\\%' or quoted percentage string in output
  expect_message(print(W), "Sparsity: .*\\% zeros")
})


test_that("block-wise distances (several row blocks) match a dense computation", {
  set.seed(4)
  n <- 1100 # > 2^20 / n rows per block, so the distances are processed in 2 blocks
  co <- cbind(x = runif(n) * 1e3, y = runif(n) * 1e3)
  expect_gt(length(fastsae:::.row_blocks(n)), 1)
  Dm <- unname(as.matrix(dist(co)))
  diag(Dm) <- Inf
  strip <- function(w) {
    w <- unclass(w)
    attributes(w) <- attributes(w)[c("dim")]
    w
  }

  # knn, row-standardised
  w <- suppressMessages(create_weights(co, method = "knn", k = 3, style = "W"))
  ref <- t(apply(Dm, 1, function(d) replace(numeric(n), order(d)[1:3], 1 / 3)))
  expect_equal(strip(w), ref)

  # distance with automatic threshold, binary
  w <- suppressMessages(create_weights(co, method = "distance", style = "B"))
  dmax <- max(apply(Dm, 1, min)) * 1.001
  expect_equal(attr(w, "d_max"), dmax)
  expect_equal(strip(w), (Dm <= dmax) * 1)
})

test_that("coordinate columns are matched case-insensitively (e.g. X/Y from sf::st_coordinates)", {
  set.seed(5)
  co <- cbind(id = 1:30, X = runif(30), Y = runif(30))
  w_upper <- create_weights(co, method = "knn", k = 2)
  w_lower <- create_weights(cbind(x = co[, "X"], y = co[, "Y"]), method = "knn", k = 2)
  expect_equal(unclass(w_upper)[, ], unclass(w_lower)[, ])
})

test_that("coordinates named lon/lat use great-circle distances, as spdep with longlat = TRUE", {
  skip_if_not_installed("sf")
  skip_if_not_installed("spdep")
  nc <- sf::st_read(system.file("shape/nc.shp", package = "sf"), quiet = TRUE)
  xy <- suppressWarnings(sf::st_coordinates(sf::st_centroid(sf::st_geometry(sf::st_transform(nc, 4326)))))
  ll <- data.frame(lat = xy[, 2], lon = xy[, 1]) # latitude first on purpose
  W <- create_weights(ll, method = "knn", k = 4, style = "B")
  nb <- spdep::knearneigh(xy, k = 4, longlat = TRUE)$nn
  ref <- matrix(0, nrow(xy), nrow(xy))
  ref[cbind(rep(seq_len(nrow(xy)), 4), as.vector(nb))] <- 1
  expect_equal(unclass(W)[seq_len(nrow(xy)), ], ref, ignore_attr = TRUE)
  # distance band in km
  W_d <- create_weights(ll, method = "distance", d_max = 50, style = "B")
  d_ref <- spdep::nbdists(spdep::dnearneigh(xy, 0, 50, longlat = TRUE), xy, longlat = TRUE)
  expect_equal(unname(rowSums(W_d)), lengths(lapply(d_ref, function(v) v[v > 0])))
  # unnamed columns stay planar unless longlat = TRUE
  W_ll <- create_weights(unname(xy), method = "knn", k = 4, style = "B", longlat = TRUE)
  expect_equal(unclass(W_ll), unclass(W), ignore_attr = TRUE)
})
