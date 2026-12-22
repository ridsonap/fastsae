# Create Spatial Proximity and Weights Matrix

Constructs spatial proximity, contiguity, and weight matrices
(\\\mathbf{W}\\) from spatial data (`sf` polygon or point objects,
coordinate matrices, or neighbor lists). Supports Queen and Rook
contiguity, \\k\\-nearest neighbors (\\k\\-NN) and distance bands, with
automatic fallback handling for isolated islands and disconnected
domains. The two styles are the inputs of the spatial models:
row-standardised weights for the SAR models
([`eblup_sfh`](https://ridsonap.is-a.dev/fastsae/reference/eblup_sfh.md),
[`eblup_stfh`](https://ridsonap.is-a.dev/fastsae/reference/eblup_stfh.md),
`hb_area(spatial = "sar")`) and the binary neighbourhood graph of the
CAR models of
[`hb_area`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
(`"besag"`, `"bym2"`, `"leroux"`), which use only the pattern `W > 0`.

## Usage

``` r
create_weights(
  data,
  method = c("queen", "rook", "knn", "distance"),
  style = c("W", "B"),
  k = 4,
  d_max = NULL,
  longlat = NULL,
  island_fallback = TRUE,
  k_fallback = 1,
  domain = NULL
)
```

## Arguments

- data:

  An `sf` polygon or point object, a numeric matrix or data frame of 2D
  coordinates (with columns `x`/`y` or `lon`/`lat`), or an `spdep` `nb`
  or `listw` object.

- method:

  Character string specifying the spatial weight method:

  - `"queen"`: Queen contiguity (sharing at least one vertex or boundary
    edge).

  - `"rook"`: Rook contiguity (sharing a common linear boundary edge).

  - For `sf` polygons, both are computed by
    [`spdep::poly2nb()`](https://r-spatial.github.io/spdep/reference/poly2nb.html)
    (boundary points within its snapping distance), so that boundaries
    that overlap slightly, as digitised boundaries often do, still
    count. Without spdep, queen contiguity uses
    [`sf::st_intersects()`](https://r-spatial.github.io/sf/reference/geos_binary_pred.html)
    and rook contiguity a shared line in
    [`sf::st_relate()`](https://r-spatial.github.io/sf/reference/st_relate.html).

  - `"knn"`: \\k\\-nearest neighbors based on centroid/point distances.

  - `"distance"`: Distance band where domains within `d_max` are
    neighbors.

- style:

  Character string specifying the normalization style:

  - `"W"`: Row-standardized (row sums equal 1), as the SAR models
    expect.

  - `"B"`: Binary adjacency (0/1 values), the graph of the CAR models.

- k:

  Integer. Number of nearest neighbors when `method = "knn"` (default is
  4).

- d_max:

  Numeric. Distance threshold when `method = "distance"`, in the units
  of the coordinates (kilometres for longitude/latitude, see `longlat`).
  If `NULL`, it is automatically set to the minimum distance ensuring no
  disconnected domains.

- longlat:

  Logical or `NULL`. For coordinates given as a matrix or data frame:
  `TRUE` reads the two columns as longitude and latitude in degrees and
  uses great-circle distances in kilometres (as
  `spdep::knearneigh(longlat = TRUE)`); `FALSE` uses planar Euclidean
  distances. `NULL` (default) is `TRUE` when the columns are named
  `lon`/`long`/`longitude` and `lat`/`latitude`, whatever their order.
  For `sf` input the distances follow its coordinate reference system
  (great-circle for geographic coordinates).

- island_fallback:

  Logical. If `TRUE` (default), disconnected domains or islands with
  zero contiguous neighbors are automatically connected to their nearest
  neighbor(s) based on centroid distance.

- k_fallback:

  Integer. Number of nearest neighbors to connect for isolated islands
  when `island_fallback = TRUE` (default is 1).

- domain:

  Optional vector, column name, or one-sided formula referencing domain
  IDs. If provided, used as row and column names for the resulting
  matrix.

## Value

A square numeric matrix of class `c("fastsae_weights", "matrix")` of
dimension \\m \times m\\. Attributes include `method`, `style`,
`n_domains`, `n_islands`, and `call`.

## Details

When working with real administrative boundaries (such as Indonesian
provinces, regencies, or municipalities), island regencies (e.g.
Kepulauan Seribu, Natuna, Sabang, Mentawai, Sangihe) lack contiguous
land borders. If `island_fallback = TRUE`, `create_weights` detects
these zero-neighbor domains and connects each to its closest
`k_fallback` neighbor(s) based on centroid distances, ensuring a
connected spatial graph without computational singularities.

## Examples

``` r
if (requireNamespace("sf", quietly = TRUE) && requireNamespace("spdep", quietly = TRUE)) {
  # North Carolina counties, an sf polygon data set shipped with 'sf'
  nc <- sf::st_read(system.file("shape/nc.shp", package = "sf"), quiet = TRUE)
  W_queen <- create_weights(nc, method = "queen", style = "W")
  W_knn <- create_weights(nc, method = "knn", k = 5, style = "W")
  W_bin <- create_weights(nc, method = "queen", style = "B")
  W_queen
}
#> 
#> ── Spatial Weights Matrix (fastsae) ────────────────────────────────────────────
#> • Dimensions: 100 x 100 domains
#> • Construction Method: QUEEN
#> • Standardization Style: "W" (Row-standardized)
#> • Sparsity: 95.1% zeros
#> 
#> Matrix preview (top-left 5x5):
#>        1      2      3 4 5
#> 1 0.0000 0.3333 0.0000 0 0
#> 2 0.3333 0.0000 0.3333 0 0
#> 3 0.0000 0.2000 0.0000 0 0
#> 4 0.0000 0.0000 0.0000 0 0
#> 5 0.0000 0.0000 0.0000 0 0
#> ... and 95 more rows/columns.

# Create spatial weights from 2D coordinates
coords <- matrix(runif(40), ncol = 2)
W_coord <- create_weights(coords, method = "knn", k = 3, style = "W")
dim(W_coord)
#> [1] 20 20
```
