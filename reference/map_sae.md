# Unified Spatial Choropleth Mapping for Small Area Estimates

Choropleth maps of the estimates of one model fitted with fastsae (e.g.
`eblup_fh`, `eblup_sfh`, `eblup_stfh`, `eblup_bhf`, `hb_area`), of the
result of
[`benchmark_sae`](https://ridsonap.is-a.dev/fastsae/reference/benchmark_sae.md)
(the benchmarked estimates and the RSE from their MSE), or of a data
frame of domain estimates:

- point estimates (`"estimate"`), relative standard errors (`"rse"`) and
  the reliability classes (`"reliability"`: green for reliable, amber
  for use with caution, red for unreliable; cut-offs from `thresholds`,
  see
  [`add_reliability_flags`](https://ridsonap.is-a.dev/fastsae/reference/add_reliability_flags.md));

- direct and model estimates side by side (`"comparison"`).

The domain identifier shared by the model and `sf_geom` is detected
automatically, or set with `key`.

## Usage

``` r
map_sae(object, ...)

# S3 method for class 'fastsae'
map_sae(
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
)

# Default S3 method
map_sae(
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
)
```

## Arguments

- object:

  A fitted `fastsae` model object, a
  [`benchmark_sae`](https://ridsonap.is-a.dev/fastsae/reference/benchmark_sae.md)
  result, or a data frame containing domain estimates.

- ...:

  Additional arguments passed to `ggplot2` layers.

- sf_geom:

  Spatial polygon geometry of class `sf`. Optional if the model was
  fitted on data that already inherits from `sf`.

- key:

  Optional character string or named vector specifying the column(s)
  used to match model domain identifiers with the spatial geometry in
  `sf_geom`.

  - If `NULL` (default), automatically detects the matching key by
    evaluating common column names or the highest set intersection
    overlap between domain IDs and `sf_geom` columns.

  - If a single string (e.g. `key = "kd_kab"`), specifies the column in
    `sf_geom` to match with model domain IDs.

  - If a named string (e.g. `key = c("domain" = "kd_kab")`), explicitly
    pairs the model's domain column with the spatial column in
    `sf_geom`.

- type:

  Character string specifying the visualization type:

  - `"estimate"`: Choropleth map of small area point estimates (HB or
    EBLUP).

  - `"rse"`: Choropleth map of Relative Standard Errors / CV (%).

  - `"reliability"`: 3-color traffic light map of the reliability tiers
    (by default RSE \\\le 25\\\\ reliable, 25–50% use with caution, \\\>
    50\\\\ unreliable).

  - `"comparison"`: Side-by-side facet choropleth map of the direct and
    model estimates.

- indicator:

  Optional alias for `type`. If supplied, overrides `type`.

- palette:

  Character string specifying a color palette. Default is automatically
  selected based on `type`: `"viridis"` for estimates, `"magma"` for
  RSE, official traffic-light colors for reliability.

- thresholds:

  Numeric vector of length 2 defining the RSE (%) thresholds for
  reliability classification (see
  [`add_reliability_flags`](https://ridsonap.is-a.dev/fastsae/reference/add_reliability_flags.md)).
  Default is `c(25, 50)`, the BPS-Statistics Indonesia criteria.

- facet_scales:

  Character string passed to `ggplot2::facet_wrap(scales = ...)`.
  Default is `"fixed"`.

- title:

  Optional title for the plot. If `NULL`, a descriptive title is
  generated automatically.

- subtitle:

  Optional subtitle for the plot.

## Value

A `ggplot` object containing the thematic choropleth map.

## Examples

``` r
library(fastsae)
data(mys)

# Create a synthetic spatial grid for demonstration
if (requireNamespace("sf", quietly = TRUE)) {
  grid_sf <- sf::st_make_grid(
    sf::st_polygon(list(matrix(c(0, 0, 6, 0, 6, 7, 0, 7, 0, 0), ncol = 2, byrow = TRUE))),
    cellsize = c(1, 1),
    what = "polygons"
  )[seq_len(nrow(mys))]
  mys_sf <- sf::st_sf(area = mys$area, geometry = grid_sf)

  # 1. Fit Fay-Herriot model
  fit_fh <- eblup_fh(y ~ x1 + x2, vardir = "vardir", data = mys)

  # 2. Single model point estimate map (auto-detected key)
  p1 <- map_sae(fit_fh, sf_geom = mys_sf)

  # 3. Explicit key matching
  p2 <- map_sae(fit_fh, sf_geom = mys_sf, key = "area")

  # 4. Reliability classification map (BPS criteria: RSE <= 25%, 25-50%, > 50%)
  p3 <- map_sae(fit_fh, sf_geom = mys_sf, type = "reliability")

  # 5. Side-by-side comparison map: Direct Survey vs Model SAE
  p4 <- map_sae(fit_fh, sf_geom = mys_sf, type = "comparison")
}
#> 
#> ── Fast Small Area Estimation (fastsae) ────────────────────────────────────────
#> Call:
#> eblup_fh(formula = y ~ x1 + x2, vardir = "vardir", data = mys)
#> 
#> ✔ Convergence: Yes (in 7 iterations)
#> Model: Fay-Herriot (Area-level)
#> Method: REML
#> Random effect variance (sigma2_u): 2.569182 
#> 
#> Fixed Effects Coefficients:
#>                   beta  std.error     zvalue pvalue
#> (Intercept)  3.0689476  0.7631917  4.0212018 0.0001
#> x1          -0.0041073  0.0090768 -0.4525074 0.6509
#> x2           0.0861173  0.0309576  2.7817847 0.0054
#> 
#> EBLUP Estimates (First 6 domains):
#>   domain        y    eblup    vardir random_effect       mse       rse
#> 1      1 8.359527 7.594807 0.6618838    2.96835204 0.5602338  9.855256
#> 2      2 7.599650 6.777056 0.8374691    2.52354833 0.6766501 12.137828
#> 3      3 5.514137 5.247512 0.8822257    0.77645304 0.7048881 15.999508
#> 4      4 3.869326 4.247072 0.6581716   -1.47453645 0.5556741 17.551750
#> 5      5 6.305063 6.353632 1.2788021   -0.09757891 0.9308379 15.185005
#> 6      6 3.926807 4.090117 0.3878004   -1.08192989 0.3497100 14.458337
#> ... and 36 more rows.
#> 
```
