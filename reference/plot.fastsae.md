# Plot method for fastsae objects

Provides standard R
[`plot()`](https://rdrr.io/r/graphics/plot.default.html) dispatch for
`fastsae` models: the
[`autoplot`](https://ggplot2.tidyverse.org/reference/autoplot.html) of
the model, or of both models when a second `fastsae` model is given.
Maps are drawn by
[`map_sae`](https://ridsonap.is-a.dev/fastsae/reference/map_sae.md).

## Usage

``` r
# S3 method for class 'fastsae'
plot(x, y = NULL, ...)
```

## Arguments

- x:

  An object of class `fastsae`.

- y:

  Optional second `fastsae` model, for a comparison.

- ...:

  Additional arguments passed to
  [`autoplot`](https://ggplot2.tidyverse.org/reference/autoplot.html).

## Value

A `ggplot` object.

## Examples

``` r
m <- eblup_fh(y ~ x1 + x2 + x3, vardir = "vardir", data = mys, print_result = FALSE)
plot(m)
```
