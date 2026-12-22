# Skip a test that fits models with INLA. INLA is not on CRAN, but several CRAN check
# machines have it, and all these tests together take about 20 minutes there. Tests with
# skip_if_not_installed("INLA") instead also run on CRAN: one quick fit or two per HB
# function, and input checks that fit nothing.
skip_if_no_inla <- function() {
  testthat::skip_on_cran()
  testthat::skip_if_not_installed("INLA")
}
