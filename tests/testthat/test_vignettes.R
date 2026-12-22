# R CMD check rebuilds the vignettes, also on machines that have INLA but not the packages of
# an example. The source is in vignettes/ here and in doc/ of a package built with vignettes.
vignette_path <- function(name) {
  path <- c(test_path("..", "..", "vignettes", name), system.file("doc", name, package = "fastsae"))
  path[file.exists(path)][1]
}

test_that("the INLA vignette runs only with every suggested package that it attaches", {
  path <- vignette_path("hb-area-inla.Rmd")
  skip_if(is.na(path), "the source of the vignette is not available")
  lines <- readLines(path, encoding = "UTF-8")

  # the condition that the setup chunk sets for the other chunks
  start <- grep("^```\\{r setup", lines)
  end <- grep("^```$", lines)
  setup <- parse(text = lines[(start + 1):(min(end[end > start]) - 1)])[[1]]
  runs_without <- function(pkg) {
    eval(setup$eval, list(requireNamespace = function(package, ...) package != pkg))
  }

  attached <- sub("^library\\((.+)\\)$", "\\1", grep("^library\\(", lines, value = TRUE))
  expect_contains(attached, c("tipsae", "spdep"))
  for (pkg in c("INLA", setdiff(attached, "fastsae"))) {
    expect_false(runs_without(pkg), info = pkg)
  }
  expect_true(runs_without("a package that it does not use"))
})
