#!/usr/bin/env Rscript

# Assemble the R Journal submission folder and zip from rjournal/.
#
# Usage (from the package root, with the current fastsae installed:
# R CMD INSTALL . --preclean):
#   Rscript rjournal/tools/build_submission.R
#
# Writes rjournal/submission/ and rjournal/fastsae-submission.zip, laid out as
# rjtools::initial_check_article() expects:
#   fastsae.Rmd, fastsae.bib, RJournal.sty, RJwrapper.tex  sources
#   fastsae.tex, fastsae.pdf, fastsae.html, fastsae.R      rendered article
#   fastsae_files/                                          figures
#   data/        stored benchmark results that the article reads
#   scripts/     scripts that produced them (run from the package root)
#   motivation-letter/motivation-letter.{md,pdf}
#   _Rpackages.txt
# The article is rendered inside the submission folder, so a build that succeeds
# shows that the folder is self-contained.

root <- normalizePath(".")
src <- file.path(root, "rjournal")
if (!file.exists(file.path(src, "fastsae.Rmd"))) {
  stop("Run this script from the root of the fastsae repository.")
}
out <- file.path(src, "submission")
zipfile <- file.path(src, "fastsae-submission.zip")

# Remove only a folder this script made before
if (dir.exists(out)) {
  if (!file.exists(file.path(out, ".built-by-build_submission"))) {
    stop(out, " exists and was not made by this script; remove it first.")
  }
  unlink(out, recursive = TRUE)
}
dir.create(file.path(out, "data"), recursive = TRUE)
dir.create(file.path(out, "scripts", "validation"), recursive = TRUE)
dir.create(file.path(out, "motivation-letter"))
file.create(file.path(out, ".built-by-build_submission"))

copy <- function(from, to) {
  stopifnot(all(file.exists(from)))
  stopifnot(all(file.copy(from, to, overwrite = TRUE)))
}

copy(file.path(src, c("fastsae.Rmd", "fastsae.bib", "RJournal.sty", "RJwrapper.tex")), out)
copy(file.path(src, "motivation-letter", "motivation-letter.md"), file.path(out, "motivation-letter"))

# Stored results read by the article
ext <- file.path(root, "inst", "extdata", c(
  "eblup_benchmark.rds", "seblup_benchmark.rds", "steblup_benchmark.rds",
  "beta_benchmark.rds", "spatial_beta_benchmark.rds", "spatio_temporal_beta_benchmark.rds",
  "hb_normal_benchmark.rds", "frequentist_benchmark_meta.rds", "agreement_reference.rds",
  "beta_concordance_n1000.rds", "hb_engine_benchmark.rds"
))
copy(c(ext, file.path(root, "benchmarks", "output", "mc_design_based_D500_R200.rds")),
     file.path(out, "data"))

# Scripts that produced them
bench <- file.path(root, "benchmarks", c(
  "bench_frequentist.R", "bench_frequentist_child.R", "bench_beta_tipsae.R",
  "bench_spatial_beta.R", "bench_spatio_temporal_beta.R", "bench_beta_concordance.R",
  "bench_hb_area_engines.R", "bench_hb_normal.R", "sim_mc_finite_pop_d500.R"
))
copy(bench, file.path(out, "scripts"))
copy(file.path(root, "benchmarks", "validation", "agreement_reference.R"),
     file.path(out, "scripts", "validation"))
writeLines(c(
  "# Scripts behind the stored results in data/",
  "",
  "Each script is run from the root of the fastsae source repository",
  "(https://github.com/ridsonap/fastsae), with the package installed, and writes",
  "inst/extdata/ or benchmarks/output/ there; the files in data/ are copies.",
  "",
  "| Result in the article | Script | File in data/ |",
  "|---|---|---|",
  "| Agreement with sae and emdi | validation/agreement_reference.R | agreement_reference.rds |",
  "| Frequentist timings | bench_frequentist.R (runs bench_frequentist_child.R) | eblup_, seblup_, steblup_benchmark.rds, frequentist_benchmark_meta.rds |",
  "| Beta timings | bench_beta_tipsae.R, bench_spatial_beta.R, bench_spatio_temporal_beta.R | beta_, spatial_beta_, spatio_temporal_beta_benchmark.rds |",
  "| fastsae and tipsae estimates | bench_beta_concordance.R | beta_concordance_n1000.rds |",
  "| Estimation engines | bench_hb_area_engines.R | hb_engine_benchmark.rds |",
  "| Gaussian HB, fastsae and hbsae | bench_hb_normal.R | hb_normal_benchmark.rds |",
  "| Design-based simulation | sim_mc_finite_pop_d500.R | mc_design_based_D500_R200.rds |",
  "",
  "The frequentist timings take about two hours and the design-based simulation",
  "about an hour with 10 cores; the article itself reads the stored results."
), file.path(out, "scripts", "README.md"))

# Packages needed to reproduce the article (one per line)
writeLines(c(
  "fastsae", "INLA", "tipsae", "sae", "emdi", "hbsae", "sf", "spdep", "ggplot2",
  "patchwork", "kableExtra", "knitr", "rmarkdown", "rjtools", "bench", "dplyr",
  "reticulate"
), file.path(out, "_Rpackages.txt"))

# Render inside the submission folder
owd <- setwd(out)
on.exit(setwd(owd), add = TRUE)
rmarkdown::render("fastsae.Rmd", output_format = "rjtools::rjournal_web_article", quiet = TRUE)
# clean = FALSE keeps fastsae_files/figure-latex/, which fastsae.tex needs
rmarkdown::render("fastsae.Rmd", output_format = "rjtools::rjournal_pdf_article", quiet = TRUE,
                  clean = FALSE)
rmarkdown::render(file.path("motivation-letter", "motivation-letter.md"), quiet = TRUE)
unlink(list.files(".", pattern = "\\.(log|aux|out|bbl|blg|brf|knit\\.md|utf8\\.md)$|^fastsae\\.md$",
                  recursive = TRUE))
unlink(".built-by-build_submission")

files <- list.files(".", recursive = TRUE, all.files = FALSE)
if (file.exists(zipfile)) unlink(zipfile)
utils::zip(zipfile, files = files, flags = "-9Xq")
file.create(".built-by-build_submission")
message(sprintf("Wrote %s (%.1f MB, %d files)", zipfile, file.size(zipfile) / 2^20, length(files)))
