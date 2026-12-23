# R Journal submission: fastsae

Article: *fastsae: Frequentist and Bayesian Small Area Estimation in R*, by Ridson Al Farizal P.
and Azka Ubaidillah (Politeknik Statistika STIS). Submission guidelines:
<https://journal.r-project.org/submissions.html>.

## Files

| File | Content |
|---|---|
| `fastsae.Rmd` | The article (`rjtools::rjournal_article`); renders to HTML and PDF |
| `fastsae.bib` | References |
| `motivation-letter/` | Motivation letter |
| `RJournal.sty`, `RJwrapper.tex` | Style and wrapper used by the PDF output |

The article computes its tables and figures from the stored benchmark results, so it
renders in a few minutes:

| Result | Script | Stored in |
|---|---|---|
| Agreement with sae and emdi | `benchmarks/validation/agreement_reference.R` | `inst/extdata/agreement_reference.rds` |
| Frequentist timings (fastsae, sae, emdi on the same data) | `benchmarks/bench_frequentist.R` (calls `bench_frequentist_child.R`) | `inst/extdata/{eblup,seblup,steblup}_benchmark.rds`, `frequentist_benchmark_meta.rds` |
| Beta timings | `benchmarks/bench_beta_tipsae.R`, `bench_spatial_beta.R`, `bench_spatio_temporal_beta.R` | `inst/extdata/{beta,spatial_beta,spatio_temporal_beta}_benchmark.rds` |
| fastsae vs tipsae estimates | `benchmarks/bench_beta_concordance.R` | `inst/extdata/beta_concordance_n1000.rds` |
| Estimation engines | `benchmarks/bench_hb_area_engines.R` | `inst/extdata/hb_engine_benchmark.rds` |
| Gaussian HB, fastsae vs hbsae | `benchmarks/bench_hb_normal.R` | `inst/extdata/hb_normal_benchmark.rds` |
| Design-based simulation | `benchmarks/sim_mc_finite_pop_d500.R` | `benchmarks/output/mc_design_based_D500_R200.rds` |

The frequentist timings run every cell in its own R process; run them on an otherwise idle
machine (about two hours, most of it `sae::eblupSTFH()` at 500 and 1,000 areas). The
design-based simulation takes about an hour with 5 workers of 2 cores each.

## Build and check

Run from this directory (`rjtools::initial_check_article()` reads stdin through pandoc, so
give it an empty stdin when run non-interactively):

```sh
Rscript -e 'rmarkdown::render("fastsae.Rmd", output_format = "rjtools::rjournal_web_article")'
Rscript -e 'rmarkdown::render("fastsae.Rmd", output_format = "rjtools::rjournal_pdf_article")'
```

The article needs fastsae, INLA, tipsae (for the example data), sf, spdep, ggplot2,
patchwork and kableExtra. It reads the stored results from `data/` when that folder exists
(the submission folder) and from `../inst/extdata/` and `../benchmarks/output/` otherwise.

## Submission folder and zip

```sh
Rscript rjournal/tools/build_submission.R   # from the package root
```

writes `rjournal/submission/` and `rjournal/fastsae-submission.zip` (both git-ignored): the
sources, the rendered article, the stored results in `data/`, the scripts that produced them
in `scripts/`, the motivation letter (md and PDF) and `_Rpackages.txt`. The article is
rendered inside that folder, so a successful build shows that it is self-contained. Then
check it:

```sh
cd rjournal/submission
Rscript -e 'options(repos = c(CRAN = "https://cloud.r-project.org")); library(rjtools);
  for (f in c("check_filenames", "check_structure", "check_unnecessary_files",
              "check_cover_letter", "check_abstract", "check_pkg_label", "check_bib_doi",
              "check_csl", "check_date", "check_section", "check_folder_structure",
              "check_packages_available")) get(f)(".");
  check_title(".", ignore = "fastsae"); check_proposed_pkg("fastsae")' < /dev/null
```

`initial_check_article()` of rjtools 1.0.18.1 stops in `check_spelling()`, which looks for a
`\section*{References}` that the rjtools template does not produce, so the checks are run one
by one and the spelling with `hunspell::hunspell(readLines("fastsae.tex"), format = "latex")`.
`check_title()` needs `ignore = "fastsae"` for the lower-case package name. The hidden marker
file that `check_structure()` reports is not put in the zip.

## Before submitting

- fastsae 1.0.0 must be on CRAN (a requirement of the journal); CRAN has 0.1.0, which lacks
  the HB functions the article describes. The journal also weighs time on CRAN and release
  history, so expect the editors to look at it.
- Set `date` in the YAML header to the submission date (`check_date()` compares it with the
  current date) and rebuild.
- The frequentist timings, the engine benchmark and the design-based simulation were run on
  2026-10-24/26, before the restart of the SFH/STFH variance estimation on a grid of rho
  (2026-11-02); the agreement table was re-run on 2026-12-10 with identical results. Re-run
  the timing scripts on an idle machine and `benchmarks/update_benchmark_docs.R` for final
  numbers.
