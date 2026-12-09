---
output: pdf_document
fontsize: 12pt
---

\thispagestyle{empty}
\today

Editor   
The R Journal  
\bigskip

Dear Editors,
\bigskip

Please consider our article titled "fastsae: Frequentist and Bayesian Small Area Estimation in R" for publication in The R Journal.

The article introduces the R package `fastsae`, which brings the main area-level and unit-level small area estimation models used in official statistics together in one interface. Its frequentist part implements the Fay-Herriot model, its spatial and spatio-temporal extensions, and the unit-level and two-fold models with analytical and bootstrap mean squared errors, in compiled code that scales to thousands of areas. Its hierarchical Bayes part fits area-level models with eight likelihoods and unit-level and two-fold models with three, with spatial, temporal and space-time effects, either by integrated nested Laplace approximations or by Hamiltonian Monte Carlo in JAX through the same call, with the dispersion of each area fixed by the sampling variance of its direct estimate and with default priors that are documented together with the simulations behind them. A test for spatial correlation, benchmarking with the mean squared error of the benchmarked estimates, reliability classification, covariate selection and maps complete the workflow, and accept the output of every model.

The article focuses on the software: its design (one calling convention and one S3 result class for all models, interchangeable estimation engines, few hard dependencies), its implementation (sparse and block-structured computations without dense inverses of the marginal covariance matrix, thread-independent parallel bootstrap), and its limitations. It shows that the estimates agree with sae and emdi to rounding error where they use the same method, compares runtimes with sae, emdi and tipsae on the same data, reports a design-based simulation, and illustrates a complete workflow with poverty data. The benchmark scripts are in the package repository; the article computes its tables and figures from their stored results, which are included in the submission, and renders in a few minutes.

The package has been on CRAN since September 2026, is developed openly on GitHub (https://github.com/ridsonap/fastsae) with continuous integration, issue tracking and a documentation website with English and Indonesian articles, and has a test suite of about 500 tests that check estimated values, including the agreement with the reference packages. The HB functions use INLA, which is open source but not on CRAN; it is a suggested dependency, and the frequentist and post-estimation functions do not need it.

We believe the article will interest researchers and practitioners in official statistics and survey methodology who need small area estimates in production.

\bigskip
\bigskip

Regards,

Ridson Al Farizal P.  
Department of Computational Statistics  
Politeknik Statistika STIS  
Jl. Otto Iskandardinata No. 64C  
Jakarta Timur 13330, Indonesia  
alfrzlp@gmail.com

Azka Ubaidillah  
Department of Statistics  
Politeknik Statistika STIS  
Jl. Otto Iskandardinata No. 64C  
Jakarta Timur 13330, Indonesia  
azka@stis.ac.id
