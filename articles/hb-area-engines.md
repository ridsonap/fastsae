# hb_area() Engines: INLA vs JAX (CPU, Apple GPU, CUDA) vs tipsae

[`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
can be estimated by two engines:

- **[`inla_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)**
  (default): integrated nested Laplace approximation with
  [INLA](https://www.r-inla.org).
- **[`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)**:
  full MCMC with NumPyro’s No-U-Turn sampler on
  [JAX](https://jax.readthedocs.io). It runs on the CPU, on an NVIDIA
  GPU (`device = "cuda"`) or on the GPU of Apple silicon
  (`device = "metal"`).

The INLA times on this page were measured in INLA’s default `"compact"`
mode. Since fastsae 1.0.0, Gaussian models are fitted in INLA’s
`"classic"` mode, which is more accurate for them (see the Engines
section of
[`?hb_area`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md))
and took about the same time in our checks; the other families still use
the compact mode.

This page compares the speed of both engines, on the CPU and on a GPU,
and how closely their estimates agree. The comparison uses spatial
area-level models. For the Beta model it also includes the
[tipsae](https://CRAN.R-project.org/package=tipsae) package, which fits
the same model by MCMC in Stan.

> **NVIDIA GPU (CUDA) results pending.** They will be added here. They
> can be reproduced with the notebooks linked at the end of this page.

## Setup

**Models.**

- **Data:** a regular grid of $`D`$ cells with queen adjacency,
  simulated by
  `sim_area_data(D = n, W = W, n_unsampled = 0, seed = 42 + n)`.
- **Gaussian:** `hb_area(y_gaussian ~ x1 + x2, spatial = "besag")`, a
  Fay-Herriot model with an intrinsic CAR (Besag) area effect.
- **Beta:**
  `hb_area(y_beta ~ x1 + x2, family = "beta", spatial = "besag")`.
  tipsae fits it with
  `fit_sae(likelihood = "beta", spatial_error = TRUE)`, which also uses
  an ICAR effect.

tipsae is run for the Beta model only, up to $`D = 2,500`$.

| Machine | CPU | GPU | Software | Date |
|:---|:---|:---|:---|:---|
| Apple M4 | Apple M4 (10 cores, 16 GB RAM) | Apple M4 | R 4.6.1; fastsae 1.0.0; INLA 26.8.7; tipsae 1.0.3; jax 0.5.0, jaxlib 0.5.0, jax-metal 0.1.1, numpyro 0.19.0 | 2026-10-24 |

Each engine runs in a separate R process, because JAX fixes its device
at the first fit of a session. Every fit is run 2 times on the same
data. The first run includes JAX compilation; the tables and figure show
the faster, warm run (the explorer can also show the first run). JAX
uses the
[`jax_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
defaults (2 chains × 1,000 draws after 500 warmup), and tipsae uses its
own defaults. The code is in
[`benchmarks/bench_hb_area_engines.R`](https://github.com/ridsonap/fastsae/blob/main/benchmarks/bench_hb_area_engines.R).

**Comparing machines.** Times measured on different machines are not
comparable with each other. The ratios within one machine are: GPU vs
CPU, and INLA vs tipsae.

## Computation time

Pick a model, a machine and the timing to show. Hover over a point for
the time, the device and the R-hat of the fit.

Computation time

How much faster is INLA

Static figure (all machines)

![Warm computation time (log scales). Lower is faster. One row per
machine.](hb-area-engines_files/figure-html/time-plot-1.png)

Warm computation time (log scales). Lower is faster. One row per
machine.

| Machine | Model | D | INLA | JAX CPU | JAX GPU | GPU vs CPU | tipsae | INLA vs tipsae |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|
| Apple M4 | Gaussian | 100 | 0.7 s | 4.5 s | 136 s (metal) | 30.3x slower | \- | \- |
| Apple M4 | Gaussian | 500 | 3.1 s | 32 s | 245 s (metal) | 7.5x slower | \- | \- |
| Apple M4 | Gaussian | 1,000 | 0.8 s | 93 s | 377 s (metal) | 4.1x slower | \- | \- |
| Apple M4 | Gaussian | 2,500 | 1.4 s | 841 s | 725 s (metal) | **1.2x faster** | \- | \- |
| Apple M4 | Beta | 100 | 2.6 s | 24 s | 221 s (metal) | 9.2x slower | 67 s | 26x faster |
| Apple M4 | Beta | 500 | 3.1 s | 146 s | 281 s (metal) | 1.9x slower | 152 s | 49x faster |
| Apple M4 | Beta | 1,000 | 3.7 s | 374 s | 376 s (metal) | 1.0x slower | 235 s | 63x faster |
| Apple M4 | Beta | 2,500 | 6.3 s | 1,269 s | 819 s (metal) | **1.5x faster** | 620 s | 98x faster |

The results:

- **INLA is the fastest engine at every size.** It does not sample. For
  example, on Apple M4 the spatial Gaussian model at $`D = 2,500`$ takes
  1.4 s.
- **tipsae.** At $`D = 2,500`$ on Apple M4, tipsae takes 620 s for the
  spatial Beta model, INLA takes 6.3 s (98x faster), and JAX on the CPU
  takes 1,269 s. So the JAX engine on the CPU is faster than tipsae up
  to $`D = 500`$ (up to 2.8x), but slower at larger $`D`$ (at
  $`D = 2,500`$ it takes 2.0x the time of tipsae).
- **The JAX engine’s time grows quickly with $`D`$ for spatial models.**
  It represents the ICAR effect through the eigenvectors of the
  $`D \times D`$ graph Laplacian. Computing them costs $`O(D^3)`$ once,
  and each gradient evaluation then costs $`O(D^2)`$. Dense matrix work
  of this kind is where a GPU helps.
- **CPU or GPU?** On Apple M4 (Metal): the GPU is faster from
  $`D = 2,500`$ for the Gaussian model, and the GPU is faster from
  $`D = 2,500`$ for the Beta model. The GPU has a fixed cost per fit (on
  Metal, every pass through NUTS’ tree-building loop waits for the GPU
  and the CPU to synchronise), so it pays off only once $`D`$ is large.
  `jax_engine(device = "auto")` uses CUDA when an NVIDIA GPU is present
  and the CPU otherwise, including on macOS.

## Agreement of the estimates

Every engine is compared with INLA on the same machine and data. `cor`
is the correlation of the posterior means, `max |diff|` is the largest
absolute difference between them, and `sd ratio` is the median ratio of
the posterior standard deviations (engine / INLA).

| Machine  | Model    | Engine    | D     | cor    | max \|diff\| | sd ratio |
|:---------|:---------|:----------|:------|:-------|-------------:|:---------|
| Apple M4 | Gaussian | JAX CPU   | 100   | 1.0000 |       0.0088 | 1.000    |
| Apple M4 | Gaussian | JAX CPU   | 500   | 1.0000 |       0.0200 | 1.000    |
| Apple M4 | Gaussian | JAX CPU   | 1,000 | 1.0000 |       0.0150 | 1.000    |
| Apple M4 | Gaussian | JAX CPU   | 2,500 | 1.0000 |       0.0200 | 0.999    |
| Apple M4 | Gaussian | JAX Metal | 100   | 1.0000 |       0.0098 | 0.998    |
| Apple M4 | Gaussian | JAX Metal | 500   | 1.0000 |       0.0140 | 0.998    |
| Apple M4 | Gaussian | JAX Metal | 1,000 | 1.0000 |       0.0190 | 1.000    |
| Apple M4 | Gaussian | JAX Metal | 2,500 | 1.0000 |       0.0180 | 0.999    |
| Apple M4 | Beta     | JAX CPU   | 100   | 0.9999 |       0.0140 | 1.014    |
| Apple M4 | Beta     | JAX CPU   | 500   | 0.9999 |       0.0160 | 1.016    |
| Apple M4 | Beta     | JAX CPU   | 1,000 | 0.9999 |       0.0140 | 1.013    |
| Apple M4 | Beta     | JAX CPU   | 2,500 | 0.9999 |       0.0150 | 1.014    |
| Apple M4 | Beta     | JAX Metal | 100   | 0.9999 |       0.0140 | 1.022    |
| Apple M4 | Beta     | JAX Metal | 500   | 0.9999 |       0.0150 | 1.017    |
| Apple M4 | Beta     | JAX Metal | 1,000 | 0.9999 |       0.0140 | 1.014    |
| Apple M4 | Beta     | JAX Metal | 2,500 | 0.9999 |       0.0160 | 1.013    |
| Apple M4 | Beta     | tipsae    | 100   | 0.9865 |       0.3200 | 1.068    |
| Apple M4 | Beta     | tipsae    | 500   | 0.9983 |       0.0640 | 1.039    |
| Apple M4 | Beta     | tipsae    | 1,000 | 0.9982 |       0.0580 | 1.038    |
| Apple M4 | Beta     | tipsae    | 2,500 | 0.9976 |       0.0910 | 1.035    |

- **JAX engines.** On every device, the posterior means agree with INLA
  with correlations of at least 0.9999, and the same holds across
  devices. The GPU evaluates floating-point operations in a different
  order from the CPU, so the chains differ slightly, but they give the
  same estimates.
- **tipsae.** tipsae agrees with INLA with correlations of at least
  0.986. Its posterior standard deviations are different (median ratio
  1.03 to 1.07), probably because the two packages use different priors.
- **Convergence.** Over all JAX fits, the largest split R-hat is 1.016.
  For tipsae it is 3.710 (at $`D = 100`$ on Apple M4), above the usual
  1.05 threshold, so its default run length is not quite enough there.

## Extended Beta: JAX only

`family = "extbeta"` fits the Extended Beta model of De Nicolò, Fabrizi
and Gardini (2024), the `likelihood = "ExtBeta"` model of tipsae, for
proportions whose direct estimates may be 0 or 1 (for instance a poverty
rate in an area where every sampled household is poor, or none is). Such
estimates are treated as censored: their probabilities depend on the
mean $`\mu_d`$, the number of sampled households $`m_d`$ and one
parameter $`\lambda`$ for the dependence between households. The Beta
part takes its precision from the effective sample size,
$`\phi_d = n_d - 1`$.

``` r

fit <- hb_area(y ~ x1 + x2, data = d, family = "extbeta",
               trials = "n_eff", households = "m",
               engine = jax_engine())
fit$lambda                     # dependence between households
fit$df_hb[, c("hb", "mu", "p0", "p1")]
```

INLA has no such likelihood, and the support of $`\lambda`$ depends on
the means of all sampled areas, so
[`inla_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
stops with an error. On five simulated data sets of 60 areas, the
posterior means agreed with tipsae within 0.006 (0.06 posterior SD of
tipsae) and $`\lambda`$ within 0.001 when both use the prior of tipsae
on $`\lambda`$ (`benchmarks/validation/extbeta_tipsae.R`).
[`hb_area()`](https://ridsonap.is-a.dev/fastsae/reference/hb_area.md)
uses the uniform prior of the paper instead; it moves the estimates by
at most 0.008 (0.18 SD), and in a simulation the two priors were equally
accurate (`benchmarks/validation/extbeta_lambda_prior.R`).

## Zero-inflated binomial: JAX only

`family = "zib"` fits a zero-inflated binomial model (Lambert, 1992;
Hall, 2000) for proportions with many direct estimates of 0, such as
extreme poverty by district. An area is a structural zero (no case in
its population) with probability $`\pi_d`$; otherwise its effective
number of cases $`y_d n_d`$ is binomial with probability $`p_d`$. The
model formula and the random effects give $`\mathrm{logit}(p_d)`$, and
`zi_formula` gives $`\mathrm{logit}(\pi_d)`$ (`~ 1` by default). The
area estimate is $`\theta_d = (1 - s_d) p_d`$, with the structural-zero
indicator $`s_d`$ drawn in each posterior draw given the data: an area
with a positive direct estimate is never a structural zero.

``` r

fit <- hb_area(y ~ x1 + x2, data = d, family = "zib",
               trials = "n_eff", zi_formula = ~ urban,
               spatial = "bym2", W = W, engine = jax_engine())
fit$zi_estcoef                 # coefficients of logit(pi)
fit$df_hb[, c("hb", "p", "pi", "prob_struct")]
```

With small samples, structural zeros and sampling zeros (no eligible
household in the sample) are only weakly told apart. On five simulated
data sets of 100 areas *without* structural zeros (45-54% zeros), the
posterior mean of $`\pi`$ was 0.04-0.19, the estimates of the zero areas
were 3-20% lower than with `family = "binomial"`, the RMSE up to 22%
higher and the 95% coverage 0.79-0.97 against 0.91-0.97
(`benchmarks/validation/zib_sampling_zeros.R`). Use the model when
structural zeros are plausible, and compare it with the binomial fit.
INLA’s zero-inflated binomial likelihoods take whole numbers of cases
and trials and a constant $`\pi`$, so
[`inla_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
stops with an error. On five simulated data sets of 80 areas, the
posterior means agreed with the same model in Stan within 0.05 posterior
SD and the posterior SDs within 2% (`benchmarks/validation/zib_stan.R`).

## Using a GPU

``` r

# One-time setup of the Python environment (CUDA on Linux, or WSL2 on Windows; Metal on Apple silicon)
fastsae::setup_numpyro_env(device = "cuda")   # or device = "metal"

# In a new R session: request the GPU before any other JAX fit
fit <- hb_area(y ~ x1 + x2, vardir = "vardir", data = df, spatial = "besag", W = W,
               engine = jax_engine(device = "cuda"))
fit$device
```

**Metal.** jax-metal does not implement two operations used by NumPyro’s
NUTS sampler: the bit count `popcnt`, and some `lax.cond` statements
with constant outputs. With `device = "metal"`, fastsae replaces both
with equivalent operations and samples the chains sequentially. If a
model still cannot be compiled on Metal, the fit falls back to the CPU
with a warning.

**Reproduce the CUDA results.** Two notebooks install fastsae, INLA,
tipsae and JAX with CUDA, then run the same benchmark:

- **Kaggle** (recommended):
  [`benchmarks/kaggle/hb_area_engines_kaggle.ipynb`](https://github.com/ridsonap/fastsae/blob/main/benchmarks/kaggle/hb_area_engines_kaggle.ipynb).
  Import it into a Kaggle notebook. It is a Python notebook, because
  Kaggle gives GPUs to Python notebooks, and it installs R itself.
  Choose a GPU accelerator and turn the internet on. Then use *Save &
  Run All*, which runs the whole benchmark on Kaggle’s servers without
  the browser open.
- **Google Colab**:
  [`benchmarks/colab/hb_area_engines_colab.ipynb`](https://colab.research.google.com/github/ridsonap/fastsae/blob/main/benchmarks/colab/hb_area_engines_colab.ipynb).
  Choose an R runtime with a T4 GPU and run all cells. Keep the tab open
  until the run finishes.

**In short:**

- For most surveys (hundreds to a few thousand domains),
  [`inla_engine()`](https://ridsonap.is-a.dev/fastsae/reference/hb_engine.md)
  is the fastest choice.
- For full MCMC, the JAX engine on the CPU alone is faster than Stan via
  tipsae for small and medium $`D`$, but loses that lead as $`D`$ grows
  (see the table above).
- A GPU becomes worthwhile for the JAX engine on large spatial models.
