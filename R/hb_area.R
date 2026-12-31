#' Hierarchical Bayes for Area-Level Small Area Estimation
#'
#' @description
#' Estimates small area parameters using area-level Hierarchical Bayesian models
#' under various distributions (Gaussian, Binomial, Poisson, Negative Binomial, Beta, Gamma,
#' Extended Beta, Zero-Inflated Binomial)
#' and spatial random effect structures (non-spatial, BYM2, BYM, Besag/ICAR, Leroux, SAR).
#' Two estimation engines are available through \code{engine}:
#' \itemize{
#'   \item \code{\link{inla_engine}()} (default, or \code{"inla"}): Integrated Nested
#'     Laplace Approximations (\pkg{INLA}; Rue et al., 2009).
#'   \item \code{\link{jax_engine}()} (or \code{"jax"}): full MCMC with the No-U-Turn sampler
#'     of 'NumPyro' (Phan et al., 2019) on 'JAX', on the CPU, an NVIDIA GPU or the Apple silicon GPU. Needs Python
#'     with \code{jax} and \code{numpyro} through \pkg{reticulate}; see
#'     \code{\link{setup_numpyro_env}}.
#' }
#' The engine constructors hold all engine settings (priors, approximation strategy and
#' further \code{INLA::inla()} arguments for INLA; MCMC length, device and coefficient prior
#' for JAX), so \code{hb_area()} itself only describes the model.
#'
#' @section Engines:
#' Both engines return the same structure, so \code{print}, \code{summary},
#' \code{\link{benchmark_sae}}, \code{\link{diagnose}} and the other methods work
#' with either. Feature support:
#' \tabular{lcc}{
#'   \strong{Feature} \tab \strong{inla} \tab \strong{jax} \cr
#'   Families \tab all but \code{"extbeta"} and \code{"zib"} \tab all eight \cr
#'   \code{spatial} \tab all \tab all \cr
#'   \code{temporal} \tab all \tab all but \code{"rw2"} \cr
#'   \code{st_interaction} \tab all \tab all \cr
#'   Self-benchmarking \tab posterior, wfq \tab posterior; wfq (gaussian) \cr
#'   Covariates measured with error (\code{var_x}) \tab yes \tab yes \cr
#'   Horseshoe prior, Student-t random effects \tab -- \tab yes \cr
#' }
#' By default both engines use the same priors (see \code{prior_prec} of
#' \code{\link{inla_engine}()} and \code{priors} of \code{\link{jax_engine}()}), so their estimates
#' differ only by the INLA approximation and the Monte Carlo error.
#'
#' With the \code{"inla"} engine, Gaussian models and the Leroux and SAR effects of any family are
#' fitted in INLA's \code{"classic"} mode (Rue, Martino and Chopin, 2009); the other models use
#' INLA's default \code{"compact"} mode (van Niekerk et al., 2023), which leaves the linear
#' predictors out of the latent field and is designed for data-rich models. Gaussian models with
#' a \code{"type1"} to \code{"type4"} interaction and three hyperparameters (a Besag or iid area
#' effect and a random walk or iid in time) also use a grid over the hyperparameters
#' (\code{int.strategy = "grid"}); with \code{temporal = "ar1"} or a BYM, BYM2, Leroux or SAR area
#' effect the grid grows exponentially (13 minutes for 12 areas with AR(1)) and was not validated,
#' so INLA's default integration is kept. These choices rest on comparisons with long Stan runs with the
#' same model and priors (Gaussian, binomial, Poisson, beta, gamma and negative binomial; iid,
#' Besag, BYM2 and Leroux effects, and a spatial lag model, which uses the INLA latent model of
#' \code{"sar"}; RW1 in time and the four Knorr-Held interactions):
#' \itemize{
#'   \item Gaussian: compact overstated the posterior SDs by up to 18\% when the area variance was
#'     small relative to \code{vardir}; classic matched Stan (means within 0.07 posterior SD, SDs
#'     within 0.91-1.03 times) at the same speed. With an interaction both modes overstated the SDs
#'     by 6-13\%; classic with the grid matched Stan (means within 0.04 SD, SDs within 2\%) and
#'     took 5-8 times longer.
#'   \item Binomial, Poisson, beta and gamma with iid, Besag or BYM2 effects or an interaction:
#'     compact matched Stan (means within 0.16 SD, SDs within 0.95-1.08 times), and classic was
#'     much slower for many areas (beta, 2000 areas: 32 s against 1.3 s).
#'   \item Leroux and spatial lag: compact moved the Poisson posterior means by 0.12-0.15 SD; classic was
#'     within 0.03 SD.
#'   \item Negative binomial: with one count per area the overdispersion and the area effect are
#'     only weakly identified, and both modes were off (means up to 0.64 SD); the model gives a
#'     warning.
#' }
#' \code{inla_engine(inla.mode = , control.inla = )} overrides these settings. For Gaussian models
#' with a small area variance, the classic summary of that variance (\code{random_effect_var}) was
#' biased downwards, while the area estimates were accurate. The validation scripts are in the
#' package repository (\code{benchmarks/validation}).
#'
#' @section Covariates measured with error:
#' A covariate that is itself an estimate, for instance from another survey, is observed as
#' \eqn{w_{dk} = x_{dk} + \eta_{dk}}, where \eqn{x_{dk}} is its true value and
#' \eqn{\eta_{dk} \sim N(0, C_{dk})} an error with known variance \eqn{C_{dk}} (\code{var_x}),
#' independent of the sampling error of \eqn{y_d}, of the area effect and of the errors of the
#' other covariates. Used as if it were the true value, \eqn{w_{dk}} gets an attenuated
#' coefficient and every area is shrunk alike, however large its \eqn{C_{dk}}, and the
#' predictor can be worse than the direct estimate (Ybarra and Lohr, 2008). With \code{var_x}
#' the true values replace the observed ones in the linear predictor:
#' \itemize{
#'   \item \code{"structural"} (default): \eqn{x_{dk} \sim N(\mu_k, \sigma_k^2)} independently,
#'     the structural model of Bell et al. (2019) with a common mean, with
#'     \eqn{\mu_k \sim N(\bar w_k, (100 s_k)^2)} and a half-normal(\eqn{s_k}) prior on
#'     \eqn{\sigma_k}, where \eqn{\bar w_k} and \eqn{s_k} are the mean and SD of the observed
#'     values. The coefficient is that of the true covariate.
#'   \item \code{"functional"}: a flat prior on the true values (Arima, Datta and Liseo, 2015),
#'     the Bayesian counterpart of the model of Ybarra and Lohr. Integrating the true values out
#'     gives \eqn{y_d \sim N(w_d'\beta, \psi_d + \sigma_u^2 + \beta' C_d \beta)}, the regression
#'     on the observed values with a larger variance: the area estimates agree with the
#'     Ybarra-Lohr EBLUP (\code{emdi::fh(method = "me")}), but the coefficient keeps the
#'     attenuation that the moment estimator of Ybarra and Lohr removes.
#' }
#' The coefficients of these covariates get the prior of the other coefficients (with INLA
#' \code{control.fixed}, \eqn{N(0, 1000)} by default for the standardised data, see
#' \code{scale}; \code{prior_beta} of \code{jax_engine()}). A variance of 0 marks a value without error. Rows of the same domain
#' with the same observed value and variance share one true value (an estimate used in several
#' periods); every other row has its own.
#'
#' In a simulation with 60 areas (10 without a direct estimate) and 100 replicates per scenario
#' (moderate and heavy errors, skewed true values, and a mix of exact and very noisy
#' covariates; \code{benchmarks/validation/me_area_coverage.R}), the 95\% intervals of the
#' structural model covered 94-97\% of the true area means in every scenario and its RMSE was
#' the smallest, also against the Ybarra-Lohr EBLUP; the naive model covered 88.7\% of the
#' areas with noisy covariates in the mixed scenario (96.5\% of those without error). For a
#' true coefficient of 0.8, the structural estimates averaged 0.80-0.86 (their intervals
#' covered 85-97\%), the naive and functional ones 0.36-0.67 and those of Ybarra-Lohr
#' 0.79-0.95.
#'
#' With INLA, each covariate is a classical measurement error term (\code{"mec"}; Muff et al.,
#' 2015) whose coefficient is a hyperparameter, and the model is fitted in INLA's classic mode
#' (compact moved the posterior means of binomial models by up to 0.08 posterior SD against
#' Stan, classic 0.02). For the structural model, \eqn{\mu_k} and \eqn{\sigma_k} are fixed at
#' their posterior mode given the observed values, which \eqn{y} hardly informs: against Stan,
#' which integrates them out, the posterior means of the areas were within 0.03 posterior SD
#' and the SDs within 0.97-1.02 times with one such covariate (Gaussian and binomial models,
#' 30-100 areas); with two, the means were within 0.11 SD and the posterior SDs of the
#' coefficients 0.87-0.98 times those of Stan. As two more hyperparameters, \eqn{\mu_k} and
#' \eqn{\sigma_k} moved the means by up to 0.22 SD. The JAX engine samples them.
#'
#' @param formula An object of class \code{formula} specifying the fixed-effects model
#'   (e.g., \code{y ~ x1 + x2}). \code{offset()} is not supported; expected counts go in
#'   \code{exposure}.
#' @param data A \code{data.frame} containing the area-level data (one row per area, or per
#'   area and period). Areas without a direct estimate (unsampled areas) are kept as rows
#'   with \code{NA} response and their covariates; they are predicted from the model. An
#'   area with no row in \code{data} has no covariates and is not predicted.
#' @param domain Vector, column name, or one-sided formula referencing the area/domain
#'   identifier in \code{data}. If \code{NULL}, domains are numbered consecutively.
#' @param family Character string specifying the response distribution / likelihood.
#'   Options:
#'   \itemize{
#'     \item \code{"gaussian"}: Continuous response (Fay-Herriot model). If \code{vardir}
#'       is provided, sampling variances are treated as known. If \code{vardir = NULL},
#'       residual variance is estimated, with a half-normal(sd y) prior on its SD; it is
#'       then only weakly identified against the area effect.
#'     \item \code{"binomial"}: Counts or proportions. Requires \code{trials}. Proportions
#'       (all in [0, 1], at least one not a whole number) are turned into numbers of cases
#'       \eqn{y_i n_i}, without rounding. For survey-weighted proportions give effective
#'       sample sizes \eqn{n_i = n_i^{obs} / \mathrm{deff}_i} in \code{trials}: then
#'       \eqn{y_i n_i} is the effective number of cases and the binomial variance
#'       \eqn{p_i(1 - p_i)/n_i} matches the design variance of the direct estimate (Chen,
#'       Wakefield and Lumley 2014; Franco and Bell 2015). Direct estimates of 0 or 1 are
#'       kept as such. Non-integer cases or trials use INLA's \code{"xbinomial"} likelihood,
#'       which equals the binomial one on whole numbers. The design effects are not
#'       estimated by the model: the intervals are only as good as the effective sample sizes.
#'     \item \code{"poisson"}: Count response / disease rate. Supports \code{exposure}.
#'     \item \code{"nbinomial"}: Negative Binomial for overdispersed counts. If \code{vardir}
#'       is provided, the size of each area is fixed by \eqn{V_i = \mu_i + \mu_i^2/n_i} at
#'       \eqn{n_i = \hat\mu_i^2/(V_i - \hat\mu_i)} (a near-Poisson size when
#'       \eqn{V_i \le \hat\mu_i}), with \eqn{\hat\mu_i} the posterior mean of a first fit
#'       that estimates one size (so the model is fitted twice); without \code{vardir} that
#'       common size is weakly identified against the area effect (a warning).
#'     \item \code{"beta"}: Continuous proportions strictly in (0, 1). If \code{vardir}
#'       is provided, the precision of each area is fixed by
#'       \eqn{V_i = \mu_i(1 - \mu_i)/(\phi_i + 1)} at
#'       \eqn{\phi_i = \hat\mu_i(1 - \hat\mu_i)/V_i - 1} (at least 1), with \eqn{\hat\mu_i} the
#'       posterior mean of a first fit with the precision at the direct estimate
#'       \eqn{y_i} (Janicki 2020), so the model is fitted twice. If \code{trials} is
#'       provided instead, the precision is \eqn{n_i - 1} (simple random sampling; give
#'       effective sample sizes for complex designs, which gives the beta-logistic model of
#'       Liu, Lahiri and Kalton 2014); with both, \code{trials} is ignored
#'       (a warning). Without either, one precision is estimated, which is weakly
#'       identified against the area effect.
#'     \item \code{"gamma"}: Skewed positive continuous response. If \code{vardir} is
#'       provided, the precision of each area is scaled as \eqn{y_i^2 / V_i}; without it
#'       the precision is estimated from one observation per area, which is weakly
#'       identified against the area effect (a warning; with INLA the 95\% intervals
#'       covered 83-88\% of the true means in a simulation, 91-95\% with \code{vardir}).
#'     \item \code{"extbeta"}: Extended Beta model of De Nicolò, Fabrizi and Gardini (2024)
#'       for proportions in [0, 1], with \code{\link{jax_engine}()} only. Direct estimates of 0
#'       or 1 are treated as censored: with \eqn{m_i} sampled households (\code{households}),
#'       \eqn{y_i} is 0 with probability
#'       \eqn{p_{0i} = [1 + \mu_i(\lambda - 2)]^{m_i - 1} / (1 - \mu_i)^{m_i - 2}}, 1 with
#'       probability \eqn{p_{1i} = \mu_i \lambda^{m_i - 1}}, and otherwise
#'       \eqn{\mathrm{Beta}(\mu_i \phi_i, (1 - \mu_i)\phi_i)} with \eqn{\phi_i = n_i - 1} from
#'       the effective sample sizes in \code{trials} (their Eqs. 4-6); \eqn{\mathrm{logit}(\mu_i)}
#'       is the linear predictor. One parameter \eqn{\lambda}, the probability that a household
#'       is poor given that another one is, carries the dependence between households; it
#'       lies in \eqn{[\lambda_L, 1]}, \eqn{\lambda_L = \max\{0, \max_i (2\mu_i - 1)/\mu_i\}} over
#'       the sampled areas, and \eqn{\lambda = \mu_i} means independent households. The area
#'       parameter \code{hb} is \eqn{\theta_i = (1 - p_{0i} - p_{1i})\mu_i + p_{1i}} (their
#'       Eq. 7) in sampled areas and \eqn{\mu_i} in areas without a direct estimate (their
#'       Sec. 4.1.3). The prior on \eqn{\lambda} is uniform on its support, as in the paper (Sec.
#'       4.1.1); \pkg{tipsae} 1.0.3 puts a lognormal(0, 1) truncated to (0, 1) on
#'       \eqn{(\lambda - \lambda_L)/(1 - \lambda_L)} instead. In a simulation (30 and 80 areas,
#'       \code{benchmarks/validation/extbeta_lambda_prior.R}) the two priors gave the same area
#'       estimates (RMSE within 0.001, same interval coverage) and neither estimated
#'       \eqn{\lambda} better in every scenario. Against \pkg{tipsae} with the same prior on
#'       \eqn{\lambda}, the posterior means agreed within 0.006 (0.06 posterior SD); with the
#'       uniform prior, within 0.008 (0.18 SD). \code{vardir} is not accepted
#'       (it is not defined for estimates of 0 or 1), and an area with one household cannot have
#'       an estimate strictly inside (0, 1). This is the \code{likelihood = "ExtBeta"} model of
#'       \pkg{tipsae} (De Nicolò and Gardini, 2024). INLA has no such likelihood: the bound
#'       \eqn{\lambda_L} ties every area to the means of all the others.
#'     \item \code{"zib"}: Zero-inflated binomial model (Lambert, 1992; Hall, 2000) for
#'       proportions with many direct estimates of 0, with \code{\link{jax_engine}()} only.
#'       Requires \code{trials}; proportions are turned into (effective) numbers of cases
#'       \eqn{y_i n_i} as for \code{"binomial"}, without rounding. An area is a structural
#'       zero (\eqn{s_i = 1}, no case in the population) with probability \eqn{\pi_i};
#'       otherwise its cases are binomial, extended to real \eqn{y_i} and \eqn{n_i} through
#'       the gamma function as INLA's \code{"xbinomial"}:
#'       \eqn{P(y_i = 0) = \pi_i + (1 - \pi_i)(1 - p_i)^{n_i}} and, for \eqn{y_i > 0},
#'       \eqn{(1 - \pi_i)\,\mathrm{Bin}(y_i; n_i, p_i)}. \eqn{\mathrm{logit}(p_i)} is the
#'       linear predictor with all the random effects; \eqn{\mathrm{logit}(\pi_i)} is
#'       given by \code{zi_formula}. The area parameter \code{hb} is
#'       \eqn{\theta_i = (1 - s_i) p_i}: in each posterior draw \eqn{s_i} is drawn from its
#'       distribution given the data, with probability
#'       \eqn{\pi_i / P(y_i = 0)} for a direct estimate of 0, 0 for a positive one, and
#'       \eqn{\pi_i} in areas without a direct estimate (draws from \code{seed} of the
#'       engine). Its posterior can therefore have mass at 0. The intercept of
#'       \code{zi_formula} has a Logistic(0, 1) prior (a uniform prior on \eqn{\pi} when it is
#'       the only term; for its covariates at their means with \code{scale = TRUE}), the other
#'       coefficients N(0, 2.5^2) for the standardized covariates (for the covariates as they
#'       are with \code{scale = FALSE}).
#'       With small samples, structural and sampling zeros (no eligible unit in the sample)
#'       are only weakly told apart: on data without structural zeros (5 simulated data sets
#'       of 100 areas, 45-54\% zeros, \code{benchmarks/validation/zib_sampling_zeros.R}) the
#'       posterior mean of \eqn{\pi} was 0.04-0.19, the estimates of the zero areas 3-20\%
#'       lower than with \code{"binomial"}, the RMSE up to 22\% higher and the 95\% coverage
#'       0.79-0.97 (binomial 0.91-0.97). Use it when structural zeros are plausible, and
#'       compare with the binomial fit. Without any direct estimate of 0, \eqn{\pi} follows
#'       its prior (a warning).
#'       The linear predictor of \eqn{p_i} is bounded to [-20, 20], not the [-8, 8] of the
#'       binomial family, so rare outcomes (\eqn{p_i} below 0.03\%) are not cut off.
#'       \code{vardir} is not accepted. INLA's zero-inflated binomial likelihoods need whole
#'       numbers of cases and trials and a constant \eqn{\pi}, so \code{inla_engine()}
#'       stops with an error. Against the same model in Stan (5 simulated data sets of 80
#'       areas, \code{benchmarks/validation/zib_stan.R}) the posterior means of
#'       \eqn{\theta_i} agreed within 0.05 posterior SD and the posterior SDs within 2\%.
#'   }
#' @param spatial Character string specifying the spatial random effect structure:
#'   \itemize{
#'     \item \code{"none"}: Non-spatial IID area random intercept (default).
#'     \item \code{"bym2"}: Scaled Besag-York-Mollié 2 model (Riebler et al., 2016),
#'       decomposing area variance into spatial (\eqn{\phi}) and unstructured components.
#'     \item \code{"bym"}: Classic Besag-York-Mollié (1991) model.
#'     \item \code{"besag"}: Intrinsic Conditional Autoregressive (ICAR) model.
#'     \item \code{"generic1"}: Leroux spatial autoregressive model.
#'     \item \code{"sar"}: Simultaneous autoregressive (SAR) area effect,
#'       \eqn{\eta = X\beta + u}, \eqn{u = (I - \rho W)^{-1}\epsilon},
#'       \eqn{\epsilon \sim N(0, \sigma^2 I)}: the model of \code{\link{eblup_sfh}}
#'       (Petrucci and Salvati, 2006), with \eqn{\rho} uniform on \eqn{|\rho| \le 0.999}.
#'       With INLA it is the \code{"slm"} latent model with a zero covariate matrix, so that
#'       only \eqn{\epsilon} is filtered. Not combinable with the \code{"type3"},
#'       \code{"type4"} and \code{"separable"} interactions, which are CAR fields.
#'   }
#' @param W Proximity or spatial adjacency matrix. Can be a square \code{matrix},
#'   \code{Matrix}, or \code{spdep} \code{nb} or \code{listw} object. Dimensions must
#'   match the total number of domains in \code{data}. Required when \code{spatial != "none"}.
#'   The CAR models (\code{"besag"}, \code{"bym"}, \code{"bym2"}, \code{"leroux"}) use only the
#'   neighbourhood pattern \code{W > 0}, not the weights: give a neighbourhood graph (for
#'   example \code{create_weights(method = "queen")} or \code{"knn"}). A dense matrix such as
#'   distance-decay weights becomes a nearly complete graph and gives a warning. \code{"sar"}
#'   uses the weights, row-standardised (as \code{\link{eblup_sfh}} expects).
#' @param vardir Vector, column name, or formula specifying the sampling variances of the
#'   direct estimator (for \code{family = "gaussian"}, \code{"beta"}, \code{"gamma"} or
#'   \code{"nbinomial"}).
#' @param trials Vector, column name, or formula specifying sample sizes / total trials
#'   per area (for \code{family = "binomial"}, \code{"zib"}, \code{"beta"} or \code{"extbeta"}); effective
#'   sample sizes (sample size divided by the design effect) need not be whole numbers.
#' @param exposure Vector, column name, or formula specifying expected counts or population
#'   exposure offsets (for \code{family = "poisson"} or \code{"nbinomial"}). They must be finite
#'   and positive for every area with a count; areas without one may have \code{NA}.
#' @param households Vector, column name, or formula specifying the number of sampled
#'   households (clusters) of each area, for \code{family = "extbeta"} only (required there):
#'   whole numbers of at least 1. Areas without a direct estimate may have \code{NA}.
#' @param zi_formula One-sided formula for the logit of the structural-zero probability
#'   \eqn{\pi_i} of \code{family = "zib"} (used by that family only). \code{NULL} (default)
#'   means \code{~ 1}, one probability for all areas; e.g. \code{~ urban} lets it depend on
#'   an area covariate. Its covariates must be complete in every row of \code{data},
#'   including areas without a direct estimate. They are taken as measured without error,
#'   also when they appear in \code{var_x}.
#' @param var_x Optional variances of the errors of covariates measured with error, for
#'   instance the squared standard errors of covariates that are themselves survey estimates:
#'   a vector or list named by the covariates, each element a column name, one-sided formula
#'   or numeric vector (one value per row of \code{data}), e.g. \code{var_x = c(x1 = "var_x1")}.
#'   The covariates must enter \code{formula} as main effects, not transformed or in
#'   interactions, and must not be constant. A variance of 0 marks a value without error.
#'   See the section Covariates measured with error.
#' @param me_model Model of the true values of the covariates in \code{var_x}:
#'   \code{"structural"} (default) or \code{"functional"}; see the section Covariates measured
#'   with error.
#' @param engine Estimation engine: \code{\link{inla_engine}()} or \code{\link{jax_engine}()},
#'   or the strings \code{"inla"} (default) and \code{"jax"} for their default settings.
#'   See the Engines section.
#' @param scale Logical. If \code{TRUE} (default), the model is fitted to the response divided by
#'   its standard deviation (\code{family = "gaussian"} only; the sampling variances accordingly) and to the
#'   columns of the design matrix divided by theirs, and all results are returned in the units
#'   of the data, so they do not depend on those units (rupiah or millions of rupiah, a
#'   proportion or a percentage). \code{FALSE} fits the data as they are. See the section Units
#'   of the data.
#' @param time Vector, column name, or one-sided formula referencing the time period
#'   identifier in \code{data} (e.g. \code{time = "year"} or \code{~year}). Required
#'   when \code{temporal != "none"}.
#' @param temporal Character string specifying the temporal random effect structure:
#'   \itemize{
#'     \item \code{"none"}: No temporal random effect (default cross-sectional model).
#'     \item \code{"rw1"}: First-order random walk across time periods.
#'     \item \code{"rw2"}: Second-order random walk across time periods.
#'     \item \code{"ar1"}: First-order autoregressive process across time periods.
#'     \item \code{"iid"}: Unstructured independent time effects.
#'   }
#'   With \code{engine = jax_engine()}, the \code{"rw1"} and \code{"ar1"} effects sum to zero over
#'   the periods (\code{"ar1"} only when the model has an intercept), so the intercept is the
#'   mean level: over a few periods the level of an AR(1) effect otherwise trades off against
#'   the intercept and NUTS diverges. INLA fits \code{"ar1"} without this constraint, so the
#'   intercepts of the two engines differ by the mean of the time effects.
#' @param st_interaction Character string specifying the spatio-temporal structure. All but
#'   \code{"none"} need a time effect (\code{temporal} and \code{time}):
#'   \itemize{
#'     \item \code{"none"}: Additive main spatial and temporal effects (default).
#'     \item \code{"domain-specific"}: Domain-specific temporal random walk / AR(1) dynamics with
#'       shared variance parameter (directly corresponds to the \pkg{tipsae} spatio-temporal model).
#'       Not available with \code{temporal = "rw2"}: without a common trend, the linear trend of
#'       a domain without direct estimates has a flat prior; use \code{"type2"}.
#'     \item \code{"separable"}: Grouped dynamic spatial field evolving over time via AR(1)
#'       (corresponds to classical Spatio-Temporal Fay-Herriot models, Marhuenda et al. 2013).
#'       Only \code{temporal = "ar1"} or \code{"iid"}: with a random walk in time every domain's
#'       level in the field has a flat prior, as the field has no spatial main effect; use
#'       \code{"type4"}.
#'     \item \code{"type1"}: Knorr-Held (2000) Type I interaction (unstructured space \eqn{\times} unstructured time).
#'     \item \code{"type2"}: Knorr-Held Type II interaction (unstructured space \eqn{\times} structured time):
#'       an independent \code{temporal} process for each domain.
#'     \item \code{"type3"}: Knorr-Held Type III interaction (structured space \eqn{\times} unstructured time):
#'       an independent ICAR field for each period.
#'     \item \code{"type4"}: Knorr-Held Type IV interaction (structured space \eqn{\times} structured time):
#'       an ICAR field evolving over time with the \code{temporal} structure.
#'   }
#'   The \code{"type*"} options add the interaction to the main spatial and temporal
#'   effects. \code{"type3"} and \code{"type4"} need a structured \code{spatial} effect
#'   (\code{"bym2"}, \code{"bym"}, \code{"besag"} or \code{"leroux"}); with INLA the interaction
#'   is an ICAR (\code{"besag"}) field on the graph of \code{W}. With \code{temporal = "rw1"} or
#'   \code{"rw2"}, the type IV interaction (and type II with \code{"rw2"}) uses the scaled
#'   Kronecker structure with all the identifiability constraints of Knorr-Held (2000): sums over
#'   the domains are 0 in every period, and sums over the periods (and, for \code{"rw2"}, linear
#'   trends) are 0 in every domain. INLA's default constraints leave the latter out; with them
#'   alone, a domain without direct estimates had a posterior SD of 36-58 (other domains about
#'   0.4).
#' @param self_benchmark Logical. If \code{TRUE}, the weighted aggregate of the area
#'   estimates is made to match the direct survey aggregate or \code{benchmark_target}; see
#'   \code{benchmark_method}.
#' @param benchmark_method How self-benchmarking is done when \code{self_benchmark = TRUE}:
#'   \code{"posterior"} (default) benchmarks every posterior draw of the area parameters
#'   (an additive shift for \code{"gaussian"}, a common shift on the logit scale for
#'   \code{"binomial"} and \code{"beta"}, a common ratio for \code{"poisson"},
#'   \code{"nbinomial"} and \code{"gamma"}), so the constraint holds exactly for the posterior
#'   mean and the reported SD / credible intervals refer to the benchmarked estimator (Bayesian
#'   benchmarking, cf. Datta et al., 2011). \code{"wfq"} uses the augmented-covariate approach of
#'   Wang, Fuller and Qu (2008), which is exact only for the linear Gaussian EBLUP; for the HB
#'   models it holds only approximately (non-flat prior on the coefficients, integration over
#'   the hyperparameters) and not at all for non-Gaussian likelihoods. With INLA,
#'   posterior draws need the package \pkg{sn} (used by
#'   \code{INLA::inla.posterior.sample()}); without it \code{"wfq"} is used with a warning.
#' @param benchmark_weight Optional vector, column name, or one-sided formula referencing the domain
#'   benchmarking weights in \code{data} (e.g. population sizes or shares). Defaults to equal weights.
#' @param benchmark_target Optional numeric scalar or named vector specifying fixed aggregate
#'   benchmark target(s). If \code{NULL} (default), calibrates to the weighted aggregate of the direct estimates.
#'   With \code{benchmark_group}, names are matched to the groups, and every group with sampled
#'   areas needs a target; without names, one value applies to every group and several follow
#'   the order in which the groups appear in \code{data}.
#' @param benchmark_group Optional vector, column name, or one-sided formula referencing the
#'   grouping / stratum column in \code{data} (e.g. province) for group-specific self-benchmarking.
#' @param print_result Logical. If \code{TRUE} (default), prints a summary of results.
#'
#' @returns An object of class \code{c("fastsae_hb_area", "fastsae_hb", "fastsae")} containing:
#' \itemize{
#'   \item \code{df_hb}: Data frame with domain estimates, including \code{domain},
#'     \code{time} (if specified), the direct estimate \code{y} on the scale of \code{hb} (a
#'     proportion for the binomial family, a rate per unit exposure for counts with
#'     \code{exposure}; the fitted numbers of cases or counts are in \code{cases} or
#'     \code{count}), predicted \code{hb}, linear predictor \code{linear_pred},
#'     posterior standard deviation \code{sd}, \code{mse} (the posterior variance
#'     \eqn{sd^2}, named as in the EBLUP results; it is not a frequentist MSE), relative error
#'     \code{rse} (\%),
#'     95\% credible interval (\code{ci_lower}, \code{ci_upper}), and \code{random_effect}.
#'     With \code{vardir}, also \code{vardir} and, for the beta and gamma families, the
#'     \code{precision} of each area the model was fitted with. For \code{family = "extbeta"},
#'     also \code{trials}, \code{precision} (\eqn{n_i - 1}), \code{households}, the posterior
#'     means of \eqn{\mu_i} (\code{mu}) and of the probabilities of a direct estimate of 0
#'     and 1 (\code{p0}, \code{p1}; \code{NA} in areas without a direct estimate).
#'     For \code{family = "zib"}, as for \code{"binomial"}, \code{trials}, \code{cases} and
#'     \code{estimated_total}, and the posterior means of the binomial probability
#'     \code{p}, of the structural-zero probability \code{pi} and of the probability that the
#'     area is a structural zero given the data, \code{prob_struct} (0 where the direct
#'     estimate is above 0, \code{pi} where there is none); \code{linear_pred} is
#'     \eqn{\mathrm{logit}(p_i)}.
#'   \item \code{estcoef}: Data frame of estimated regression coefficients.
#'   \item \code{zi_estcoef}: For \code{family = "zib"}, the coefficients of
#'     \code{zi_formula} on the logit scale of \eqn{\pi_i}, in the layout of \code{estcoef}
#'     (also in \code{mcmc_diagnostics} as \code{zi_<term>}); \code{NULL} otherwise.
#'   \item \code{hyperpar}: Data frame of hyperparameter posterior estimates.
#'   \item \code{random_effect_var}: Posterior mean of the area random effect variance (see
#'     the Engines section on its accuracy when the variance is small).
#'   \item \code{random_effect_var_time}: Estimated temporal random effect variance (if temporal).
#'   \item \code{random_effect_var_st}: Posterior mean of the variance of the
#'     \code{"type1"} to \code{"type4"} space-time interaction (the inverse precision of its
#'     INLA term, \eqn{\sigma^2_{st}} of the JAX engine), \code{NULL} without one. With
#'     the JAX engine it is also reported for \code{"domain-specific"} and
#'     \code{"separable"}, which that engine fits as an interaction added to the main
#'     effects; with INLA these two have no separate interaction term.
#'   \item \code{phi}: Estimated spatial variance proportion (for BYM2) or spatial autocorrelation.
#'   \item \code{rho_time}: Estimated temporal autocorrelation parameter (for AR1).
#'   \item \code{lambda}: Posterior mean of the dependence parameter \eqn{\lambda} of the
#'     Extended Beta model (\code{family = "extbeta"}), \code{NULL} otherwise.
#'   \item \code{measurement_error}: With \code{var_x}, a list with the \code{model}, the
#'     \code{covariates} measured with error and, for the structural model, the mean
#'     \code{mu_x} and variance \code{sigma2_x} of their true values; \code{NULL} otherwise.
#'     The coefficients of these covariates are in \code{estcoef} with the others.
#'   \item \code{goodness}: Model fit metrics (DIC, WAIC, Marginal Log-Likelihood).
#'   \item \code{family}: Response family used.
#'   \item \code{spatial}: Spatial model type used.
#'   \item \code{temporal}: Temporal model type used.
#'   \item \code{st_interaction}: Spatio-temporal interaction type used.
#'   \item \code{self_benchmark}: Logical indicating whether self-benchmarking was active.
#'   \item \code{benchmark_summary}: Summary table of benchmark calibration (if self-benchmarking).
#'   \item \code{scaling}: The scales of \code{scale = TRUE}: \code{y} (the standard deviation of
#'     the response, 1 for the other families) and \code{x} (one per column of the design
#'     matrix without the intercept); all 1 with \code{scale = FALSE}.
#'   \item \code{fit}: Fitted model object (\code{inla}, or the list returned by the
#'     Python backend for the JAX engine). With \code{scale = TRUE} the summaries, marginals and
#'     criteria of an \code{inla} object are in the units of the data as well, but \code{.args},
#'     \code{mode}, \code{model.matrix} and \code{misc} (from which
#'     \code{INLA::inla.posterior.sample()} draws) are those of the scaled model.
#'   \item \code{engine}: Name of the estimation engine (\code{"inla"} or \code{"jax"});
#'     \code{engine_spec} holds its settings (\code{\link{inla_engine}()} or
#'     \code{\link{jax_engine}()} object).
#'   \item \code{draws}, \code{rhat_max}, \code{device}, \code{elapsed_seconds}: With the
#'     JAX engine, the posterior draws of the area parameters (rows of \code{df_hb}
#'     by draws), the largest split R-hat (\code{convergence} is \code{rhat_max < 1.05}), the
#'     JAX device and the sampling time.
#'   \item \code{call}: Matched function call.
#' }
#'
#' @section Units of the data:
#' With \code{scale = TRUE}, the response of a Gaussian model is divided by \eqn{s_y}, the
#' standard deviation of the observed direct estimates (and \code{vardir} by \eqn{s_y^2}), and
#' column \eqn{j} of the design matrix by \eqn{s_j}, its standard deviation over the areas with a
#' direct estimate; a column with two values, such as a dummy, is divided by the difference
#' between them (1 for a 0/1 dummy; Gelman et al., 2008, also let binary inputs differ by 1). The other families have no scale of the response to remove: proportions and counts
#' have no unit, and a unit of a gamma response only moves the intercept. The covariates are not
#' centred, except by \code{jax_engine()} when their mean is more than 10 standard deviations
#' from 0 (such as calendar years): its nearly flat prior on the intercept, unlike the flat one of
#' INLA, would otherwise shrink their coefficients. Everything is returned in the units of the
#' data.
#'
#' Two things depend on the units otherwise:
#' \itemize{
#'   \item INLA starts the search for the mode at a log precision of 4 (a standard deviation of
#'     0.14) for every random effect. With a response in rupiah it did not find the area
#'     variance: \eqn{\sigma_u^2} came out near 0 and the 95\% intervals covered none of the true
#'     means, in 30 of 50 simulated data sets without a warning, while the same data in millions
#'     of rupiah gave the results of the EBLUP (\code{benchmarks/validation/units_scale.R} in the
#'     source repository).
#'   \item The default prior on the coefficients, \eqn{N(0, 1000)}. On the raw data it is
#'     informative for a covariate with a small standard deviation (a proportion) or a response in
#'     large units, and shrinks the coefficient towards 0. For the scaled data it is
#'     \eqn{\beta_j \sim N(0, 1000\, s_y^2 / s_j^2)}, the form of the default prior of
#'     'rstanarm', which is much tighter (\eqn{2.5^2} instead of 1000).
#' }
#' Priors that you set keep their meaning with \code{scale = TRUE}: \code{prior_prec},
#' \code{prior_prec_time} and \code{control.family} of \code{\link{inla_engine}()} are priors on
#' precisions in the unit of the response, and \code{control.fixed} on the coefficients of the
#' covariates as given; they are converted for the scaled model. A prior that cannot be converted
#' stops with an error that points to \code{scale = FALSE}, as do the INLA arguments
#' \code{lincomb}, \code{selection} and (Gaussian) \code{control.mode}, which refer to the model
#' in the units of the data.
#'
#' @references
#' \enumerate{
#'   \item Rao, J. N. K., and Molina, I. (2015). \emph{Small Area Estimation}. John Wiley & Sons.
#'   \item Besag, J., York, J., and Mollie, A. (1991). Bayesian image restoration, with two
#'     applications in spatial statistics. \emph{Annals of the Institute of Statistical
#'     Mathematics}, 43(1), 1-20.
#'   \item Gelman, A., Jakulin, A., Pittau, M. G., and Su, Y.-S. (2008). A weakly informative
#'     default prior distribution for logistic and other regression models. \emph{The Annals of
#'     Applied Statistics}, 2(4), 1360-1383. \doi{10.1214/08-AOAS191}
#'   \item Janicki, R. (2020). Properties of the beta regression model for small area estimation
#'     of proportions and application to estimation of poverty rates. \emph{Communications in
#'     Statistics - Theory and Methods}, 49(9), 2264-2284.
#'   \item Leroux, B. G., Lei, X., and Breslow, N. (2000). Estimation of disease rates in small
#'     areas: a new mixed model for spatial dependence. In \emph{Statistical Models in
#'     Epidemiology, the Environment, and Clinical Trials}, 135-178. Springer.
#'   \item Petrucci, A., and Salvati, N. (2006). Small area estimation for spatial correlation in
#'     watershed erosion assessment. \emph{Journal of Agricultural, Biological, and Environmental
#'     Statistics}, 11(2), 169-182.
#'   \item Wang, J., Fuller, W. A., and Qu, Y. (2008). Small area estimation under a restriction.
#'     \emph{Survey Methodology}, 34(1), 29-36.
#'   \item Chen, C., Wakefield, J., and Lumley, T. (2014). The use of sampling weights in Bayesian
#'     hierarchical models for small area estimation. \emph{Spatial and Spatio-temporal
#'     Epidemiology}, 11, 33-43.
#'   \item Liu, B., Lahiri, P., and Kalton, G. (2014). Hierarchical Bayes modeling of
#'     survey-weighted small area proportions. \emph{Survey Methodology}, 40(1), 1-13.
#'   \item Franco, C., and Bell, W. R. (2015). Borrowing information over time in binomial/logit
#'     normal models for small area estimation. \emph{Statistics in Transition new series},
#'     16(4), 563-584.
#'   \item Riebler, A., Sørbye, S. H., Simpson, D., and Rue, H. (2016). An intuitive Bayesian spatial model
#'     for disease mapping that accounts for scaling. \emph{Statistical Methods in Medical Research}, 25(4), 1145-1165.
#'   \item Marhuenda, Y., Molina, I., and Morales, D. (2013). Small area estimation with spatio-temporal Fay-Herriot models.
#'     \emph{Computational Statistics & Data Analysis}, 58, 308-325.
#'   \item De Nicolò, S., Fabrizi, E., and Gardini, A. (2024). Extended Beta models for poverty
#'     mapping. An application integrating survey and remote sensing data in Bangladesh.
#'     \emph{The Annals of Applied Statistics}, 18(4), 3229-3252. \doi{10.1214/24-AOAS1934}
#'   \item Lambert, D. (1992). Zero-inflated Poisson regression, with an application to defects
#'     in manufacturing. \emph{Technometrics}, 34(1), 1-14. \doi{10.2307/1269547}
#'   \item Hall, D. B. (2000). Zero-inflated Poisson and binomial regression with random
#'     effects: a case study. \emph{Biometrics}, 56(4), 1030-1039.
#'     \doi{10.1111/j.0006-341X.2000.01030.x}
#'   \item De Nicolò, S., and Gardini, A. (2024). The R Package tipsae: Tools for Mapping Proportions and Indicators on the Unit Interval.
#'     \emph{Journal of Statistical Software}, 108(1), 1-36.
#'   \item Phan, D., Pradhan, N., and Jankowiak, M. (2019). Composable effects for flexible and
#'     accelerated probabilistic programming in NumPyro. \emph{arXiv:1912.11554}.
#'   \item Piironen, J., and Vehtari, A. (2017). Sparsity information and regularization in the
#'     horseshoe and other shrinkage priors. \emph{Electronic Journal of Statistics}, 11(2), 5018-5051.
#'   \item Rue, H., Martino, S., and Chopin, N. (2009). Approximate Bayesian inference for latent Gaussian
#'     models by using integrated nested Laplace approximations. \emph{Journal of the Royal Statistical Society: Series B}, 71(2), 319-392.
#'   \item Knorr-Held, L. (2000). Bayesian modelling of inseparable space-time variation in disease
#'     risk. \emph{Statistics in Medicine}, 19(17-18), 2555-2567.
#'   \item van Niekerk, J., Krainski, E., Rustand, D., and Rue, H. (2023). A new avenue for Bayesian
#'     inference with INLA. \emph{Computational Statistics & Data Analysis}, 181, 107692.
#'   \item Ybarra, L. M. R., and Lohr, S. L. (2008). Small area estimation when auxiliary
#'     information is measured with error. \emph{Biometrika}, 95(4), 919-931.
#'   \item Arima, S., Datta, G. S., and Liseo, B. (2015). Bayesian estimators for small area
#'     models when auxiliary information is measured with error. \emph{Scandinavian Journal of
#'     Statistics}, 42(2), 518-529.
#'   \item Bell, W. R., Chung, H. C., Datta, G. S., and Franco, C. (2019). Measurement error in
#'     small area estimation: Functional versus structural versus naive models. \emph{Survey
#'     Methodology}, 45(1), 61-80.
#'   \item Muff, S., Riebler, A., Held, L., Rue, H., and Saner, P. (2015). Bayesian analysis of
#'     measurement error models using integrated nested Laplace approximations. \emph{Journal of
#'     the Royal Statistical Society: Series C (Applied Statistics)}, 64(2), 231-252.
#' }
#'
#' @export
#' @examples
#' \donttest{
#' if (requireNamespace("INLA", quietly = TRUE)) {
#'   library(fastsae)
#'
#'   # 1. Non-spatial Gaussian Fay-Herriot with INLA
#'   m_norm <- hb_area(
#'     y ~ x1 + x2 + x3,
#'     data = mys,
#'     vardir = "vardir",
#'     family = "gaussian"
#'   )
#'
#'   # 2. Self-benchmarking Fay-Herriot with INLA (benchmarked posterior draws); the
#'   #    sample sizes n are used only for illustration (normally population shares)
#'   m_bench <- hb_area(
#'     y ~ x1 + x2 + x3,
#'     data = mys,
#'     vardir = "vardir",
#'     self_benchmark = TRUE,
#'     benchmark_weight = "n"
#'   )
#'
#'   # 3. Spatial BYM2 Gaussian Fay-Herriot with INLA, faster approximation;
#'   #    the CAR model needs a neighbourhood graph (4 nearest centroids)
#'   W_knn <- create_weights(cbind(sim_area$x_coord, sim_area$y_coord), method = "knn", k = 4)
#'   m_bym2 <- hb_area(
#'     y ~ x1 + x2 + x3,
#'     data = mys,
#'     vardir = "vardir",
#'     family = "gaussian",
#'     spatial = "bym2",
#'     W = W_knn,
#'     engine = inla_engine(strategy = "simplified.laplace")
#'   )
#' }
#'
#' # 4. The same Fay-Herriot model by MCMC (NumPyro NUTS on JAX)
#' if (setup_numpyro_env(check_only = TRUE)) {
#'   m_jax <- hb_area(
#'     y ~ x1 + x2 + x3,
#'     data = mys,
#'     vardir = "vardir",
#'     engine = jax_engine(samples = 500, chains = 2)
#'   )
#'
#'   # 5. Extended Beta model (JAX only): proportions with direct estimates of 0 and 1,
#'   #    effective sample sizes n_eff and sampled households m (simulated here)
#'   set.seed(1)
#'   m <- sample(4:12, 40, replace = TRUE)
#'   d_eb <- data.frame(x = rnorm(40), n_eff = 2 * m, m = m)
#'   mu <- plogis(-1 + 0.8 * d_eb$x)
#'   d_eb$y <- ifelse(runif(40) < (1 - mu)^m, 0, rbeta(40, mu * (2 * m - 1), (1 - mu) * (2 * m - 1)))
#'   m_eb <- hb_area(
#'     y ~ x,
#'     data = d_eb,
#'     family = "extbeta",
#'     trials = "n_eff",
#'     households = "m",
#'     engine = jax_engine(samples = 500, chains = 2)
#'   )
#'
#'   # 6. Zero-inflated binomial (JAX only): many direct estimates of 0, some of them
#'   #    structural zeros whose probability depends on z (simulated here)
#'   set.seed(2)
#'   d_zi <- data.frame(x = rnorm(60), z = rbinom(60, 1, 0.5), n_eff = runif(60, 10, 60))
#'   struct <- rbinom(60, 1, plogis(-1.5 + 1.5 * d_zi$z))
#'   d_zi$y <- ifelse(struct == 1, 0, rbinom(60, round(d_zi$n_eff), plogis(-2.5 + 0.6 * d_zi$x)) /
#'     round(d_zi$n_eff))
#'   m_zi <- hb_area(
#'     y ~ x,
#'     data = d_zi,
#'     family = "zib",
#'     trials = "n_eff",
#'     zi_formula = ~z,
#'     engine = jax_engine(samples = 500, chains = 2)
#'   )
#'   m_zi$zi_estcoef
#' }
#' }
hb_area <- function(
  formula,
  data,
  domain = NULL,
  time = NULL,
  family = c("gaussian", "binomial", "poisson", "nbinomial", "beta", "gamma", "extbeta", "zib"),
  spatial = c("none", "bym2", "bym", "besag", "generic1", "leroux", "sar"),
  temporal = c("none", "rw1", "rw2", "ar1", "iid"),
  st_interaction = c("none", "domain-specific", "separable", "type1", "type2", "type3", "type4"),
  W = NULL,
  vardir = NULL,
  trials = NULL,
  exposure = NULL,
  households = NULL,
  zi_formula = NULL,
  var_x = NULL,
  me_model = c("structural", "functional"),
  engine = "inla",
  scale = TRUE,
  self_benchmark = FALSE,
  benchmark_weight = NULL,
  benchmark_target = NULL,
  benchmark_group = NULL,
  benchmark_method = c("posterior", "wfq"),
  print_result = TRUE
) {
  call_matched <- match.call()
  .check_flag(scale, "scale")
  benchmark_method <- match.arg(benchmark_method)
  family <- match.arg(tolower(family), choices = c("gaussian", "binomial", "poisson", "nbinomial", "beta", "gamma", "extbeta", "zib"))
  if (!is.null(households) && family != "extbeta") {
    cli::cli_abort("{.arg households} is used by {.code family = \"extbeta\"} only.")
  }
  if (!is.null(zi_formula) && family != "zib") {
    cli::cli_abort("{.arg zi_formula} is used by {.code family = \"zib\"} only.")
  }
  if (is.character(spatial) && length(spatial) == 1 && tolower(spatial) == "slm") {
    cli::cli_abort(c(
      "{.code spatial = \"slm\"} was removed in fastsae 1.0.0.",
      "i" = "Use {.code spatial = \"sar\"}, the SAR area effect of {.fn eblup_sfh}."
    ))
  }
  spatial <- match.arg(tolower(spatial), choices = c("none", "bym2", "bym", "besag", "generic1", "leroux", "sar"))
  if (spatial == "leroux") spatial <- "generic1" # same model; INLA calls it generic1
  temporal <- match.arg(tolower(temporal), choices = c("none", "rw1", "rw2", "ar1", "iid"))
  st_interaction <- match.arg(tolower(st_interaction), choices = c("none", "domain-specific", "separable", "type1", "type2", "type3", "type4"))
  # missing() is FALSE once the argument is reassigned: check before match.arg()
  if (is.null(var_x) && !missing(me_model)) {
    cli::cli_warn("{.arg me_model} is ignored without {.arg var_x}.")
  }
  me_model <- match.arg(tolower(me_model), choices = c("structural", "functional"))
  # Both engines build the interaction from the time effect; without one it was left out
  # of the model (and "separable" left out the spatial effect too)
  if (st_interaction != "none" && temporal == "none") {
    cli::cli_abort(c(
      "{.code st_interaction = \"{st_interaction}\"} needs a time effect.",
      "i" = "Give its structure in {.arg temporal} (e.g. {.code temporal = \"ar1\"}) and the periods in {.arg time}."
    ))
  }
  # A random walk in time leaves one level (rw1) or one linear trend (rw2) per domain
  # with a flat prior when nothing else carries it: the separable field has no
  # spatial main effect, and the domain-specific rw2 no common trend. A domain
  # without direct estimates then got a posterior SD of 40 or more.
  if (st_interaction == "separable" && temporal %in% c("rw1", "rw2")) {
    cli::cli_abort(c(
      "{.code st_interaction = \"separable\"} cannot be combined with {.code temporal = \"{temporal}\"}.",
      "x" = "A random walk in time gives every domain an unpenalised level in the separable field, which has no spatial main effect: domains without direct estimates cannot be predicted.",
      "i" = "Use {.code temporal = \"ar1\"} (a stationary field) or {.code st_interaction = \"type4\"} (spatial and temporal main effects plus their interaction)."
    ))
  }
  if (st_interaction == "domain-specific" && temporal == "rw2") {
    cli::cli_abort(c(
      "{.code st_interaction = \"domain-specific\"} cannot be combined with {.code temporal = \"rw2\"}.",
      "x" = "An rw2 per domain has an unpenalised linear trend in every domain and there is no common trend: domains without direct estimates cannot be predicted.",
      "i" = "Use {.code st_interaction = \"type2\"} (a common trend plus domain deviations) or {.code temporal = \"rw1\"}."
    ))
  }
  if (spatial == "sar" && st_interaction %in% c("type3", "type4", "separable")) {
    cli::cli_abort(c(
      "{.code spatial = \"sar\"} cannot be combined with {.code st_interaction = \"{st_interaction}\"}.",
      "i" = "This interaction is a CAR field on the graph of {.arg W}; use {.code spatial = \"bym2\"}, {.code \"besag\"} or {.code \"leroux\"}."
    ))
  }
  if (st_interaction %in% c("type3", "type4") && !spatial %in% c("bym2", "bym", "besag", "generic1")) {
    cli::cli_abort(c(
      "{.code st_interaction = \"{st_interaction}\"} needs a structured spatial effect.",
      "i" = "Use {.code spatial = \"bym2\"}, {.code \"bym\"}, {.code \"besag\"} or {.code \"leroux\"} with {.arg W}."
    ))
  }
  prior_sd <- .default_prior_prec(.response_or_null(formula, data), family)
  engine <- .resolve_inla_engine(
    engine, "hb_area",
    defaults = list(
      prior_prec = prior_sd,
      prior_prec_time = prior_sd,
      prior_phi = list(prior = "pc", param = c(0.5, 0.5)),
      draws = 1000L
    ),
    used = c("link", "scale_model", "prior_prec", "prior_phi", "prior_rho", "prior_prec_time", "prior_rho_time", "draws")
  )
  if (family == "extbeta" && engine$name != "jax") {
    # lambda_L = max_d (2 mu_d - 1) / mu_d ties the likelihood of every area to the
    # linear predictors of all the others, which INLA's per-observation likelihoods cannot express
    cli::cli_abort(c(
      "{.code family = \"extbeta\"} is available with {.code engine = jax_engine()} only.",
      "x" = "INLA has no Extended Beta likelihood: its correlation parameter is bounded by the means of all sampled areas.",
      "i" = "Use {.code engine = jax_engine()} (NumPyro; see {.fn setup_numpyro_env})."
    ))
  }
  if (family == "zib" && engine$name != "jax") {
    cli::cli_abort(c(
      "{.code family = \"zib\"} is available with {.code engine = jax_engine()} only.",
      "x" = "INLA's zero-inflated binomial likelihoods take whole numbers of cases and trials and one constant zero probability, not effective sample sizes or {.arg zi_formula} covariates.",
      "i" = "Use {.code engine = jax_engine()} (NumPyro; see {.fn setup_numpyro_env})."
    ))
  }
  if (engine$name == "jax") {
    .check_jax_model(
      spatial = spatial, temporal = temporal, family = family,
      self_benchmark = self_benchmark, benchmark_method = benchmark_method
    )
  } else {
    if (isTRUE(self_benchmark) && benchmark_method == "posterior" && engine$draws < 1) {
      cli::cli_abort("Posterior self-benchmarking needs {.code inla_engine(draws = )} of at least 1.")
    }
    .check_inla_link(engine$link, family)
    if (family == "nbinomial" && is.null(vardir)) {
      # With one count per area the negative binomial overdispersion and the area
      # effect both describe extra variation between areas; against Stan, INLA's
      # posterior means were off by 0.33-0.64 SD and the SDs by 0.57-1.24 times,
      # in both modes and with grid integration.
      cli::cli_warn(c(
        "With one count per area, the negative binomial overdispersion and the area random effect are only weakly identified.",
        "i" = "The size then follows its prior (half-normal(10)): in a simulation the 95% intervals covered 90-97% of the true rates when the overdispersion was real, but were too wide for nearly Poisson counts (up to 99%). Give the sampling variances in {.arg vardir}: they fix the size of each area (90-95%). A Poisson model is not an alternative: it ignores the overdispersion (68-75% coverage)."
      ))
    }
  }

  if (!is.data.frame(data)) {
    cli::cli_abort("{.arg data} must be a data frame or tibble.")
  }

  n_obs <- nrow(data)

  # 1. Extract domain & time identifiers
  if (is.null(domain)) {
    if (is.null(time)) {
      domain_vec <- seq_len(n_obs)
    } else {
      cli::cli_abort("When {.arg time} is specified, {.arg domain} must also be specified to identify domains across time periods.")
    }
  } else {
    domain_vec <- .get_variable(data, domain)
    if (is.null(time)) .check_unique_domain(domain_vec, shared_effect = TRUE)
  }

  unique_domains <- unique(domain_vec)
  n_unique_domains <- length(unique_domains)

  time_vec <- if (!is.null(time)) .get_variable(data, time) else NULL
  if (temporal != "none" && is.null(time_vec)) {
    cli::cli_abort("When {.code temporal != 'none'}, {.arg time} (time/period column) must be specified.")
  }

  unique_times <- if (!is.null(time_vec)) sort(unique(time_vec)) else NULL
  n_unique_times <- if (!is.null(unique_times)) length(unique_times) else 0

  if (temporal != "none" && n_unique_times < 2) {
    cli::cli_abort("Temporal modeling requires at least 2 distinct time periods in {.arg time}.")
  }

  # 2. Model frame & Response validation
  mf <- stats::model.frame(formula, data, na.action = stats::na.pass)
  .check_no_offset(attr(mf, "terms"), exposure = TRUE)
  y <- stats::model.response(mf)

  # Validate optional inputs
  vardir_vec <- if (!is.null(vardir)) .get_variable(data, vardir) else NULL
  trials_vec <- if (!is.null(trials)) .get_variable(data, trials) else NULL
  exposure_vec <- if (!is.null(exposure)) .get_variable(data, exposure) else NULL
  households_vec <- if (!is.null(households)) .get_variable(data, households) else NULL

  # A transformed response such as log(y): the models below read a column of the data
  if (length(formula) == 3 && !is.name(formula[[2]])) {
    data$..y.. <- as.numeric(y)
    formula[[2]] <- quote(..y..)
  }
  response_var <- all.vars(formula)[1]

  if (family == "beta" && !is.null(vardir_vec) && !is.null(trials_vec)) {
    cli::cli_warn(c(
      "{.arg trials} is ignored for {.code family = 'beta'} when {.arg vardir} is given.",
      "i" = "The precision of each area comes from {.arg vardir}; give {.arg trials} alone to use the sample sizes (simple random sampling)."
    ))
  }

  if (family %in% c("binomial", "zib")) {
    if (is.null(trials_vec)) {
      cli::cli_abort("For {.code family = '{family}'}, {.arg trials} (sample sizes / total trials per area) must be specified.")
    }
    # Proportions become (effective) numbers of cases y * trials, not rounded
    y <- .binomial_cases(y, trials_vec, if (is.null(time_vec)) "area" else "observation")$y
    data[[response_var]] <- y
  }

  if (family == "extbeta") {
    .check_extbeta_inputs(y, vardir_vec, trials_vec, households_vec)
  }
  zi_X <- if (family == "zib") .zib_design(zi_formula, data, y, vardir_vec) else NULL

  if (family == "gamma") {
    y_non_na <- y[!is.na(y)]
    if (any(y_non_na <= 0, na.rm = TRUE)) {
      cli::cli_abort("For {.code family = 'gamma'}, response {.arg y} must be strictly positive (> 0).")
    }
  }
  if (family == "gamma" && is.null(vardir)) {
    # Without vardir the gamma precision is estimated from one observation per area
    # and trades off against the area effect, so it follows its prior (median estimates
    # 8-13 with half-normal(10) for true shapes 5-100, benchmarks/validation/gamma_shape_prior.R).
    # With vardir the 95% intervals covered 92-94% (benchmarks/validation/dispersion_vardir.R).
    cli::cli_warn(c(
      "With one observation per area and no {.arg vardir}, the gamma precision and the area random effect are only weakly identified.",
      "i" = "The precision then follows its prior (half-normal(10)): in a simulation the 95% intervals covered 92-100% of the true means, but were too wide for small sampling noise. Give the sampling variances in {.arg vardir}: they fix the precision of each area (92-94% coverage)."
    ))
  }

  # INLA treats a missing covariate as 0, so every row needs complete
  # covariates; the design of the sampled rows must identify beta.
  X_fixed <- stats::model.matrix(attr(mf, "terms"), mf)
  .check_covariates_na(X_fixed, "row")
  if (any(!is.na(y))) {
    .check_design(X_fixed[!is.na(y), , drop = FALSE], "sampled observations")
  }
  me <- if (!is.null(var_x)) .me_spec(var_x, me_model, formula, data, X_fixed, domain_vec) else NULL
  if (!is.null(vardir_vec) && family %in% c("gaussian", "beta", "gamma", "nbinomial")) {
    .check_vardir(y, vardir_vec, if (is.null(time_vec)) "area" else "observation")
  }
  if (!is.null(exposure_vec) && family %in% c("poisson", "nbinomial")) {
    .check_positive(y, exposure_vec, "exposure", if (is.null(time_vec)) "area" else "observation")
  }

  # 3. Spatial weights handling
  W_obj <- NULL
  if (spatial != "none") {
    if (is.null(W) && inherits(data, "sf")) {
      cli::cli_alert_info("Argument {.arg W} not provided; automatically constructing binary spatial adjacency matrix from {.cls sf} polygon geometry.")
      W <- create_weights(data, method = "queen", style = "B")
    }
    W_obj <- .convert_spatial_weights(W, n_domains = n_unique_domains, spatial = spatial, domain_names = unique_domains)
  }

  # 4. Self-benchmarking setup (Wang, Fuller, and Qu, 2008)
  sb_info <- NULL
  # Posterior benchmarking draws with INLA::inla.posterior.sample(), which needs
  # the package 'sn'; without it fall back to WFQ
  if (isTRUE(self_benchmark) && benchmark_method == "posterior" && engine$name == "inla" && !.has_sn()) {
    cli::cli_warn(c(
      "Package {.pkg sn} (needed by {.fn INLA::inla.posterior.sample}) is not installed; using {.code benchmark_method = \"wfq\"} instead.",
      "i" = "Install it with {.code install.packages(\"sn\")} for posterior benchmarking."
    ))
    benchmark_method <- "wfq"
  }
  if (isTRUE(self_benchmark)) {
    # Direct estimates on the scale of the area parameter (the scale of `hb`):
    # proportions for binomial, rates per unit exposure for counts. The
    # benchmark targets are computed from these.
    y_direct <- y
    if (benchmark_method == "posterior") {
      if (family %in% c("binomial", "zib")) {
        y_direct <- y / trials_vec
      } else if (family %in% c("poisson", "nbinomial") && !is.null(exposure_vec)) {
        y_direct <- y / exposure_vec
      }
    }
    sb_info <- .setup_self_benchmark(
      data = data,
      formula = formula,
      y = y_direct,
      vardir = vardir_vec,
      weight = benchmark_weight,
      target = benchmark_target,
      group = benchmark_group
    )
    if (benchmark_method == "wfq") {
      data <- sb_info$data_aug
      formula <- sb_info$formula_aug
    }
    sb_info$method <- benchmark_method
  }

  # --------------------------------------------------------------------------
  # Route estimation: NumPyro/JAX MCMC or INLA
  # --------------------------------------------------------------------------
  if (engine$name == "jax") {
    out <- .fit_jax_area(
      formula = formula,
      data = data,
      y = y,
      domain = domain_vec,
      time = time_vec,
      family = family,
      spatial = spatial,
      temporal = temporal,
      st_interaction = st_interaction,
      W_obj = W_obj,
      vardir = vardir_vec,
      trials = trials_vec,
      exposure = exposure_vec,
      households = households_vec,
      zi_X = zi_X,
      me = me,
      engine = engine,
      scale = scale,
      sb_info = sb_info,
      benchmark_weight = benchmark_weight,
      benchmark_target = benchmark_target,
      benchmark_group = benchmark_group,
      call = call_matched
    )
  } else {
    .check_inla_installed()

    out <- do.call(.fit_inla_area, quote = TRUE, c(
      list(
        formula = formula,
        data = data,
        y = y,
        domain = domain_vec,
        time = time_vec,
        family = family,
        spatial = spatial,
        temporal = temporal,
        st_interaction = st_interaction,
        W_obj = W_obj,
        vardir = vardir_vec,
        trials = trials_vec,
        exposure = exposure_vec,
        me = me,
        scale_xy = scale,
        strategy = engine$strategy,
        link = engine$link,
        scale_model = engine$scale_model,
        prior_prec = engine$prior_prec,
        prior_phi = engine$prior_phi,
        prior_rho = engine$prior_rho,
        prior_prec_time = engine$prior_prec_time,
        prior_rho_time = engine$prior_rho_time,
        sb_info = sb_info,
        benchmark_weight = benchmark_weight,
        benchmark_target = benchmark_target,
        benchmark_group = benchmark_group,
        benchmark_draws = engine$draws,
        benchmark_seed = engine$seed,
        call = call_matched
      ),
      engine$inla_args
    ))
  }

  out$engine <- engine$name
  out$engine_spec <- engine
  out$W <- W

  if (print_result) {
    print(out)
  }

  return(out)
}

#' Internal worker to fit area-level model via INLA
#' @noRd
.fit_inla_area <- function(
  formula,
  data,
  y,
  domain,
  time = NULL,
  family,
  spatial = "none",
  temporal = "none",
  st_interaction = "none",
  W_obj = NULL,
  vardir = NULL,
  trials = NULL,
  exposure = NULL,
  me = NULL,
  scale_xy = TRUE,
  strategy = "laplace",
  link = NULL,
  scale_model = TRUE,
  prior_prec = list(prior = "pc.prec", param = c(1, 0.01)),
  prior_phi = list(prior = "pc", param = c(0.5, 0.5)),
  prior_rho = NULL,
  prior_prec_time = NULL,
  prior_rho_time = NULL,
  sb_info = NULL,
  benchmark_weight = NULL,
  benchmark_target = NULL,
  benchmark_group = NULL,
  benchmark_draws = 1000,
  benchmark_seed = 1L,
  call = NULL,
  ...
) {
  # Respect CRAN limits and prevent inla.mclapply / OpenMP from exceeding core limits
  chk_cores <- tolower(Sys.getenv("_R_CHECK_LIMIT_CORES_", ""))
  is_cran_check <- (nzchar(chk_cores) && (chk_cores != "false")) || nzchar(Sys.getenv("_R_CHECK_PACKAGE_NAME_", ""))

  if (is_cran_check) {
    old_mc <- getOption("mc.cores")
    options(mc.cores = 1L)
    on.exit(options(mc.cores = old_mc), add = TRUE)

    old_inla_threads <- tryCatch(INLA::inla.getOption("num.threads"), error = function(e) NULL)
    if (!is.null(old_inla_threads)) {
      INLA::inla.setOption("num.threads", "1:1")
      on.exit(INLA::inla.setOption("num.threads", old_inla_threads), add = TRUE)
    }
  }

  n_obs <- nrow(data)

  unique_domains <- unique(domain)
  n_domains <- length(unique_domains)
  domain_id <- as.integer(factor(domain, levels = unique_domains))

  inla_data <- data
  inla_data$..domain_id.. <- domain_id
  inla_data$..obs_id.. <- seq_len(n_obs)

  unique_times <- NULL
  n_times <- 1
  time_id <- NULL
  if (!is.null(time)) {
    unique_times <- sort(unique(time))
    n_times <- length(unique_times)
    time_id <- as.integer(factor(time, levels = unique_times))
    inla_data$..time_id.. <- time_id
    inla_data$..time_id2.. <- time_id
  }
  inla_data$..domain_id2.. <- domain_id

  # Map family name to INLA family
  inla_family <- switch(family,
    "gaussian"  = "gaussian",
    "binomial"  = .inla_binomial_family(.binomial_non_integer(y, trials)),
    "poisson"   = "poisson",
    "nbinomial" = "nbinomial",
    "beta"      = "beta",
    "gamma"     = "gamma",
    "gaussian"
  )

  # Construct INLA formula with random effect; covariates measured with error
  # enter through their 'mec' terms below, not as fixed effects
  response_var <- all.vars(formula)[1]
  terms_fixed <- setdiff(attr(stats::terms(formula), "term.labels"), me$cov)

  rho_range <- NULL

  # Units of the response and the covariates; the priors below are given in the unit of the
  # response and enter the formula converted (`y` stays in the unit of the data).
  # WFQ self-benchmarking: diffuse fixed-effects prior so the augmented covariate is not shrunk
  mf_fit <- stats::model.frame(formula, data, na.action = stats::na.pass)
  X_fit <- stats::model.matrix(attr(mf_fit, "terms"), mf_fit)
  sc <- .hb_scaling(scale_xy, y, X_fit, family)
  design <- .inla_design(scale_xy, X_fit, sc, skip = me$cov)
  .check_scaled_inla_args(list(...), sc, design)
  fixed_str <- .inla_fixed_str(formula, if (scale_xy) design$cols else terms_fixed)
  control_fixed <- list(...)$control.fixed
  if (is.null(control_fixed) && identical(sb_info$method, "wfq")) {
    control_fixed <- .scale_control_fixed(list(mean = 0), sc, design, prec = 1e-6)
    control_fixed[c("mean.intercept", "prec.intercept")] <- list(0, 1e-4)
    if (!scale_xy) control_fixed$prec <- 1e-6
  } else {
    control_fixed <- .scale_control_fixed(control_fixed, sc, design)
  }
  prior_prec <- .scale_prec_prior(prior_prec, sc$y, "prior_prec")

  # Setup temporal prior hyperparameters
  if (is.null(prior_prec_time)) {
    prior_prec_time <- list(prior = "pc.prec", param = c(1, 0.01))
  }
  prior_prec_time <- .scale_prec_prior(prior_prec_time, sc$y, "prior_prec_time")
  hyper_time <- list(prec = prior_prec_time)
  if (temporal == "ar1" && !is.null(prior_rho_time)) {
    hyper_time$rho <- prior_rho_time
  }

  rand_terms <- c()

  # 1. Spatial random effect specification
  if (spatial == "none") {
    if (temporal == "none" || st_interaction %in% c("none", "domain-specific", "type1", "type2")) {
      rand_terms <- c(rand_terms, "f(..domain_id.., model = 'iid', hyper = list(prec = prior_prec))")
    }
  } else if (spatial == "bym2") {
    if (st_interaction != "separable") {
      rand_terms <- c(rand_terms, paste0(
        "f(..domain_id.., model = 'bym2', graph = W_obj$graph, scale.model = ",
        scale_model,
        ", hyper = list(prec = prior_prec, phi = prior_phi))"
      ))
    }
  } else if (spatial == "bym") {
    if (st_interaction != "separable") {
      rand_terms <- c(rand_terms, paste0(
        "f(..domain_id.., model = 'bym', graph = W_obj$graph, scale.model = ",
        scale_model,
        ", hyper = list(prec.unstruct = prior_prec, prec.spatial = prior_prec))"
      ))
    }
  } else if (spatial == "besag") {
    if (st_interaction != "separable") {
      rand_terms <- c(rand_terms, paste0(
        "f(..domain_id.., model = 'besag', graph = W_obj$graph, scale.model = ",
        scale_model,
        ", hyper = list(prec = prior_prec))"
      ))
    }
  } else if (spatial == "generic1") {
    adj <- W_obj$graph
    R_mat <- diag(rowSums(adj)) - adj
    C_mat <- diag(nrow(adj)) - R_mat
    hyper_generic1 <- list(prec = prior_prec)
    if (!is.null(prior_rho)) {
      hyper_generic1$beta <- prior_rho
    } else if (!is.null(prior_phi) && !identical(prior_phi$prior, "pc")) {
      hyper_generic1$beta <- prior_phi
    } else {
      # uniform lambda, as jax_engine()
      hyper_generic1$beta <- list(prior = "logitbeta", param = c(1, 1))
    }
    if (st_interaction != "separable") {
      rand_terms <- c(rand_terms, "f(..domain_id.., model = 'generic1', Cmatrix = C_mat, hyper = hyper_generic1)")
    }
  } else if (spatial == "sar") {
    # SAR random effect of eblup_sfh(): u = (I - rho W)^{-1} eps. INLA's "slm" is
    # (I - rho W)^{-1} (X beta + eps); with a zero X only eps is filtered and the
    # covariates stay fixed effects. rho is uniform on |rho| <= 0.999, the range of
    # eblup_sfh() (W is row-standardised).
    rho_range <- c(-0.999, 0.999)
    n_sar <- nrow(W_obj$W_mat)
    args_sar <- list(
      rho.min = rho_range[1],
      rho.max = rho_range[2],
      W = Matrix::Matrix(W_obj$W_mat, sparse = TRUE),
      X = matrix(0, n_sar, 1),
      Q.beta = Matrix::Diagonal(1, 1)
    )
    hyper_sar <- list(
      prec = prior_prec,
      rho = if (!is.null(prior_rho)) prior_rho else list(prior = "logitbeta", param = c(1, 1))
    )
    rand_terms <- c(rand_terms, "f(..domain_id.., model = 'slm', args.slm = args_sar, hyper = hyper_sar)")

  }

  # 2. Temporal & Space-Time random effect specification
  if (temporal != "none") {
    scale_model_time <- if (temporal %in% c("rw1", "rw2")) paste0(", scale.model = ", scale_model) else ""

    if (st_interaction == "none") {
      # Additive temporal main effect
      rand_terms <- c(rand_terms, paste0(
        "f(..time_id.., model = '", temporal, "'", scale_model_time, ", hyper = hyper_time)"
      ))
    } else if (st_interaction == "domain-specific") {
      # Domain-specific temporal dynamics (directly corresponds to tipsae)
      rand_terms <- c(rand_terms, paste0(
        "f(..time_id.., model = '", temporal, "', group = ..domain_id.., control.group = list(model = 'iid')",
        scale_model_time, ", hyper = hyper_time)"
      ))
    } else if (st_interaction == "separable") {
      # Dynamic spatial field evolving over time
      if (spatial == "bym2") {
        rand_terms <- c(rand_terms, paste0(
          "f(..domain_id.., model = 'bym2', graph = W_obj$graph, group = ..time_id.., control.group = list(model = '",
          temporal, "'), scale.model = ", scale_model, ", hyper = list(prec = prior_prec, phi = prior_phi))"
        ))
      } else if (spatial == "besag") {
        rand_terms <- c(rand_terms, paste0(
          "f(..domain_id.., model = 'besag', graph = W_obj$graph, group = ..time_id.., control.group = list(model = '",
          temporal, "'), scale.model = ", scale_model, ", hyper = list(prec = prior_prec))"
        ))
      } else if (spatial == "bym") {
        rand_terms <- c(rand_terms, paste0(
          "f(..domain_id.., model = 'bym', graph = W_obj$graph, group = ..time_id.., control.group = list(model = '",
          temporal, "'), scale.model = ", scale_model, ", hyper = list(prec.unstruct = prior_prec, prec.spatial = prior_prec))"
        ))
      } else if (spatial == "generic1") {
        # Grouped generic1 needs a non-negative diagonal of Cmatrix (I - R has not);
        # besagproper2 is the same Leroux model, Q = tau((1 - lambda) I + lambda R)
        hyper_leroux <- list(prec = prior_prec)
        if (!is.null(hyper_generic1$beta)) hyper_leroux$lambda <- hyper_generic1$beta
        rand_terms <- c(rand_terms, paste0(
          "f(..domain_id.., model = 'besagproper2', graph = W_obj$graph, group = ..time_id.., control.group = list(model = '",
          temporal, "'), hyper = hyper_leroux)"
        ))
      } else {
        rand_terms <- c(rand_terms, paste0(
          "f(..domain_id.., model = 'iid', group = ..time_id.., control.group = list(model = '",
          temporal, "'), hyper = list(prec = prior_prec))"
        ))
      }
    } else if (st_interaction == "type1") {
      rand_terms <- c(rand_terms, paste0(
        "f(..time_id.., model = '", temporal, "'", scale_model_time, ", hyper = hyper_time)"
      ))
      rand_terms <- c(rand_terms, "f(..obs_id.., model = 'iid', hyper = list(prec = prior_prec))")
    } else if (st_interaction %in% c("type2", "type3", "type4")) {
      # Knorr-Held (2000) interactions: main effects plus a space-time term on
      # copies of the indices (INLA allows each covariate in one f() only)
      rand_terms <- c(rand_terms, paste0(
        "f(..time_id.., model = '", temporal, "'", scale_model_time, ", hyper = hyper_time)"
      ))
      # With a random walk in time, type IV (and type II with rw2) is a generic0
      # term with all Knorr-Held (2000) constraints (see .st_generic0())
      st_g0 <- .st_generic0(st_interaction, temporal,
        domain_id = domain_id, time_id = time_id,
        n_domains = n_domains, n_times = n_times, graph = W_obj$graph,
        scale_model = scale_model
      )
      if (!is.null(st_g0)) {
        inla_data$..st_id2.. <- st_g0$index
        rand_terms <- c(rand_terms, paste0(
          "f(..st_id2.., model = 'generic0', Cmatrix = st_g0$Cmatrix, rankdef = st_g0$rankdef, ",
          "constr = FALSE, extraconstr = st_g0$extraconstr, hyper = ",
          if (st_interaction == "type2") "hyper_time)" else "list(prec = prior_prec))"
        ))
      } else if (st_interaction == "type2") {
        # unstructured space x structured time: one temporal process per domain
        rand_terms <- c(rand_terms, paste0(
          "f(..time_id2.., model = '", temporal, "', group = ..domain_id.., control.group = list(model = 'iid')",
          scale_model_time, ", hyper = hyper_time)"
        ))
      } else {
        # structured space (ICAR) x unstructured (type3) or structured (type4) time
        group_model <- if (st_interaction == "type3") "iid" else temporal
        group_extra <- if (group_model %in% c("rw1", "rw2")) {
          paste0(", scale.model = ", scale_model)
        } else if (group_model == "ar1" && !is.null(prior_rho_time)) {
          ", hyper = list(rho = prior_rho_time)"
        } else {
          ""
        }
        rand_terms <- c(rand_terms, paste0(
          "f(..domain_id2.., model = 'besag', graph = W_obj$graph, scale.model = ", scale_model,
          ", group = ..time_id.., control.group = list(model = '", group_model, "'", group_extra,
          "), hyper = list(prec = prior_prec))"
        ))
      }
    }
  }

  inla_data[names(design$data)] <- design$data

  # 3. Covariates measured with error (see .me_inla_terms()); their coefficients
  # get the prior of the other coefficients (control.fixed, WFQ's diffuse one)
  me_inla <- NULL
  if (!is.null(me)) {
    me_inla <- .me_inla_terms(me,
      y = y / sc$y, X = X_fit, family = family,
      trials = trials, exposure = exposure, link = .check_inla_link(link, family),
      control_fixed = control_fixed
    )
    for (k in seq_along(me_inla$terms)) {
      inla_data[[me_inla$terms[[k]]$index]] <- me_inla$terms[[k]]$x
      rand_terms <- c(rand_terms, sprintf(
        "f(%s, model = 'mec', values = me_inla$terms[[%d]]$values, scale = me_inla$terms[[%d]]$scale, hyper = me_inla$terms[[%d]]$hyper)",
        me_inla$terms[[k]]$index, k, k, k
      ))
    }
  }

  inla_formula_str <- paste(response_var, "~", fixed_str, "+", paste(rand_terms, collapse = " + "))

  inla_formula <- stats::as.formula(inla_formula_str)

  # INLA controls
  control_compute <- list(
    dic = TRUE,
    waic = TRUE,
    cpo = TRUE,
    mlik = TRUE,
    config = TRUE
  )

  # Predictor control: compute fitted values on original scale
  control_predictor <- list(compute = TRUE, link = 1)

  # INLA strategy control
  control_inla <- list(strategy = strategy)
  # Gaussian models with a Knorr-Held interaction: INLA's default integration over
  # the three precisions overstated posterior SDs by 6-13% against Stan (posterior
  # means off by up to 0.33 SD) in both modes; a grid matched Stan (<= 0.04 SD,
  # SDs within 2%), about 5-8 times slower. The grid grows exponentially with the
  # number of hyperparameters (ar1 or a two-parameter spatial effect add one or
  # two: 30 s and 13 min for 12 areas against 1 s), and only the three-precision
  # models were validated, so larger models keep INLA's default (CCD).
  # inla_engine(control.inla = ) overrides.
  if (family == "gaussian" && st_interaction %in% c("type1", "type2", "type3", "type4") &&
    .n_hyper_st(spatial, temporal, st_interaction, vardir_known = !is.null(vardir), n_me = .me_n_hyper(me)) <= 3) {
    control_inla <- c(control_inla, list(int.strategy = "grid", dz = 0.5, diff.logdens = 8))
  }

  # Family specific settings
  inla_args <- list(
    formula = inla_formula,
    family = inla_family,
    data = inla_data,
    control.compute = control_compute,
    control.predictor = control_predictor,
    control.inla = control_inla
  )
  # Gaussian models, and the Leroux and SAR effects of any family, fit in INLA's
  # "classic" mode. Against Stan, the default "compact" mode (van Niekerk et al.,
  # 2023) overstated the posterior SDs of Gaussian models by up to 18% when the
  # area variance is small relative to vardir, and moved the posterior means of
  # Poisson Leroux and spatial lag models (the "slm" latent model of "sar") by
  # 0.12-0.15 SD; classic matched Stan. For the other non-Gaussian models both
  # modes matched Stan, and classic was much slower for many areas (beta,
  # n = 2000: 32 s against 1.3 s), so they keep INLA's default. Models with
  # covariates measured with error are classic too: compact moved the means of
  # binomial models by up to 0.08 SD, classic 0.02
  # (benchmarks/validation/me_area.R). inla_engine(inla.mode = ) overrides.
  # Negative binomial size: half-normal(10), as jax_engine(). With one count per area
  # the size follows its prior (median estimates 8-12 with this prior and 110-180 with
  # INLA's pc.mgamma(7) for true sizes 3-100); pc.mgamma shrinks towards Poisson and
  # ignored real overdispersion: 76-92% coverage against 90-97% for sizes 3 and 10
  # (benchmarks/validation/nb_size_prior.R).
  # Gamma precision (shape) without vardir: half-normal(10) as well. INLA's
  # loggamma(1, 0.01) put the estimate at 76-84 for true shapes 5-100 and covered
  # 52-86% for shapes 5 and 20, against 92-99% (benchmarks/validation/gamma_shape_prior.R).
  if (family %in% c("nbinomial", "gamma")) {
    inla_args$control.family <- list(hyper = list(theta = .half_normal_size(10)))
  }
  # Gaussian residual SD without vardir: half-normal(sd y), as jax_engine(). With one
  # direct estimate per area it trades off against the area effect; INLA's default
  # loggamma(1, 5e-5) on the precision put it near 0 (precision ~ 1.5e4), the means then
  # collapsed onto the direct estimates and the 95% intervals covered 0-4% of the true
  # means, against 94-97% in every unit of y (benchmarks/validation/likelihood_priors.R).
  # The beta precision keeps INLA's loggamma(1, 0.1), which covered as well or better
  # than half-normal(10) there; jax_engine() uses the same prior.
  if (family == "gaussian" && is.null(vardir)) {
    inla_args$control.family <- list(hyper = list(prec = .half_normal_prec(.prior_sd_scale(y))))
  }
  use_classic <- family == "gaussian" || spatial %in% c("generic1", "sar") || !is.null(me)
  if (use_classic && "inla.mode" %in% names(formals(INLA::inla))) inla_args$inla.mode <- "classic"
  # User settings (inla_engine(...)) override; control.* lists are merged
  inla_args <- utils::modifyList(inla_args, list(...))
  inla_args$control.fixed <- control_fixed

  # Respect CRAN core limits and testing environments
  if (is.null(inla_args$num.threads)) {
    chk_cores <- tolower(Sys.getenv("_R_CHECK_LIMIT_CORES_", ""))
    if ((nzchar(chk_cores) && (chk_cores != "false")) || nzchar(Sys.getenv("_R_CHECK_PACKAGE_NAME_", ""))) {
      inla_args$num.threads <- "1:1"
    }
  }

  # Gaussian with known sampling variances (Fay-Herriot)
  if (family == "gaussian" && !is.null(vardir)) {
    if (any(vardir[!is.na(y)] <= 0, na.rm = TRUE)) {
      cli::cli_abort("{.arg vardir} must be strictly positive for sampled domains.")
    }
    inla_args$scale <- 1 / vardir
    inla_args$control.family <- list(
      hyper = list(prec = list(initial = 0, fixed = TRUE))
    )
  }

  # Beta with area-specific sampling variances or sample sizes (Janicki 2020)
  if (family == "beta") {
    if (!is.null(vardir)) {
      if (any(vardir[!is.na(y)] <= 0, na.rm = TRUE)) {
        cli::cli_abort("{.arg vardir} must be strictly positive for sampled domains.")
      }
      phi_dir <- (y * (1 - y) / vardir) - 1
      phi_dir[phi_dir < 1] <- 1
      inla_args$scale <- phi_dir
      inla_args$control.family <- list(
        hyper = list(theta = list(initial = 0, fixed = TRUE))
      )
    } else if (!is.null(trials)) {
      phi_trials <- trials - 1
      phi_trials[phi_trials < 1] <- 1
      inla_args$scale <- phi_trials
      inla_args$control.family <- list(
        hyper = list(theta = list(initial = 0, fixed = TRUE))
      )
    }
  }

  # Gamma with area-specific sampling variances or CV (Gamma SAE)
  if (family == "gamma" && !is.null(vardir)) {
    if (any(vardir[!is.na(y)] <= 0, na.rm = TRUE)) {
      cli::cli_abort("{.arg vardir} must be strictly positive for sampled domains.")
    }
    s_gamma <- rep(1, n_obs)
    idx_valid <- which(!is.na(y) & !is.na(vardir) & vardir > 0)
    s_gamma[idx_valid] <- (y[idx_valid]^2) / vardir[idx_valid]
    s_gamma[s_gamma <= 0 | is.na(s_gamma)] <- 1
    inla_args$scale <- s_gamma
    inla_args$control.family <- list(
      hyper = list(theta = list(initial = 0, fixed = TRUE))
    )
  }

  # Binomial with trials
  if (family == "binomial" && !is.null(trials)) {
    inla_args$Ntrials <- trials
  }

  # Poisson / Negative Binomial with exposure/offset
  if (family %in% c("poisson", "nbinomial") && !is.null(exposure)) {
    inla_args$E <- exposure
  }

  # Link function of the likelihood (canonical when link = NULL)
  link <- .check_inla_link(link, family)
  inla_args$control.family$control.link <- list(model = link)

  # Negative binomial with sampling variances, in two stages (see .nb_size_from_vardir):
  # the size of each area from the posterior mean of a first fit that estimates one size.
  # INLA variant 2: size = scale * exp(theta), with theta fixed at 0.
  if (family == "nbinomial" && !is.null(vardir)) {
    stage1 <- tryCatch(
      do.call(INLA::inla, inla_args),
      error = function(e) cli::cli_abort(c("Fitting the first stage of the negative binomial model with INLA failed.", "x" = e$message))
    )
    mu_hat <- stage1$summary.fitted.values$mean[seq_len(n_obs)] * (if (!is.null(exposure)) exposure else 1)
    inla_args$scale <- .nb_size_from_vardir(mu_hat, vardir)
    inla_args$control.family$variant <- 2
    inla_args$control.family$hyper <- list(theta = list(initial = 0, fixed = TRUE))
  }

  # Beta with sampling variances, in two stages (see .beta_phi_from_vardir): the
  # precision of each area at the posterior mean of a first fit with the plug-in precision.
  if (family == "beta" && !is.null(vardir)) {
    stage1 <- tryCatch(
      do.call(INLA::inla, inla_args),
      error = function(e) cli::cli_abort(c("Fitting the first stage of the beta model with INLA failed.", "x" = e$message))
    )
    inla_args$scale <- .beta_phi_from_vardir(stage1$summary.fitted.values$mean[seq_len(n_obs)], vardir)
  }

  # Run INLA fitting
  inla_args <- .scale_inla_args(inla_args, sc, response_var)
  fit <- tryCatch(
    do.call(INLA::inla, inla_args),
    error = function(e) {
      cli::cli_abort(c(
        "Fitting model with INLA failed.",
        "x" = e$message
      ))
    }
  )

  fit <- .unscale_inla_fit(fit, sc, design)

  # Extract formatted results
  res <- .extract_inla_results(
    fit = fit,
    data = data,
    y = y,
    domain = domain,
    time = time,
    family = family,
    spatial = spatial,
    temporal = temporal,
    st_interaction = st_interaction,
    vardir = vardir,
    trials = trials,
    exposure = exposure,
    rho_range = rho_range,
    domain_id = domain_id,
    time_id = time_id,
    unique_domains = unique_domains,
    unique_times = unique_times,
    call = call,
    beta_phi = if (family == "beta" && !is.null(vardir)) inla_args$scale,
    me = me_inla
  )
  res$scaling <- sc

  if (!is.null(sb_info)) {
    if (identical(sb_info$method, "posterior")) {
      res <- .posterior_benchmark(res, sb_info, family, n_draws = benchmark_draws, seed = benchmark_seed, link = link)
    }
    res$self_benchmark <- TRUE
    res$benchmark_method <- sb_info$method
    res$benchmark_weight <- benchmark_weight
    res$benchmark_target <- benchmark_target
    res$benchmark_group <- benchmark_group
    res$benchmark_summary <- .compute_benchmark_summary(
      unique_groups = sb_info$unique_groups,
      group_vec = sb_info$group_vec,
      w_norm = sb_info$w_norm,
      y = sb_info$original_y,
      target_vec = sb_info$target_vec,
      estimates = res$df_hb$hb
    )
    if (identical(sb_info$method, "wfq")) {
      res$df_hb$y <- sb_info$original_y
      res$df_hb <- .direct_on_hb_scale(res$df_hb, sb_info$original_y, family, trials, exposure)
      res$hb <- res$df_eblup <- res$df_hb
    }
  }

  res$link <- link

  if (inherits(data, "sf") && requireNamespace("sf", quietly = TRUE)) {
    if (!is.null(res$df_hb) && nrow(res$df_hb) == nrow(data)) {
      res$df_hb <- sf::st_set_geometry(res$df_hb, sf::st_geometry(data))
    }
  }

  return(res)
}

#' Beta precision of each area from its sampling variance
#'
#' Var(y) = mu (1 - mu) / (phi + 1) gives phi = mu (1 - mu) / vardir - 1; `mu` is the
#' posterior mean of a first fit with the plug-in precision of the direct estimate y. The
#' plug-in alone gives a model variance V mu (1 - mu) / (y (1 - y)), not V, and its 95%
#' intervals covered 81-84% for proportions near 0.08, against 90-94% in two stages
#' (30 areas; benchmarks/validation/beta_vardir_phi.R). The precision as a function of the
#' model mean inside the model (tipsae::fit_sae(type_disp = "var")) covered 93-95% but makes
#' the likelihood bimodal (a low-precision mode near 0): 11 of 240 tipsae fits had R-hat
#' above 1.05 (up to 8.7), and 13 of 240 with a NumPyro version of it. Floored at 1, as the
#' plug-in.
#' @noRd
.beta_phi_from_vardir <- function(mu, vardir) {
  phi <- mu * (1 - mu) / vardir - 1
  phi[is.na(phi) | phi < 1] <- 1
  phi
}

#' Negative binomial size of each area from its sampling variance
#'
#' Var(y) = mu + mu^2 / size gives size = mu^2 / (vardir - mu); `mu` is the posterior
#' mean count of a first fit that estimates one size. The direct count for mu is too
#' noisy: its 95% intervals covered 88-92% (30 areas, true size 10), no better than one
#' estimated size, while the two stages covered 90-95% for true sizes 3-100 with
#' median relative errors up to 25% smaller (benchmarks/validation/nb_size_prior.R).
#' Areas with vardir <= mu (no overdispersion relative to Poisson) or without vardir
#' get a near-Poisson size.
#' @noRd
.nb_size_from_vardir <- function(mu, vardir) {
  size <- rep(1e8, length(mu))
  ok <- !is.na(mu) & !is.na(vardir) & mu > 0 & vardir > mu
  size[ok] <- mu[ok]^2 / (vardir[ok] - mu[ok])
  pmin(size, 1e8)
}

#' Covariates measured with error: check `var_x` and collect the observed values
#'
#' `var_x` maps covariates of `formula` to the variances of their measurement
#' errors (a column name, one-sided formula or vector per covariate). Each must
#' enter the formula only as a numeric main effect: its true value replaces the
#' observed one in the linear predictor, which does not carry over to
#' transformations or interactions of it. Rows of the same domain with the same
#' observed value and variance share one true value (an estimate reused in
#' several periods); every other row has its own.
#' @return A list with the model, the covariate names `cov` and n x K matrices
#'   `w` (observed values), `var` (error variances) and `group` (true value of
#'   each row, numbered in order of appearance).
#' @noRd
.me_spec <- function(var_x, me_model, formula, data, X, domain) {
  if (!(is.character(var_x) || is.list(var_x)) || length(var_x) == 0) {
    cli::cli_abort("{.arg var_x} must be a named character vector or a named list, e.g. {.code var_x = c(x1 = \"var_x1\")}.")
  }
  cov <- names(var_x)
  if (is.null(cov) || anyNA(cov) || any(!nzchar(cov)) || anyDuplicated(cov)) {
    cli::cli_abort(c(
      "{.arg var_x} must be named by the covariates measured with error, each once.",
      "i" = "For example {.code var_x = c(x1 = \"var_x1\", x3 = \"var_x3\")}."
    ))
  }
  labels <- attr(stats::terms(formula), "term.labels")
  for (v in cov) {
    if (!v %in% labels) {
      cli::cli_abort(c(
        "{.arg var_x} names {.val {v}}, which is not a main effect of {.arg formula}.",
        "i" = "A covariate measured with error must enter the formula as it is, e.g. {.code y ~ {v} + ...}."
      ))
    }
    other <- setdiff(labels, v)
    in_other <- other[vapply(other, function(t) v %in% all.vars(str2lang(t)), logical(1))]
    if (length(in_other) > 0) {
      cli::cli_abort(c(
        "{.val {v}} is measured with error but also enters {.arg formula} through {.code {in_other}}.",
        "i" = "Its true value replaces the observed one in the main effect only; transformations and interactions of it are not supported."
      ))
    }
    if (!v %in% colnames(X)) {
      cli::cli_abort("The covariate {.val {v}} in {.arg var_x} must be numeric, not a factor or logical.")
    }
    # only possible without an intercept (.check_design()); the priors of the true
    # values, the floor of a variance of 0 and the INLA term all scale with sd(w)
    if (!isTRUE(stats::sd(X[, v]) > 0)) {
      cli::cli_abort(c(
        "The covariate {.val {v}} in {.arg var_x} has the same value in every row.",
        "i" = "A covariate measured with error has to vary; a constant one plays the part of an intercept."
      ))
    }
  }

  n <- nrow(X)
  w <- X[, cov, drop = FALSE]
  vx <- matrix(vapply(cov, function(v) {
    val <- tryCatch(.get_variable(data, var_x[[v]]),
      error = function(e) cli::cli_abort("{.arg var_x} of {.val {v}} is not valid.", parent = e)
    )
    if (!is.numeric(val) || length(val) != n) {
      cli::cli_abort("{.arg var_x} of {.val {v}} must be numeric with one value per row of {.arg data}.")
    }
    bad <- which(!is.finite(val) | val < 0)
    if (length(bad) > 0) {
      cli::cli_abort(c(
        "{.arg var_x} of {.val {v}} must be finite and non-negative in every row (0 for a value without error).",
        "x" = "It is missing, infinite or negative in {length(bad)} row{?s}: {.val {utils::head(bad, 10)}}."
      ))
    }
    as.numeric(val)
  }, numeric(n)), nrow = n, dimnames = list(NULL, cov))

  # %a prints a double exactly, so only identical values share a key
  did <- match(domain, unique(domain))
  group <- matrix(vapply(seq_along(cov), function(k) {
    key <- sprintf("%d %a %a", did, w[, k], vx[, k])
    match(key, unique(key))
  }, integer(n)), nrow = n, dimnames = list(NULL, cov))

  list(model = me_model, cov = cov, w = w, var = vx, group = group)
}

#' Number of hyperparameters the INLA measurement error terms add: the
#' coefficient of each covariate (the other parameters are fixed, see
#' .me_inla_terms())
#' @noRd
.me_n_hyper <- function(me) {
  if (is.null(me)) {
    return(0L)
  }
  length(me$cov)
}

#' Check the inputs of family = "extbeta"
#'
#' The Extended Beta model (De Nicolo, Fabrizi and Gardini, 2024) needs the
#' effective sample size (`trials`, Beta precision trials - 1) and the number of
#' sampled households (`households`) of every sampled domain. Direct estimates
#' may be 0 or 1; a domain with one household cannot have one strictly inside
#' (0, 1), as p0 + p1 = 1 there.
#' @noRd
.check_extbeta_inputs <- function(y, vardir, trials, households) {
  if (!is.null(vardir)) {
    cli::cli_abort(c(
      "{.arg vardir} cannot be used with {.code family = \"extbeta\"}.",
      "i" = "Give the effective sample sizes in {.arg trials}: the Beta precision of each domain is {.code trials - 1}. A sampling variance is not available for direct estimates equal to 0 or 1."
    ))
  }
  if (is.null(trials)) {
    cli::cli_abort("{.code family = \"extbeta\"} needs {.arg trials}, the effective sample size of each domain.")
  }
  if (is.null(households)) {
    cli::cli_abort("{.code family = \"extbeta\"} needs {.arg households}, the number of sampled households of each domain.")
  }
  if (!is.numeric(trials) || !is.numeric(households)) {
    cli::cli_abort("{.arg trials} and {.arg households} must be numeric.")
  }
  obs <- !is.na(y)
  if (!any(obs)) {
    cli::cli_abort("{.code family = \"extbeta\"} needs at least one domain with a direct estimate.")
  }
  if (any(y[obs] < 0 | y[obs] > 1)) {
    cli::cli_abort("For {.code family = \"extbeta\"}, the response must lie in [0, 1].")
  }
  bad <- obs & !(is.finite(trials) & trials > 0)
  if (any(bad)) {
    cli::cli_abort("{.arg trials} must be finite and strictly positive for sampled domains ({sum(bad)} invalid).")
  }
  bad <- obs & !(is.finite(households) & households >= 1 & abs(households - round(households)) < 1e-8)
  if (any(bad)) {
    cli::cli_abort("{.arg households} must be whole numbers of at least 1 for sampled domains ({sum(bad)} invalid).")
  }
  one <- obs & households == 1 & y > 0 & y < 1
  if (any(one)) {
    cli::cli_abort(c(
      "{sum(one)} sampled domain{?s} with one household ha{?s/ve} a direct estimate strictly between 0 and 1.",
      "x" = "With one household the Extended Beta model puts all its probability on 0 and 1.",
      "i" = "{.arg households} is the number of sampled households of each domain."
    ))
  }
  invisible(NULL)
}

#' Design matrix of the zero-inflation probability of family = "zib"
#'
#' `zi_formula` is a one-sided formula (default `~ 1`, one probability for all
#' domains) evaluated on every row of `data`, so its covariates must be complete:
#' domains without a direct estimate are predicted with them. The coefficients
#' are identified by the sampled rows with a direct estimate of 0 against those
#' above 0; without any 0 the probability is informed by its prior only.
#' @noRd
.zib_design <- function(zi_formula, data, y, vardir) {
  if (!is.null(vardir)) {
    cli::cli_abort(c(
      "{.arg vardir} cannot be used with {.code family = \"zib\"}.",
      "i" = "Give the effective sample sizes in {.arg trials}: the binomial variance of each domain follows from them."
    ))
  }
  zi_formula <- zi_formula %||% ~1
  if (!inherits(zi_formula, "formula") || length(zi_formula) != 2L) {
    cli::cli_abort("{.arg zi_formula} must be a one-sided formula, such as {.code ~ 1} or {.code ~ urban}.")
  }
  mf <- stats::model.frame(zi_formula, data, na.action = stats::na.pass)
  .check_no_offset(attr(mf, "terms"), "zi_formula")
  Z <- stats::model.matrix(attr(mf, "terms"), mf)
  if (ncol(Z) == 0L) {
    cli::cli_abort("{.arg zi_formula} has no terms; use {.code ~ 1} for one zero-inflation probability.")
  }
  if (anyNA(Z) || any(!is.finite(Z))) {
    cli::cli_abort("The covariates of {.arg zi_formula} must be complete and finite in every row, including domains without a direct estimate.")
  }
  obs <- !is.na(y)
  if (any(obs) && !any(y[obs] == 0)) {
    cli::cli_warn(c(
      "No sampled domain has a direct estimate of 0: the zero-inflation probability is informed by its prior only.",
      "i" = "Use {.code family = \"binomial\"} unless structural zeros are expected."
    ))
  } else if (ncol(Z) > 1L) {
    .check_design(Z[obs, , drop = FALSE], "sampled observations of zi_formula")
  }
  Z
}
