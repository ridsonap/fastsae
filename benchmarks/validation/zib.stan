// Zero-inflated binomial area-level model with an iid area effect, the model of
// hb_area(family = "zib", engine = jax_engine()) with its default priors, for
// benchmarks/validation/zib_stan.R.
//   y_d = 0 with probability pi_d (structural zero), otherwise Binomial(n_d, p_d)
//   extended to real y_d and n_d with lgamma (effective cases and trials);
//   logit(p_d) = X_d beta + sigma_u v_d, logit(pi_d) = Z_d gamma.
// Priors: beta ~ N(0, 1000), sigma_u ~ half-normal(1); gamma[1] (intercept) ~
// Logistic(0, 1), the other gamma ~ N(0, 2.5^2).
// theta_d = (1 - s_d) p_d, s_d drawn given the data (pi_d for unsampled areas).
functions {
  real zib_lpdf(real y, real n, real eta_p, real eta_pi) {
    if (y == 0)
      return log_sum_exp(log_inv_logit(eta_pi), log1m_inv_logit(eta_pi) + n * log1m_inv_logit(eta_p));
    return log1m_inv_logit(eta_pi) + lgamma(n + 1) - lgamma(y + 1) - lgamma(n - y + 1)
           + y * log_inv_logit(eta_p) + (n - y) * log1m_inv_logit(eta_p);
  }
}
data {
  int<lower=1> N;
  array[N] int<lower=0, upper=1> obs;
  vector<lower=0>[N] y;
  vector<lower=0>[N] n;
  int<lower=1> K;
  matrix[N, K] X;
  int<lower=1> J;
  matrix[N, J] Z;   // first column: intercept
}
parameters {
  vector[K] beta;
  vector[J] gamma;
  real<lower=0> sigma_u;
  vector[N] v;
}
transformed parameters {
  vector[N] eta_p = X * beta + sigma_u * v;
  vector[N] eta_pi = Z * gamma;
}
model {
  beta ~ normal(0, sqrt(1000));
  gamma[1] ~ logistic(0, 1);
  if (J > 1) gamma[2:J] ~ normal(0, 2.5);
  sigma_u ~ normal(0, 1);
  v ~ std_normal();
  for (d in 1:N)
    if (obs[d] == 1) y[d] ~ zib(n[d], eta_p[d], eta_pi[d]);
}
generated quantities {
  vector[N] theta;
  for (d in 1:N) {
    real ps = inv_logit(eta_pi[d]);
    if (obs[d] == 1) ps = y[d] == 0 ? exp(log_inv_logit(eta_pi[d]) - zib_lpdf(y[d] | n[d], eta_p[d], eta_pi[d])) : 0;
    theta[d] = (1 - bernoulli_rng(ps)) * inv_logit(eta_p[d]);
  }
}
