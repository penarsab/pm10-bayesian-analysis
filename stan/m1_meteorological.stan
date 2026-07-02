data {
  int<lower=1> N;
  matrix[N, 4] X;
  vector<lower=0>[N] pm10;
}

parameters {
  real alpha;
  vector[4] beta;
  real<lower=0> sigma;
}

model {
  vector[N] eta;
  eta = alpha + X * beta;

  alpha ~ normal(log(30), 0.7);
  beta ~ normal(0, 0.3);
  sigma ~ normal(0, 0.5);

  pm10 ~ lognormal(eta, sigma);
}

generated quantities {
  vector[N] log_lik;
  array[N] real y_rep;

  for (n in 1:N) {
    real eta_n = alpha + X[n] * beta;
    log_lik[n] = lognormal_lpdf(pm10[n] | eta_n, sigma);
    y_rep[n] = lognormal_rng(eta_n, sigma);
  }
}
