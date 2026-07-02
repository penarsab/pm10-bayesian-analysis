data {
  int<lower=1> N;
  matrix[N, 4] X;
  matrix[N, 2] year_sin;
  matrix[N, 2] year_cos;
  matrix[N, 2] day_sin;
  matrix[N, 2] day_cos;
  vector[N] z_lag_centered;
  vector<lower=0>[N] pm10;
}

parameters {
  real alpha;
  vector[4] beta;
  vector[2] a_year;
  vector[2] b_year;
  vector[2] c_day;
  vector[2] d_day;
  real phi_raw;
  real<lower=0> sigma;
}

transformed parameters {
  real phi;
  phi = tanh(phi_raw);
}

model {
  vector[N] eta;
  eta = alpha
        + X * beta
        + year_sin * a_year
        + year_cos * b_year
        + day_sin * c_day
        + day_cos * d_day
        + phi * z_lag_centered;

  alpha ~ normal(log(30), 0.7);
  beta ~ normal(0, 0.6);
  a_year ~ normal(0, 0.3);
  b_year ~ normal(0, 0.3);
  c_day ~ normal(0, 0.3);
  d_day ~ normal(0, 0.3);
  phi_raw ~ normal(0, 0.5);
  sigma ~ normal(0, 0.5);

  pm10 ~ lognormal(eta, sigma);
}

generated quantities {
  vector[N] log_lik;
  array[N] real y_rep;

  for (n in 1:N) {
    real eta_n = alpha
                 + X[n] * beta
                 + year_sin[n] * a_year
                 + year_cos[n] * b_year
                 + day_sin[n] * c_day
                 + day_cos[n] * d_day
                 + phi * z_lag_centered[n];
    log_lik[n] = lognormal_lpdf(pm10[n] | eta_n, sigma);
    y_rep[n] = lognormal_rng(eta_n, sigma);
  }
}
