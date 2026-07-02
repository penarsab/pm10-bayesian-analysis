data {
  int<lower=1> N;
  matrix[N, 4] X;
  matrix[N, 2] year_sin;
  matrix[N, 2] year_cos;
  matrix[N, 2] day_sin;
  matrix[N, 2] day_cos;
  vector[N] z_lag_centered;
  vector[N] z;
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
  real<lower=0> nu_plus;
}

transformed parameters {
  real phi;
  real<lower=2> nu;

  phi = tanh(phi_raw);
  nu = 2 + nu_plus;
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
  beta ~ normal(0, 0.3);
  a_year ~ normal(0, 0.3);
  b_year ~ normal(0, 0.3);
  c_day ~ normal(0, 0.3);
  d_day ~ normal(0, 0.3);
  phi_raw ~ normal(0, 0.5);
  sigma ~ normal(0, 0.5);
  nu_plus ~ exponential(0.1);

  z ~ student_t(nu, eta, sigma);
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
    real z_rep_n = student_t_rng(nu, eta_n, sigma);
    log_lik[n] = student_t_lpdf(z[n] | nu, eta_n, sigma);
    y_rep[n] = exp(z_rep_n);
  }
}
