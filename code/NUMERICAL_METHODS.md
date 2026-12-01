# Numerical methods

## Granularity bounds

The grouped and full-panel bounds use a sample or population covariance `Sigma`.
Here `>= 0` denotes positive semidefiniteness for matrices and `<.,.>` is the
matrix inner product.

    Gamma_bar(Sigma) = max { tr D : D diagonal >= 0, Sigma - D >= 0 }
                    = min { <Y, Sigma> : Y >= 0, diag(Y) >= 1 }.

    Gamma(Sigma, S) = max { S'DS : D diagonal >= 0, Sigma - D >= 0 }
                   = min { <Y, Sigma> : Y >= 0, diag(Y) >= S o S }.

Divide by aggregate variance to express either bound as a share. The weighted
form uses the raw covariance and weights `S_i^2` in the objective.

`fast_mgp.py` solves batches of the following general form, with positive
weights `w`, an orthonormal M-by-q basis `V` and nonnegative coordinates `I`.
The granularity bounds use the full basis and all coordinates are nonnegative.

    max  w'nu  subject to  V'(Sigma - Diag(nu))V >= 0,
                          nu_i >= 0 for i in I.

## Directional bootstrap

The derivative of the grouped value in direction `H` is the minimum of `<Y,H>`
over optimal dual solutions. The bootstrap estimates this set by allowing
an excess of `delta_T * Gamma_hat` above the estimated SDP value.

    Y_hat_T = { Y >= 0 : diag(Y) >= 1, <Y, Sigma_hat> <= kappa },
    kappa = (1 + delta_T) Gamma_hat,
    delta_T = c sqrt(log(T) / T).

For fixed `c > 0`, `delta_T` tends to zero while `sqrt(T) delta_T` diverges.
With positive-definite `Sigma_hat`, the cap bounds the set because
`<Y, Sigma_hat> >= lambda_min(Sigma_hat) tr(Y)`. A cap strictly above the
optimum permits strict feasibility. The shrinking set follows Fang and
Santos (2019, Section 4.2).

`near_optimal.py` solves the equivalent dual problem.

    min { <Y,H> : Y in Y_hat_T }
      = max { 1'nu - kappa t : H + t Sigma_hat - Diag(nu) >= 0,
                              nu >= 0, t >= 0 }.

It scales each direction by its Frobenius norm and scales the covariance and
cap by the smallest eigenvalue of the covariance. The share response uses the
quotient rule, with `g_hat = Gamma_hat / a`.

    H_b = sqrt(T) (Sigma_b* - Sigma_hat),
    a = 1' Sigma_hat 1,
    D_b = min { <Y,H_b> : Y in Y_hat_T } / a
          - g_hat (1' H_b 1) / a.

## Numerical checks

For the batched bound, let `G = V'(Sigma - Diag(nu))V`, `P = V G^{-1} V'`,
and `b_i = 1/nu_i` on `I` and zero elsewhere. The barrier objective and its
first two derivatives are

    phi_mu = -w'nu / mu - log det G - sum_{i in I} log nu_i,
    gradient = -w/mu + diag(P) - b,
    Hessian = P o P + Diag(b o b).

The solver uses damped Newton steps and shrinks `mu` by 0.02 once the squared
Newton decrement is below 0.3. Default terminal barrier targets are `1e-10`
for the bound and `1e-8` for the directional solve. The terminal decrement
threshold is `1e-11`. The Monte Carlo resampling solver uses `1e-5` as its
barrier target. See `fast_mgp.py`, `near_optimal.py` and `inference_mc.py` for
solver settings and call-specific overrides.

The exact central-path gap is `(q + |I|) mu`. The relative gap is a diagnostic.
Batched solutions must also converge and pass finite-value and feasibility
checks. The directional solver checks that the covariance is finite and
positive definite before scaling. Failed directions are retried with MOSEK
when licensed, then Clarabel subject to feasibility and gap checks. Inference
stops if any direction remains unresolved. Checkpoints require matching inputs,
resampling draws and solver validation.
