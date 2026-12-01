# Atalay (2017)

`replication_elasticities.zip` is the [author's package](https://enghinatalay.github.io/)
for [AEA deposit E114149V1](https://doi.org/10.3886/E114149V1). Our code is in
`code/applications/atalay/`.

Preparation uses Stata with `hprescott` and MATLAB with Statistics and Machine
Learning Toolbox. Set `STATA` and `MATLAB` if the executables are not on PATH.
From `code/`, run:

```sh
python -m applications.atalay.prepare
python -m applications.atalay.run_atalay_epsilon
python -m applications.atalay.run_atalay_elasticity_profile
python -m applications.atalay.run_atalay_elasticity_surface
```

The benchmark uses the original direct recursion. The profiles vary material
substitution and capital/labor–materials substitution separately. The surface
varies both over a 39×51 grid for final-consumption elasticities 2/3, 0.999 and
4/3. It compares our ten-group ceiling with the deposited one-factor
`factoran_` fit on the same Kalman shocks (`Nobs=T-1`, `Delta=1e-6`, tolerance
`1e-14`, `MaxIter=5000`). Saved results record optimizer-limit flags.

Prepared inputs are in `code/.cache/derived/atalay2017/`. The [exhibit map](../../code/EXHIBITS.md)
lists the figures and the text record.
