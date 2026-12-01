# Stella's seasonal-adjustment specification

This folder bundles the [Stata Journal `sax12.ado`](https://www.stata-journal.com/software/sj12-2/st0255/sax12.ado)
(version 1.0.1, 2012-03-14). The source checksum is in `provenance.json`.

Stella's deposited script calls

```stata
sax12 revtq, satype(single) transfunc(log) outauto(all) outmethod(addone) x11seas() sliding history noview
```

`outauto(all)` selects outlier types. Automatic ARIMA model selection would
require `ammaxlag()`. `prepare_stella_sales.py` uses log `revtq`, outlier
method `addone`, forecast horizons 12/0, forecast probability .95, and X-11
`seasonalma=msr`. It uses D11 adjusted values and omits the sliding-span and
revision-history diagnostics. The exact executable used by Stella is unknown.
The reconstruction prefers a local build of Census X-12 v0.3 and also accepts X-13.

`synthetic_spec_generated_by_stata.spc` comes from running the original ado on
`synthetic_revenues.dat` with `justspc`. The test in
[`code/tests/test_stella_preprocessing.py`](../../../../code/tests/test_stella_preprocessing.py)
checks the resulting D11 values against our translation.
