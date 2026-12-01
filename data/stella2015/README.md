# Stella (2015)

`source.zip` contains the author release. `public_inputs/` holds the BEA, Census
and BLS inputs. The application also requires quarterly `revtq` and annual and
customer Compustat data. See [WRDS](../README_WRDS.md).

Octave and Dynare's `gensys.m` solve the model and validate the calibration.
Set `OCTAVE` and `GENSYS_DIR` if they are not found automatically.
Build Census X-12 with GNU Fortran by running this from `code/`:

```sh
python -m applications.stella.build_stella_x12
```

You can also set `X12PATH` or `X13PATH` to an existing seasonal-adjustment
executable. The [sax12 specification](public_inputs/sax12/README.md) documents
which options are used.

The sector-based network follows `matrix_construction_Icalibration.m` on the
customer-network firm panel. A supplier's weight is its share of sector
employment times the buyer sector's input expenditure share. The calibration
includes self-links and the original three employment-share overrides.

For each network, the one-PC comparison estimates a principal component of
standardized shocks, regresses the original-unit shocks on it, and propagates
the full residual covariance. It uses the same model-implied aggregate variance
as the grouped ceiling. Both shares are recorded in the run summaries.
