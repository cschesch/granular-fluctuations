# BEA–BLS production accounts

The two original historical workbooks preserve the 1947–2016 BEA–BLS production
account and its underlying growth-accounting data. The loader reconstructs the
1963–2016 balanced industry panel and checks its averages against Table 11.1.

[Source workbook](https://www.bea.gov/sites/default/files/2020-11/KLEMS-Research-Tables-Underlying-Data_0.xlsx).
The shared loader is `code/applications/volatility/run_bea_granular_ceiling.py`.
These inputs also supply the sector-output baseline and the BEA–BLS proxy in
`code/applications/carvalho_gabaix/run_carvalho_gabaix_proxy.py`.
The original Carvalho–Gabaix publication archive is preserved separately in
`data/carvalho_gabaix2013/`.

## Separate sources for historical variance-change comparisons

`current/BEA-BLS-industry-level-production-account-1997-2024.xlsx` preserves the
April 27, 2026 official integrated-production release. The adjacent JSON records
its official download URL and SHA-256. It is byte-identical to the modern workbook
retained in `archive/paper_streamline_2026-11-05/data/bea_klems/`, which the earlier
Carvalho–Gabaix public proxy used. The companion contribution workbook is also
preserved. The current release contains 63 industries over 1997–2024; removing
Federal, State and local, and Real estate leaves 60. The loader uses log changes
in the **Integrated TFP Index**, not the workbook's separate official-BLS TFP
series. No network inversion or factor removal is applied in this exercise.

For the 1947 start, the historical underlying workbook supplies 44 industries
before 1963. The code aggregates the later 63-industry block to those same units,
using the composite industry codes explicitly documented in the workbook. It
sums nominal output and input components, constructs component-specific Tornqvist
quantity growth using two-year average nominal shares, and repeats gross-output
growth accounting. The result has 41 retained industries and 1948–2016 TFP growth.
The early accounting matches all 44 Table 11.2 average TFP growth rates within
0.00005 percentage points. The detailed 60-industry panel is kept separately.
Thus no release vintages are spliced and covariance estimates are never combined
across sources; the 41-industry historical specification is explicitly a common-
classification reconstruction within the historical release.

`code/applications/volatility/run_sector_change_comparison.py` compares adjacent
regimes 1947–1970 (Postwar Expansion), 1971–1983 (Great Inflation),
1984–2007 (Great Moderation), and 2008–2024 (Post-Great Moderation) when a source supplies at least eight observed years on each side. Alongside the original Carvalho–Gabaix panel, each
source retains its entire own TFP history for a fixed covariance estimate.
Each pair uses square-root positive changes in mean squared Domar weights as
exposures in an M=10 grouped MGP. The denominator is the original ungrouped
model-implied variance change, not the synthetic aggregate variance. Pointwise
90% moving-block directional-bootstrap intervals use 1,000 draws, the standard
ceil(T^(1/3)) block length, and joint numerator/denominator perturbations. The plot
marks intervals or points outside its 0–200% display window without capping the
stored estimates. Shortened intervals are recorded explicitly and marked with
hollow points. `--early-start 1963` draws the alternate early window without
replacing the 1947-start results. The first regime ends in 1970 and the next
starts in 1971, avoiding overlap. No draft outputs are overwritten.

`code/applications/volatility/run_sector_change_levels.py` draws the same source-
period comparisons in variance-change levels (percentage points squared). Circles
show the granular-change ceiling; diamonds show the total model-implied change.
It retains the share plot's direction convention: for an estimated increase,
both underlying quantities are expressed as increases; otherwise as declines.
Thus the plot shows magnitudes and separately records the signed pre-minus-post
model change. Moving-block level CIs are computed directly from the numerator's
near-optimal directional derivative. Total-change CIs use its linear covariance
functional with the same resampled dates. Neither is obtained by multiplying a
ratio CI by its estimated denominator. Both use the same 4.5-squared amplification.

`code/applications/volatility/run_sector_volatility_changes.py` reports actual
changes in model-implied volatility: the square root of the later period's mean
variance minus the square root of the earlier period's mean variance. Circles
bound the granular contribution to this total change, dividing the signed
granular variance-change bound by the sum of the two total standard deviations.
This uses the identity SD1-SD0=(V1-V0)/(SD1+SD0), preserving the additive granular
and common decomposition. It does not subtract independent period ceilings or
claim to bound the change in stand-alone granular standard deviations. The
1,000 common moving-block draws perturb the granular numerator and both total
period variances jointly, with the chain and quotient rules applied before
quantile inversion. Outputs use the `sector_historical_volatility_change` stem,
and are in percentage points with the 4.5 amplification. The draft is unchanged.

`code/applications/volatility/run_sector_common_change.py` computes the total
model-implied decline minus the grouped ceiling on the granular decline. This
is a lower bound on the common-component decline under one stable sectoral
covariance decomposition. Initial-minus-subsequent signs are kept throughout,
including comparisons with estimated total increases; negative results are not
clipped. The grouped bound can be conservative, so the difference need not equal
the sharp sector-level minimum common decline. The calculation keeps the same
source histories, weights, amplification, M=10 grouping rule, 1,000 moving-block
draws and near-optimal derivative specification as the other historical plots.
For each common resampling of dates, it subtracts the granular directional
response from the total response before taking quantiles. The lower endpoint
of the pointwise 90% interval is also a one-sided 95% confidence lower limit.
The summary and paired bootstrap errors are saved under
`code/.cache/run_outputs/sector_historical_common_change*`, and the separate
figure under `output/sector_historical_common_change.{png,pdf}`. No manuscript
files or existing exhibits are replaced.
