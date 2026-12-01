# Carvalho and Gabaix (2013)

`source.zip` preserves the complete original AEA archive recovered from its
September 2015 Internet Archive capture. Its URL and SHA-256 are in
`source.json`. Both analyses use the original 77-sector TFP data over
1961–2005 and the calibration in Table 5 of the authors' online appendix.

Run from `code/`:

```sh
python -m applications.carvalho_gabaix.run_original
python -m applications.carvalho_gabaix.run_moderation
```

The first command estimates the ten-group ceiling with 1960 aggregation
weights throughout. It reports primitive shocks recovered with annual
Domar weights, primitive shocks recovered with fixed 1960 weights, and
the original measured TFP. The bootstrap uses 1,000 draws in four-year
blocks. The text record is `output/carvalho_gabaix_levels.txt`.

The Great Moderation exercise uses annual Domar weights for both shock
recovery and aggregation. A single shock covariance estimated on
1961–2005 is used for 1970–1984 and 1985–2000. For each sector, the
squared weight in the MGP is the positive part of the difference in
period averages of squared annual weights. The model's GDP amplification
factor of 4.5 is squared to express the resulting level and its upper
limit in GDP variance units. The text record
`output/carvalho_gabaix_moderation.txt` reports both variance-decline
denominators and the observed volatility figures.

Both commands save machine-readable estimates under
`code/.cache/run_outputs/`.
