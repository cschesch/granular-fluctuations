# Carvalho and Gabaix (2013)

`source.zip` contains the original AEA package. Its Internet Archive URL and
checksum are in `source.json`. Both analyses use the 77-sector TFP data from
1961–2005 and the calibration in Table 5 of the online appendix.

From `code/`, run:

```sh
python -m applications.carvalho_gabaix.run_original
python -m applications.carvalho_gabaix.run_moderation
```

The first command compares shock recovery with annual or fixed 1960 Domar
weights and the original measured TFP. Aggregation weights are fixed at 1960.
Intervals use 999 draws in four-year blocks.

The Great Moderation exercise uses annual Domar weights for recovery and
aggregation. It estimates one covariance over 1961–2005 and compares
1970–1984 with 1985–2000. It uses positive differences in average squared
Domar weights and multiplies by `4.5²` to express the bound in GDP variance units.

Text results are in `output/carvalho_gabaix_levels.txt` and
`output/carvalho_gabaix_moderation.txt`.
