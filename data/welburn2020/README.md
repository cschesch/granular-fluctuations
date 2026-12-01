# Welburn et al. (2020)

The network reconstruction uses Compustat annual, quarterly and customer data,
plus WRDS supply-chain identifiers and subsidiary names. See [WRDS](../README_WRDS.md)
and `inputs.json` for the expected files.

`inspect_wrds_sources.py` exports supplementary inputs through an existing WRDS
connection. The analysis and matching code is in `code/applications/welburn/`.
