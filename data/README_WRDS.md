# WRDS inputs

Install `wrds` in the replication environment and run the download scripts with
an account that has access to the relevant databases. For example:

```sh
python -m pip install wrds
python data/compustat/download_quarterly_sales.py --username YOUR_WRDS_USERNAME
```

The scripts write one `.csv.gz` per dataset in its source folder and a
`.metadata.json` beside it with the query, extraction date and checksum.
Running a download again replaces that dataset's file. The analyses read these
files directly. Each source's `inputs.json` lists the expected paths and
records the extraction dates and checksums for the paper.

Quarterly Compustat sales and productivity use 2000Q1–2024Q4 growth and fixed
1999Q4 sales weights. Welburn uses the same sales cohort. For Stella's separate
quarterly revenue input, run `data/stella2015/download_wrds_inputs.py`.

Keep licensed data and credentials local.
