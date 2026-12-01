# Forbes billionaire wealth

`archive_cdx_daily.csv` lists the Internet Archive captures. The loader reads
`archive_realtime_daily.csv` in this folder and uses captures through December
31, 2025. The checksum for the reconstruction is in `source.json`.

From the repository root, run:

```sh
python data/forbes_billionaires/build_forbes_billionaires_archive.py --frequency daily --start-date 2019-08-01 --end-date 2026-06-25 --no-raw
```

Keep the reconstructed wealth observations local under
[Forbes's data terms](https://www.forbes.com/connect/permissions-data-licensing/).
