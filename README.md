# How Granular Are Aggregate Fluctuations?

Replication code and data for Constantin Schesch (2026).

## Install

Use Python 3.11 and GNU Make.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
```

## Run

```sh
make -C code PYTHON=python all
```

Results go to `output/`. The run report at `output/run_report.json` lists analyses
skipped for missing data or software. The run stops on computational errors.

- [Data and software requirements](data/README.md)
- [Individual analyses and checks](code/README.md)
- [Figures, tables and results quoted in the paper](code/EXHIBITS.md)
