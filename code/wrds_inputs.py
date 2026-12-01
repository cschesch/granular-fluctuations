"""WRDS file locations and analysis dates."""

from functools import lru_cache
import json
from pathlib import Path

from verify_release import sha256

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_YEAR = 2025
ANALYSIS_LAST_DAY = "2025-12-31"
ANALYSIS_LAST_QUARTER = "2025Q4"
COMPUSTAT_LAST_QUARTER = "2024Q4"

_SOURCES = {
    "compustat": ("compustat_annual", "compustat_customers", "compustat_quarterly_sales"),
    "crsp": ("crsp_daily_stocks_ciz", "crsp_security_history_ciz"),
    "mutual_funds": tuple(f"mutual_fund_{name}" for name in (
        "daily_returns", "headers", "monthly_assets", "monthly_returns", "portfolio_map",
    )),
    "sdc": ("sdc_new_issues",),
    "stella2015/wrds_inputs": ("stella_quarterly",),
    "welburn2020/wrds_inputs": (
        "wrds_supply_chain_ids", "wrds_company_subsidiaries", "wrds_subsidiary_global_aliases",
    ),
}
_DIRECTORIES = {name: directory for directory, names in _SOURCES.items() for name in names}


def wrds_path(dataset: str) -> Path:
    return ROOT / "data" / _DIRECTORIES[dataset] / f"{dataset}.csv.gz"


@lru_cache(maxsize=32)
def _checksum(path: Path, size: int, modified: int, changed: int) -> str:
    return sha256(path)


def verify_inputs(paths) -> list[dict]:
    """Record local extracts and check any checksum supplied by their sidecars."""
    records = []
    for path in dict.fromkeys(map(Path, paths)):
        dataset = path.name.removesuffix(".csv.gz")
        if dataset not in _DIRECTORIES or path != wrds_path(dataset) or not path.is_file():
            continue
        sidecar = path.with_name(f"{dataset}.metadata.json")
        metadata = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
        stat = path.stat()
        checksum = _checksum(path.resolve(), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if metadata.get("sha256", checksum) != checksum:
            raise ValueError(f"WRDS input checksum differs from {sidecar}: {path}")
        records.append(dict(dataset=dataset, file=str(path.relative_to(ROOT)),
                            sha256=checksum, extracted_utc=metadata.get("extracted_utc")))
    return records
