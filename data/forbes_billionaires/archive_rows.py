"""Shared row normalization for the daily Forbes archive panel."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

OUT = Path(__file__).resolve().parent

CSV_COLUMNS = [
    "snapshot_kind",
    "snapshot_id",
    "snapshot_date",
    "list_year",
    "list_month",
    "rank",
    "position",
    "person_uri",
    "natural_id",
    "person_name",
    "final_worth_million_usd",
    "final_worth_billion_usd",
    "net_worth_usd",
    "est_worth_prev_million_usd",
    "private_assets_worth_million_usd",
    "forbes_change_million_usd",
    "age",
    "birth_date",
    "gender",
    "country",
    "state",
    "city",
    "country_of_citizenship",
    "source",
    "organization",
    "title",
    "employment_name",
    "employment_title",
    "employment_uri",
    "category",
    "industries",
    "self_made",
    "self_made_rank",
    "status",
    "family_list",
    "wealth_list",
    "philanthropy_score",
    "premium_profile",
    "image_exists",
    "forbes_timestamp_utc",
    "forbes_date_utc",
    "source_url",
    "fetched_at_utc",
]

def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()

def ms_to_iso(value: Any) -> str:
    if value in (None, ""):
        return ""
    try:
        ts = float(value) / 1000.0
        return datetime.fromtimestamp(ts, timezone.utc).replace(microsecond=0).isoformat()
    except (OSError, OverflowError, TypeError, ValueError):
        return ""

def ms_to_date(value: Any) -> str:
    iso = ms_to_iso(value)
    return iso[:10] if iso else ""

def numeric(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

def fmt_number(value: float | None, digits: int = 6) -> str:
    if value is None:
        return ""
    text = f"{value:.{digits}f}"
    return text.rstrip("0").rstrip(".")

def fmt_dollars_from_millions(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value * 1_000_000:.0f}"

def flatten_row(
    row: dict[str, Any],
    *,
    snapshot_kind: str,
    snapshot_id: str,
    source_url: str,
    fetched_at_utc: str,
) -> dict[str, Any]:
    final_worth = numeric(row.get("finalWorth"))
    timestamp_utc = ms_to_iso(row.get("timestamp"))
    forbes_date_utc = ms_to_iso(row.get("date"))

    if snapshot_kind in {"realtime", "archive_realtime"}:
        snapshot_date = timestamp_utc[:10] if timestamp_utc else fetched_at_utc[:10]
    else:
        snapshot_date = forbes_date_utc[:10] if forbes_date_utc else str(row.get("year") or "")

    employment = row.get("employment") if isinstance(row.get("employment"), dict) else {}
    industries = row.get("industries")
    if isinstance(industries, list):
        industries_text = "|".join(str(x) for x in industries)
    else:
        industries_text = str(industries) if industries not in (None, "") else ""

    return {
        "snapshot_kind": snapshot_kind,
        "snapshot_id": snapshot_id,
        "snapshot_date": snapshot_date,
        "list_year": row.get("year") or "",
        "list_month": row.get("month") or "",
        "rank": row.get("rank") or "",
        "position": row.get("position") or "",
        "person_uri": row.get("uri") or "",
        "natural_id": row.get("naturalId") or "",
        "person_name": row.get("personName") or row.get("name") or "",
        "final_worth_million_usd": fmt_number(final_worth, 6),
        "final_worth_billion_usd": fmt_number(final_worth / 1000 if final_worth is not None else None, 6),
        "net_worth_usd": fmt_dollars_from_millions(final_worth),
        "est_worth_prev_million_usd": fmt_number(numeric(row.get("estWorthPrev")), 6),
        "private_assets_worth_million_usd": fmt_number(numeric(row.get("privateAssetsWorth")), 6),
        "forbes_change_million_usd": fmt_number(numeric(row.get("change")), 6),
        "age": row.get("age") or "",
        "birth_date": ms_to_date(row.get("birthDate")),
        "gender": row.get("gender") or "",
        "country": row.get("country") or "",
        "state": row.get("state") or "",
        "city": row.get("city") or "",
        "country_of_citizenship": row.get("countryOfCitizenship") or "",
        "source": row.get("source") or "",
        "organization": row.get("organization") or "",
        "title": row.get("title") or "",
        "employment_name": employment.get("name") or "",
        "employment_title": employment.get("title") or "",
        "employment_uri": employment.get("uri") or "",
        "category": row.get("category") or "",
        "industries": industries_text,
        "self_made": row.get("selfMade") if row.get("selfMade") is not None else "",
        "self_made_rank": row.get("selfMadeRank") or "",
        "status": row.get("status") or "",
        "family_list": row.get("familyList") if row.get("familyList") is not None else "",
        "wealth_list": row.get("wealthList") if row.get("wealthList") is not None else "",
        "philanthropy_score": row.get("philanthropyScore") or "",
        "premium_profile": row.get("premiumProfile") if row.get("premiumProfile") is not None else "",
        "image_exists": row.get("imageExists") if row.get("imageExists") is not None else "",
        "forbes_timestamp_utc": timestamp_utc,
        "forbes_date_utc": forbes_date_utc,
        "source_url": source_url,
        "fetched_at_utc": fetched_at_utc,
    }

def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def dedupe_panel_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Drop duplicate person-snapshot records using Forbes natural IDs."""
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, ...]] = set()
    for row in rows:
        person_key = row["natural_id"]
        if not person_key:
            raise ValueError("Forbes record is missing natural_id.")
        key = (
            row["snapshot_id"],
            person_key,
            row["rank"],
            row["position"],
            row["person_name"],
            row["final_worth_million_usd"],
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out, len(rows) - len(out)
