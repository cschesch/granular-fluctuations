"""Write WRDS extracts and their metadata."""

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def export_query(connection, target, sql, params=None):
    """Stream query rows to a compressed CSV beside its metadata."""
    target.parent.mkdir(parents=True, exist_ok=True)
    sidecar = target.with_name(target.name.removesuffix(".csv.gz") + ".metadata.json")
    with TemporaryDirectory(dir=target.parent, prefix=".download-") as temporary:
        partial = Path(temporary) / target.name
        with connection.cursor() as cursor:
            query = cursor.mogrify(sql.strip().rstrip(";"), params).decode()
            with gzip.open(partial, "wb", compresslevel=1) as output:
                cursor.copy_expert(f"COPY ({query}) TO STDOUT WITH CSV HEADER", output)
            rows = cursor.rowcount
        with partial.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        metadata = {
            "source": "WRDS", "extracted_utc": datetime.now(timezone.utc).isoformat(),
            "sql": sql, "parameters": params, "sha256": checksum, "rows": rows,
        }
        record = Path(temporary) / sidecar.name
        record.write_text(json.dumps(metadata, indent=2, default=str) + "\n")
        partial.replace(target)
        record.replace(sidecar)
    print(f"Saved {target} ({rows:,} rows).", flush=True)
    return target


def download(script, dataset, sql, *, start_date=None, subdirectory=""):
    parser = argparse.ArgumentParser(description=f"Download {dataset} from WRDS.")
    parser.add_argument("--username", default=os.environ.get("WRDS_USERNAME", ""))
    args = parser.parse_args()

    import wrds

    params = {"end_date": "2025-12-31", "end_year": 2025, "end_quarter": "2025Q4"}
    if start_date:
        params["start_date"] = start_date
    db = wrds.Connection(wrds_username=args.username,
                         wrds_connect_args={"sslmode": "require", "connect_timeout": 180})
    try:
        connection = db.connection.connection.driver_connection
        target = Path(script).resolve().parent / subdirectory / f"{dataset}.csv.gz"
        export_query(connection, target, sql, params)
    finally:
        db.close()
