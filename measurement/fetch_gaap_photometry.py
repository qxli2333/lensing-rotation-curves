"""Fetch one GAaP magnitude only for an explicit list of KiDS DR4 IDs via ESO TAP."""

from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path


TAP_SYNC = "https://archive.eso.org/tap_cat/sync"
CATALOG = "KiDS_DR4_0_ugriZYJHKs_cat_fits_V3"


def query(ids: list[str], column: str) -> list[list[object]]:
    escaped = ",".join("'" + item.replace("'", "''") + "'" for item in ids)
    adql = f"SELECT ID, {column} FROM {CATALOG} WHERE ID IN ({escaped})"
    params = urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql}
    )
    with urllib.request.urlopen(f"{TAP_SYNC}?{params}", timeout=120) as response:
        result = json.load(response)
    if "data" not in result:
        raise RuntimeError(f"Unexpected ESO TAP response: {result}")
    return result["data"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", type=Path, required=True, help="CSV with one ID column")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--column", choices=("MAG_GAAP_r", "MAG_GAAP_u"), default="MAG_GAAP_r")
    parser.add_argument("--batch-size", type=int, default=100)
    args = parser.parse_args()

    with args.ids.open(newline="", encoding="utf-8") as handle:
        ids = [row["ID"] for row in csv.DictReader(handle)]
    if len(ids) != len(set(ids)):
        raise ValueError("The input ID list contains duplicates")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    returned: list[list[object]] = []
    for start in range(0, len(ids), args.batch_size):
        batch = ids[start : start + args.batch_size]
        returned.extend(query(batch, args.column))
        print(
            f"Retrieved {min(start + len(batch), len(ids)):,} of {len(ids):,} requested IDs",
            flush=True,
        )
        if start + len(batch) < len(ids):
            time.sleep(0.1)

    result_ids = [str(row[0]) for row in returned]
    missing = sorted(set(ids) - set(result_ids))
    if missing:
        raise RuntimeError(f"ESO TAP did not return {len(missing)} IDs; examples: {missing[:5]}")
    if len(result_ids) != len(set(result_ids)):
        raise RuntimeError("ESO TAP returned duplicate IDs")

    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ID", args.column])
        writer.writerows(returned)
    print(f"Wrote {len(returned):,} exact bridge rows to {args.output}", flush=True)


if __name__ == "__main__":
    main()
