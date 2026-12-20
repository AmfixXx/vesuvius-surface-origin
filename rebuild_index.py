"""Recompute the index from public object keys. Refuse ambiguous stores and report every omission."""
from __future__ import annotations
import argparse
import concurrent.futures
import contextlib
import json
from pathlib import Path
import re
import sys
import time
from numcodecs import blosc

from certify import certify
from surface_view import Public, encode, catalog, sha, validate_key, verify, need, Refused


def selection(path):
    names, keys = set(), set()
    rows = []
    for line in path.read_text("utf8").splitlines():
        if not line or line.startswith("#"):
            continue
        name, key = line.split("\t")
        validate_key(key)
        need(re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", name) and name not in names and key not in keys, "Bad or duplicate row")
        names.add(name)
        keys.add(key)
        rows.append((name, key))
    need(0 < len(rows) <= 128, "Unexpected number of rows")
    return sorted(rows)


def run_one(item, directory, until):
    name, key = item
    start = time.monotonic()
    record = dict(id=name, key=key)
    fresh = None
    try:
        need(start < until, "Time budget exceeded. Not checked.")
        with contextlib.closing(Public()) as first:
            decision, stats = certify(first, key, name)
            record.update(seconds_sampling=stats["seconds"], bytes_sampling=stats["bytes"], gets=first.requests)
        start_check = time.monotonic()
        # Open another connection; never accept on the first fetch alone.
        with contextlib.closing(Public()) as second:
            effective, arrays, original = verify(decision, second)
            record.update(seconds_check=time.monotonic()-start_check, bytes_check=second.nbytes,
                          requests_check=second.requests)
        record.update(levels=len(arrays), rule=decision["rule"], status="ready")
        fresh = decision
    except Exception as exc:
        record.update(status="excluded", kind=type(exc).__name__, reason=str(exc)[:360])
    record["elapsed"] = time.monotonic()-start
    print(name, record["status"], record.get("rule", record.get("kind")), round(record["elapsed"], 2), flush=True)
    with (directory/(sha(key.encode())+".json")).open("xb") as f:
        f.write(encode(dict(result=record, entry=fresh)))
    return record, fresh


def rebuild(table, dest, jobs=1, minutes=60):
    rows = selection(table)
    need(jobs in (1, 2, 3) and 1 <= minutes <= 120, "Use 1 to 3 workers and 1 to 120 minutes")
    start = time.monotonic()
    until = start + minutes*60
    dest.mkdir(parents=True, exist_ok=False)
    directory = dest/"receipts"
    directory.mkdir()
    blosc.set_nthreads(1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(lambda item:run_one(item, directory, until), rows))
    entries = [e for _, e in results if e is not None]
    index = dest/"origins.json"
    with index.open("xb") as f:
        f.write(encode(dict(version=1, stores=entries)))
    assert len(catalog(index)) == len(entries)
    status = dict(source_sha256=sha(table.read_bytes()), index_sha256=sha(index.read_bytes()),
                  elapsed=time.monotonic()-start, requested=len(rows), included=len(entries),
                  records=[r for r, _ in results])
    with (dest/"report.json").open("xb") as f:
        f.write(encode(status))
    print("Included", len(entries), "of", len(rows), flush=True)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="A new folder")
    parser.add_argument("--selection", type=Path, default=Path(__file__).with_name("sources.tsv"))
    parser.add_argument("--jobs", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--minutes", type=int, default=60)
    opt = parser.parse_args()
    result = rebuild(opt.selection, opt.destination, opt.jobs, opt.minutes)
    if result["included"] != result["requested"]:
        sys.exit("Some stores were excluded. See report.json before using this index.")


if __name__ == "__main__":
    main()
