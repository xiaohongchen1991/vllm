#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize a serve-benchmark run: Mean TPOT and output throughput per backend.

Reads the bench_<backend>.log files written by scripts/bench_serve_backends.sh
(one section per concurrency) and prints a table with each backend's numbers
plus the speedup of every other backend against the default one. Speedups are
defined so that >1 always means the backend is better than default:
  TPOT:        default / backend
  throughput:  backend / default

Usage: summarize_serve_bench.py DIR [--csv]
"""

import argparse
import re
import sys
from pathlib import Path

SECTION_RE = re.compile(r"^=====\s*bench\s*\((?P<backend>[^,]+),\s*concurrency\s+(?P<bs>\d+)")
DATASET_RE = re.compile(r"\bdataset\s+(?P<dataset>[\w-]+)")
TPOT_RE = re.compile(r"^Mean TPOT \(ms\):\s*(?P<v>[0-9.]+)\s*$")
OUT_TPUT_RE = re.compile(r"^Output token throughput \(tok/s\):\s*(?P<v>[0-9.]+)\s*$")


def parse_bench_log(path: Path) -> tuple[dict[int, dict[str, float]], str | None]:
    """Return ({concurrency: {"tpot": x, "out_tput": y}}, dataset name)."""
    rows: dict[int, dict[str, float]] = {}
    dataset: str | None = None
    bs: int | None = None
    for line in path.read_text(errors="replace").splitlines():
        m = SECTION_RE.match(line)
        if m:
            bs = int(m.group("bs"))
            rows.setdefault(bs, {})
            if dataset is None and (d := DATASET_RE.search(line)):
                dataset = d.group("dataset")
            continue
        if bs is None:
            continue
        if m := TPOT_RE.match(line):
            rows[bs]["tpot"] = float(m.group("v"))
        elif m := OUT_TPUT_RE.match(line):
            rows[bs]["out_tput"] = float(m.group("v"))
    return rows, dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize serve-benchmark logs.")
    parser.add_argument("directory", type=Path, help="e.g. scripts/logs/serve_bench_20261215_151606")
    parser.add_argument("--csv", action="store_true", help="emit CSV instead of a table")
    args = parser.parse_args()

    bench_logs = sorted(args.directory.glob("bench_*.log"))
    if not bench_logs:
        print(f"no bench_*.log files in {args.directory}", file=sys.stderr)
        return 1

    data: dict[str, dict[int, dict[str, float]]] = {}
    dataset: str | None = None
    for path in bench_logs:
        backend = path.stem.removeprefix("bench_")
        rows, ds = parse_bench_log(path)
        dataset = dataset or ds
        if not rows:
            print(f"warning: no results parsed from {path}", file=sys.stderr)
        data[backend] = rows

    backends = sorted(data, key=lambda b: (b != "default", b))
    others = [b for b in backends if b != "default"]
    concurrencies = sorted({bs for rows in data.values() for bs in rows})
    if not concurrencies:
        print(f"no benchmark sections found in {args.directory}", file=sys.stderr)
        return 1

    def value(backend: str, bs: int, field: str) -> float | None:
        return data.get(backend, {}).get(bs, {}).get(field)

    def speedup(backend: str, bs: int, field: str) -> float | None:
        got, ref = value(backend, bs, field), value("default", bs, field)
        if got is None or not ref:
            return None
        return ref / got if field == "tpot" else got / ref

    def cell(v: float | None, spec: str) -> str:
        return "-" if v is None else format(v, spec)

    header = ["concurrency"]
    for b in backends:
        header += [f"{b} TPOT (ms)", f"{b} out tok/s"]
    for b in others:
        header += [f"TPOT speedup {b}/default", f"throughput speedup {b}/default"]
    table = [header]
    for bs in concurrencies:
        row = [str(bs)]
        for b in backends:
            row += [cell(value(b, bs, "tpot"), ".2f"), cell(value(b, bs, "out_tput"), ".2f")]
        for b in others:
            row += [cell(speedup(b, bs, "tpot"), ".3f"), cell(speedup(b, bs, "out_tput"), ".3f")]
        table.append(row)

    if args.csv:
        print(",".join(header))
        for row in table[1:]:
            print(",".join(row))
        return 0

    print(f"dir: {args.directory}" + (f"  dataset: {dataset}" if dataset else ""))
    print(f"backends: {', '.join(backends)} (speedup > 1 means better than default)")
    print()
    widths = [max(len(row[i]) for row in table) for i in range(len(header))]
    for i, row in enumerate(table):
        print("  ".join(cell.rjust(w) if i else cell.center(w) for cell, w in zip(row, widths)))
        if i == 0:
            print("  ".join("-" * w for w in widths))
    return 0


if __name__ == "__main__":
    sys.exit(main())
