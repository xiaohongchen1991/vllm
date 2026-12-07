# SPDX-License-Identifier: Apache-2.0
"""Overlap per case: GPU busy vs wall span, attributed by timestamp.

Runs the two nsys reports itself:

  python scripts/study_moe_bound/parse_overlap.py reports/overlap.nsys-rep \
      > reports/overlap.csv

overlap_us = busy_us - span_us. Positive: kernels overlap in time (PDL or
independently scheduled CTAs). Kernels are selected by lying inside the NVTX
range's [start, end), so graph-capture work cannot be counted.
"""
import csv
import os
import re
import subprocess
import sys
import tempfile

TAG = re.compile(r"(helion|baseline)\|EP(\d+)\|nt(\d+)")
CLEAR_MIN_US = 25.0


def stats(rep, report, out):
    subprocess.run(
        ["nsys", "stats", "-r", report, "--format", "csv", "-o", out, rep],
        check=True, capture_output=True,
    )
    return f"{out}_{report.replace(':', '_')}.csv"


def main() -> None:
    rep = sys.argv[1]
    tmp = tempfile.mkdtemp()
    proj = stats(rep, "nvtx_gpu_proj_trace", os.path.join(tmp, "proj"))
    kern = stats(rep, "cuda_gpu_trace", os.path.join(tmp, "kern"))

    ranges = []
    with open(proj) as f:
        rd = csv.reader(f)
        next(rd)
        for row in rd:
            m = TAG.search(row[0])
            if not m:
                continue
            start, dur = int(row[1]), int(row[2])     # projected start / duration, ns
            ranges.append((m.group(1), int(m.group(2)), int(m.group(3)), start, start + dur))

    kerns = []
    with open(kern) as f:
        rd = csv.reader(f)
        next(rd)
        for row in rd:
            if len(row) < 21:
                continue
            name = ",".join(row[20:])
            start, dur = int(row[0]), int(row[1])
            kerns.append((start, dur, name))

    print("side,ep,nt,nkern,busy_us,span_us,overlap_us,overlap_pct")
    for side, ep, nt, lo, hi in sorted(ranges, key=lambda r: (r[1], r[2], r[0])):
        sel = [
            (s, d, n) for s, d, n in kerns
            if s >= lo and s + d <= hi and not ("FillFunctor" in n and d / 1000 >= CLEAR_MIN_US)
        ]
        if not sel:
            continue
        sel.sort()
        busy = sum(d for _, d, _ in sel) / 1000.0
        span = (sel[-1][0] + sel[-1][1] - sel[0][0]) / 1000.0
        ov = busy - span
        print(f"{side},{ep},{nt},{len(sel)},{busy:.2f},{span:.2f},{ov:.2f},{100 * ov / span:.1f}")


if __name__ == "__main__":
    main()
