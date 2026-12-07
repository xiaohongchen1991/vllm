# SPDX-License-Identifier: Apache-2.0
"""Per-case overlap: GPU busy vs wall span, from an nsys in-graph trace.

Usage:
  nsys stats -r cuda_gpu_trace:nvtx-name --format csv -o /tmp/ov <trace>.nsys-rep
  python scripts/study_moe_bound/parse_nsys.py /tmp/ov_cuda_gpu_trace_nvtx-name.csv
"""
import collections
import csv
import re
import sys

# The 256 MB L2-flush fill runs ~30+ us; the kernel's own output.zero_() fills
# are a few us, so a duration threshold separates them.
CLEAR_MIN_US = 25.0
TAG = re.compile(r"(helion|baseline)\|EP(\d+)\|nt(\d+)")


def main() -> None:
    rows = collections.defaultdict(list)
    with open(sys.argv[1]) as f:
        rd = csv.reader(f)
        next(rd)
        for row in rd:
            if len(row) < 21:
                continue
            name = ",".join(row[20:])
            m = TAG.search(name)
            if not m:
                continue
            start, dur = float(row[0]), float(row[1]) / 1000.0
            if "FillFunctor" in name and dur >= CLEAR_MIN_US:
                continue
            rows[(m.group(1), int(m.group(2)), int(m.group(3)))].append((start, dur))

    print("side,ep,nt,nkern,busy_us,span_us,overlap_us,overlap_pct")
    for (side, ep, nt), evs in sorted(rows.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
        evs.sort()
        busy = sum(d for _, d in evs)
        span = evs[-1][0] + evs[-1][1] - evs[0][0]
        ov = busy - span
        print(f"{side},{ep},{nt},{len(evs)},{busy:.2f},{span:.2f},{ov:.2f},{100 * ov / span:.1f}")


if __name__ == "__main__":
    main()
