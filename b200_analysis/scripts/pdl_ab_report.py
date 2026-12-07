# SPDX-License-Identifier: Apache-2.0
"""Join reports/pdl/{off,on}.csv from run_pdl_ab.sh."""
import csv
import os
import statistics


def load(path: str) -> dict[tuple[int, int], float]:
    out: dict[tuple[int, int], float] = {}
    if not os.path.exists(path):
        return out
    for line in open(path):
        parts = line.strip().split(",")
        if len(parts) != 3 or "FAIL" in parts[2]:
            continue
        out[(int(parts[0]), int(parts[1]))] = float(parts[2])
    return out


def main() -> None:
    off = load("reports/pdl/off.csv")
    on = load("reports/pdl/on.csv")
    keys = sorted(set(off) & set(on))
    ds = []
    print(f"{'EP':>2} {'nt':>5} | {'PDL off':>9} {'PDL on':>9} {'delta':>8} {'%':>7}")
    for ep, nt in keys:
        o, n = off[(ep, nt)], on[(ep, nt)]
        d = n - o
        ds.append(100 * d / o)
        print(f"{ep:>2} {nt:>5} | {o:>9.1f} {n:>9.1f} {d:>+8.1f} {100*d/o:>+6.1f}%")
    if ds:
        print(
            f"\nmean {statistics.mean(ds):+.1f}%  median {statistics.median(ds):+.1f}%  "
            f"min {min(ds):+.1f}%  max {max(ds):+.1f}%  "
            f"PDL faster in {sum(d < 0 for d in ds)}/{len(ds)} cases"
        )


if __name__ == "__main__":
    main()
