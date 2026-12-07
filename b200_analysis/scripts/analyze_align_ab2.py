# SPDX-License-Identifier: Apache-2.0
"""Join the post-fix scenario-1 A/B reports in reports/align2/."""
import glob
import os
import re
import sys

ROOT = os.environ.get("ALIGN_REPORTS", "reports/align2")

CASES = [
    (8, 4, 4), (8, 8, 2), (8, 16, 2), (8, 24, 8), (8, 32, 8), (8, 48, 8),
    (8, 64, 8), (8, 96, 8), (8, 256, 16), (8, 512, 32), (1, 256, 16),
]


def load():
    pats = glob.glob("/usr/local/cuda*/nsight-compute*/extras/python/ncu_report.py")
    pats += glob.glob("/opt/nvidia/nsight-compute/*/extras/python/ncu_report.py")
    sys.path.insert(0, os.path.dirname(pats[0]))
    import ncu_report

    return ncu_report


NCU = load()


def met(a, n):
    try:
        v = a.metric_by_name(n).as_double()
        return v if v == v else None
    except Exception:
        return None


def actions(path):
    rng = NCU.load_report(path).range_by_idx(0)
    out = []
    for i in range(rng.num_actions()):
        a = rng.action_by_idx(i)
        out.append((a.name(), a))
    return out


def gemms(path):
    out = {}
    n = 0
    for name, a in actions(path):
        if not name.startswith("_helion_moe_block_mm"):
            continue
        n += 1
        out[f"G{n}"] = dict(
            dur=(met(a, "gpu__time_duration.sum") or 0) / 1000,
            grid=int(met(a, "launch__grid_size") or 0),
            dram=(met(a, "dram__bytes_read.sum") or 0) / 1e6,
            l2=(met(a, "lts__t_bytes.sum") or 0) / 1e6,
            l1=(met(a, "l1tex__t_bytes.sum") or 0) / 1e6,
            inst=(met(a, "smsp__inst_executed.sum") or 0) / 1e6,
            bw=max(
                met(a, "dram__bytes_read.sum.pct_of_peak_sustained_elapsed") or 0,
                met(a, "dram__bytes_write.sum.pct_of_peak_sustained_elapsed") or 0,
            ),
            occ=met(a, "sm__warps_active.avg.pct_of_peak_sustained_active") or 0,
        )
    return out


def experts():
    out = {}
    for f in glob.glob(f"{ROOT}/*EP*_nt*.log"):
        m = re.search(r"EP(\d+)_nt(\d+)", os.path.basename(f))
        mm = re.search(r"ACCT slots=(\d+) experts=(\d+)", open(f, errors="ignore").read())
        if m and mm:
            out[(int(m.group(1)), int(m.group(2)))] = int(mm.group(2))
    return out


def main() -> None:
    ex = experts()
    ds = []
    print(f"{'EP':>2} {'nt':>4} {'G':>2} {'al':>3} {'exp':>3} {'blk0':>5} {'blkA':>5} {'dead':>5} | "
          f"{'dur0':>6} {'durA':>6} {'d%':>6} | {'bw0':>3} {'bwA':>3} | {'occ0':>5} {'occA':>5} | "
          f"{'grid0':>6} {'gridA':>6}")
    for ep, nt, al in CASES:
        p = f"{ROOT}/ncu_packed_EP{ep}_nt{nt}.ncu-rep"
        q = f"{ROOT}/ncu_aligned_EP{ep}_nt{nt}.ncu-rep"
        if not (os.path.exists(p) and os.path.exists(q)):
            continue
        b, a = gemms(p), gemms(q)
        e = ex.get((ep, nt))
        blk0 = 32 if ep == 8 else 256
        for g in ("G1", "G2"):
            blkA = round(a[g]["grid"] * blk0 / b[g]["grid"])
            d = 100 * (a[g]["dur"] / b[g]["dur"] - 1)
            ds.append(d)
            print(f"{ep:>2} {nt:>4} {g:>2} {al:>3} {e:>3} {blk0:>5} {blkA:>5} "
                  f"{100*(1-e/blkA):>4.0f}% | {b[g]['dur']:>6.1f} {a[g]['dur']:>6.1f} {d:>+5.1f}% | "
                  f"{b[g]['bw']:>3.0f} {a[g]['bw']:>3.0f} | {b[g]['occ']:>5.1f} {a[g]['occ']:>5.1f} | "
                  f"{b[g]['grid']:>6} {a[g]['grid']:>6}")
    if ds:
        print(f"\nmean d% {sum(ds)/len(ds):+.1f}  median {sorted(ds)[len(ds)//2]:+.1f}  "
              f"min {min(ds):+.1f}  max {max(ds):+.1f}  n={len(ds)}")

    for tag in ("packed", "aligned"):
        f = f"{ROOT}/probe_{tag}_nt48.ncu-rep"
        if not os.path.exists(f):
            continue
        print(f"\n== probe EP8 nt48 {tag}")
        for name, a in actions(f):
            if not name.startswith("_helion_moe_block_mm"):
                continue
            print(f"  dur={(met(a,'gpu__time_duration.sum') or 0)/1000:>7.1f}us "
                  f"grid={int(met(a,'launch__grid_size') or 0):>6} "
                  f"dram={(met(a,'dram__bytes_read.sum') or 0)/1e6:>5.0f}MB "
                  f"L2={(met(a,'lts__t_bytes.sum') or 0)/1e6:>6.0f}MB "
                  f"L1={(met(a,'l1tex__t_bytes.sum') or 0)/1e6:>5.0f}MB "
                  f"inst={(met(a,'smsp__inst_executed.sum') or 0)/1e6:>6.1f}M "
                  f"occ={(met(a,'sm__warps_active.avg.pct_of_peak_sustained_active') or 0):>5.1f}%")


if __name__ == "__main__":
    main()
