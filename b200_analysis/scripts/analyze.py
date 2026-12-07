# SPDX-License-Identifier: Apache-2.0
"""Join wall / ncu-per-kernel / overlap CSVs into the study tables.

Usage: python scripts/study_moe_bound/analyze.py
Reads reports/{wall,kernels,overlap}.csv and reports/ncu/*.log.
"""
import collections
import csv
import glob
import re

N, K, I = 4096, 6144, 2048
N1, K1, I1 = 512, 6144, 256
EP8_GB = 8000.0  # GB/s peak


def rows(path):
    return list(csv.DictReader(open(path)))


def slots_by_case():
    out = {}
    for p in glob.glob("reports/ncu/ncu_EP*_nt*.log"):
        m = re.search(r"EP(\d+)_nt(\d+)", p)
        mm = re.search(r"ACCT slots=(\d+) experts=(\d+)", open(p).read())
        if m and mm:
            out[(int(m.group(1)), int(m.group(2)))] = (int(mm.group(1)), int(mm.group(2)))
    return out


def bound(bw, sm, tensor, ov_pct):
    if bw >= 75:
        return "memory-BW"
    if bw >= 55:
        return "memory"
    if sm >= 50 or tensor >= 40:
        return "compute"
    return "latency"


def main() -> None:
    wall = {(int(r["ep"]), int(r["nt"])): r for r in rows("reports/wall.csv")}
    ov = {(r["side"], int(r["ep"]), int(r["nt"])): r for r in rows("reports/overlap.csv")}
    kern = rows("reports/kernels.csv")
    slots = slots_by_case()

    agg = collections.defaultdict(lambda: collections.defaultdict(float))
    for r in kern:
        key = (r["side"], int(r["ep"]), int(r["nt"]))
        agg[key]["dur"] += float(r["dur_us"] or 0)
        agg[key]["rd"] += float(r["read_MB"] or 0)
        agg[key]["wr"] += float(r["write_MB"] or 0)
        for f in ("bw_pct", "sm_pct", "tensor_pct", "occ_pct"):
            v = float(r[f] or 0)
            agg[key][f] = max(agg[key][f], v)

    print("== CASES ==")
    print("ep,nt,slots,exp,wall_h,wall_b,speedup,|,busy_h,span_h,ov_h_us,ov_h%,"
          "gte_h,lt_h,|,busy_b,span_b,ov_b_us,ov_b%,gte_b,lt_b,|,"
          "gbps_h,bw_h,tflops_h,bound_h,gbps_b,bw_b,tflops_b,bound_b")
    for (ep, nt) in sorted(wall, key=lambda k: (k[0], k[1])):
        w = wall[(ep, nt)]
        sl, ex = slots.get((ep, nt), (0, 0))
        Nc, Kc, Ic = (N, K, I) if ep == 8 else (N1, K1, I1)
        fl = 2.0 * sl * (Nc * Kc + Kc * Ic)
        out = [ep, nt, sl, ex, f"{float(w['helion_us']):.1f}", f"{float(w['baseline_us']):.1f}",
               f"{float(w['speedup']):.3f}"]
        for side in ("helion", "baseline"):
            a = agg[(side, ep, nt)]
            o = ov.get((side, ep, nt), {})
            gbps = (a["rd"] + a["wr"]) * 1e3 / a["dur"] if a["dur"] else 0
            tf = fl / a["dur"] / 1e6 if a["dur"] else 0
            gemm = sum(float(r["dur_us"] or 0) for r in kern
                       if r["side"] == side and int(r["ep"]) == ep and int(r["nt"]) == nt
                       and r["kernel"] in ("G1", "G2"))
            out += ["|", f"{a['dur']:.1f}", f"{float(o.get('span_us', 0)):.1f}",
                    f"{float(o.get('overlap_us', 0)):.1f}", f"{float(o.get('overlap_pct', 0)):.0f}",
                    f"{gemm:.1f}", f"{a['dur'] - gemm:.1f}"]
            out += [f"{gbps:.0f}", f"{a['bw_pct']:.0f}", f"{tf:.1f}", bound(a["bw_pct"], a["sm_pct"], a["tensor_pct"], 0)]
        print(",".join(str(x) for x in out))

    print("\n== GEMMS ==")
    print("ep,nt,side,gemm,dur_us,gbps,bw_pct,tensor_pct,occ_pct,tflops")
    for r in kern:
        if r["kernel"] not in ("G1", "G2"):
            continue
        print(",".join(r[k] for k in ("ep", "nt", "side", "kernel", "dur_us",
                                      "gbps", "bw_pct", "tensor_pct", "occ_pct", "tflops")))


if __name__ == "__main__":
    main()
