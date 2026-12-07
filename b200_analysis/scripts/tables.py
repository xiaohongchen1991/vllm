# SPDX-License-Identifier: Apache-2.0
"""Final tables for the study (reads reports/{wall,kernels,overlap}.csv)."""
import collections
import csv


def rd(p):
    return list(csv.DictReader(open(p)))


wall = {(int(r["ep"]), int(r["nt"])): r for r in rd("reports/wall.csv")}
ov = {(r["side"], int(r["ep"]), int(r["nt"])): r for r in rd("reports/overlap.csv")}
kern = rd("reports/kernels.csv")

busy = collections.defaultdict(float)
gemm = collections.defaultdict(float)
rd_b = collections.defaultdict(float)
wr_b = collections.defaultdict(float)
bwmax = collections.defaultdict(float)
for r in kern:
    k = (r["side"], int(r["ep"]), int(r["nt"]))
    d = float(r["dur_us"] or 0)
    busy[k] += d
    rd_b[k] += float(r["read_MB"] or 0)
    wr_b[k] += float(r["write_MB"] or 0)
    bwmax[k] = max(bwmax[k], float(r["bw_pct"] or 0))
    if r["kernel"] in ("G1", "G2"):
        gemm[k] += d

for ep in (8, 1):
    print(f"\n== EP={ep}: per case ==")
    print(f"{'nt':>4} {'wallH':>7} {'wallB':>7} {'spd':>6} | {'busyH':>7} {'ovH%':>5} {'gemmH':>7} {'ovhH':>6} "
          f"| {'busyB':>7} {'ovB%':>5} {'gemmB':>7} {'ovhB':>6} | {'bwH':>4} {'bwB':>4}")
    for nt in sorted(k2[1] for k2 in wall if k2[0] == ep):
        w = wall[(ep, nt)]
        oh = ov.get(("helion", ep, nt), {})
        ob = ov.get(("baseline", ep, nt), {})
        bh, bb = busy[("helion", ep, nt)], busy[("baseline", ep, nt)]
        gh, gb = gemm[("helion", ep, nt)], gemm[("baseline", ep, nt)]
        print(f"{nt:>4} {float(w['helion_us']):7.1f} {float(w['baseline_us']):7.1f} "
              f"{float(w['speedup']):6.3f} | {bh:7.1f} {float(oh.get('overlap_pct', 0)):5.0f} {gh:7.1f} {bh-gh:6.1f} "
              f"| {bb:7.1f} {float(ob.get('overlap_pct', 0)):5.0f} {gb:7.1f} {bb-gb:6.1f} "
              f"| {bwmax[('helion', ep, nt)]:4.0f} {bwmax[('baseline', ep, nt)]:4.0f}")

    print(f"\n== EP={ep}: GEMM1 / GEMM2 ==")
    print(f"{'nt':>4} | {'H-G1':>17} {'B-G1':>17} | {'H-G2':>17} {'B-G2':>17}   (us | %BW)")
    for nt in sorted(k2[1] for k2 in wall if k2[0] == ep):
        cells = {}
        for r in kern:
            if int(r["ep"]) == ep and int(r["nt"]) == nt and r["kernel"] in ("G1", "G2"):
                cells[(r["side"], r["kernel"])] = f"{float(r['dur_us']):6.1f} |{float(r['bw_pct']):3.0f}%"
        g = lambda s, k: cells.get((s, k), " " * 17)
        print(f"{nt:>4} | {g('helion','G1'):>17} {g('baseline','G1'):>17} | {g('helion','G2'):>17} {g('baseline','G2'):>17}")
