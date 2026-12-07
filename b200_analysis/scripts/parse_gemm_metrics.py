# SPDX-License-Identifier: Apache-2.0
"""GEMM1/GEMM2 bottleneck metrics, Helion vs baseline, for every case.

Same metric set and verdict rule as the earlier bottleneck tables:
  compute  if tensor% >= 40 or sm% >= 60
  mem(sat) if %BW >= 75
  mem      if 55 <= %BW < 75
  latency  if %BW < 40 or occ% < 15
  mixed    otherwise
"""
import csv
import glob
import os
import re
import sys


def load_ncu():
    pats = glob.glob("/usr/local/cuda*/nsight-compute*/extras/python/ncu_report.py")
    pats += glob.glob("/opt/nvidia/nsight-compute/*/extras/python/ncu_report.py")
    sys.path.insert(0, os.path.dirname(pats[0]))
    import ncu_report

    return ncu_report


NCU = load_ncu()


def met(a, name):
    try:
        v = a.metric_by_name(name).as_double()
        return v if v == v else None
    except Exception:
        return None


def verdict(bw, tensor, occ, sm):
    if (tensor or 0) >= 40 or (sm or 0) >= 60:
        return "compute"
    if bw >= 75:
        return "mem(sat)"
    if bw >= 55:
        return "mem"
    if bw < 40 or occ < 15:
        return "latency"
    return "mixed"


def main() -> None:
    rows = []
    for rep in sorted(
        glob.glob("reports/gemm_metrics/ncu_EP*_nt*.ncu-rep"),
        key=lambda p: tuple(int(x) for x in re.search(r"EP(\d+)_nt(\d+)", p).groups()),
    ):
        ep, nt = (int(x) for x in re.search(r"EP(\d+)_nt(\d+)", rep).groups())
        log = rep.replace(".ncu-rep", ".log")
        slots = None
        if os.path.exists(log):
            m = re.search(r"ACCT slots=(\d+)", open(log, errors="ignore").read())
            slots = int(m.group(1)) if m else None
        N, K = (4096, 6144) if ep == 8 else (512, 6144)
        I = N // 2
        rng = NCU.load_report(rep).range_by_idx(0)
        hg = 0
        for i in range(rng.num_actions()):
            a = rng.action_by_idx(i)
            name = a.name()
            if name.startswith("_helion") and "moe_block_mm" in name:
                hg += 1
                side, gemm = "helion", f"G{hg}"
            elif name.startswith("bmm_E4m3"):
                side, gemm = "base", "G1"
            elif name.startswith("bmm_Bfloat16"):
                side, gemm = "base", "G2"
            else:
                continue
            d = (met(a, "gpu__time_duration.sum") or 0) / 1000.0
            rd = (met(a, "dram__bytes_read.sum") or 0) / 1e6
            wr = (met(a, "dram__bytes_write.sum") or 0) / 1e6
            bw = max(
                met(a, "dram__bytes_read.sum.pct_of_peak_sustained_elapsed") or 0,
                met(a, "dram__bytes_write.sum.pct_of_peak_sustained_elapsed") or 0,
            )
            tensor = met(a, "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed") or 0
            sm = met(a, "sm__throughput.avg.pct_of_peak_sustained_elapsed") or 0
            occ = met(a, "sm__warps_active.avg.pct_of_peak_sustained_active") or 0
            lsu = met(a, "sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active") or 0
            lsb = met(
                a, "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"
            ) or 0
            tflops = ""
            if slots:
                fl = 2.0 * slots * (N * K if gemm == "G1" else K * I)
                tflops = round(fl / d / 1e6, 1) if d else ""
            rows.append(
                dict(
                    ep=ep, nt=nt, side=side, gemm=gemm, dur=d, read=rd, write=wr,
                    gbps=round((rd + wr) * 1e3 / d, 0) if d else 0,
                    bw=round(bw, 0), tensor=round(tensor, 1), sm=round(sm, 1),
                    occ=round(occ, 1), lsu=round(lsu, 1), longsb=round(lsb, 1),
                    grid=int(met(a, "launch__grid_size") or 0),
                    threads=int(met(a, "launch__block_size") or 0),
                    regs=int(met(a, "launch__registers_per_thread") or 0),
                    smem=round((met(a, "launch__shared_mem_per_block_dynamic") or 0) / 1024, 1),
                    tflops=tflops,
                    verdict=verdict(bw, tensor, occ, sm),
                )
            )

    if rows:
        with open("reports/gemm_metrics/gemm_metrics.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    by = {}
    for r in rows:
        by.setdefault((r["ep"], r["nt"]), {})[f"{r['side']}-{r['gemm']}"] = r

    def cell(r):
        if not r:
            return "-"
        tf = f"{r['tflops']}" if r["tflops"] != "" else "-"
        return f"{r['bw']:.0f}|{r['tensor']:.0f}|{r['occ']:.0f}|{r['sm']:.0f}|{tf}|{r['verdict']}"

    print("cell = %BW | tensor% | occ% | sm% | TFLOP/s | verdict")
    print(f"{'EP':>2} {'nt':>5} | {'H-G1':>28} {'B-G1':>28} | {'H-G2':>28} {'B-G2':>28}")
    for (ep, nt), g in sorted(by.items()):
        print(
            f"{ep:>2} {nt:>5} | {cell(g.get('helion-G1')):>28} {cell(g.get('base-G1')):>28} | "
            f"{cell(g.get('helion-G2')):>28} {cell(g.get('base-G2')):>28}"
        )


if __name__ == "__main__":
    main()
