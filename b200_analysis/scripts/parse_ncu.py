# SPDX-License-Identifier: Apache-2.0
"""Turn reports/ncu/ncu_EP*_nt*.ncu-rep into a per-kernel CSV.

Usage: python scripts/study_moe_bound/parse_ncu.py > reports/kernels.csv

Needs the ncu python bindings (ship with Nsight Compute).
"""
import glob
import os
import re
import sys


def _load_ncu_report():
    pats = glob.glob("/usr/local/cuda*/nsight-compute*/extras/python/ncu_report.py")
    pats += glob.glob("/opt/nvidia/nsight-compute/*/extras/python/ncu_report.py")
    if not pats:
        raise SystemExit("ncu_report.py not found; install Nsight Compute")
    # _ncu_report is a native extension next to ncu_report.py, so its directory
    # has to be importable.
    sys.path.insert(0, os.path.dirname(pats[0]))
    import ncu_report

    return ncu_report


N, K, I = 4096, 6144, 2048      # gate_up width, hidden, intermediate (EP shape)
N1, K1, I1 = 512, 6144, 256     # non-EP shape


def met(a, name):
    try:
        v = a.metric_by_name(name).as_double()
        return v if v == v else None
    except Exception:
        return None


def main() -> None:
    ncu = _load_ncu_report()
    print(
        "ep,nt,side,kernel,dur_us,read_MB,write_MB,gbps,bw_pct,"
        "tensor_pct,sm_pct,lsu_pct,occ_pct,longsb,grid,threads,regs,smem_KB,tflops"
    )
    for rep in sorted(glob.glob("reports/ncu/ncu_EP*_nt*.ncu-rep")):
        m = re.search(r"EP(\d+)_nt(\d+)", rep)
        ep, nt = int(m.group(1)), int(m.group(2))
        slots = None
        log = rep.replace(".ncu-rep", ".log")
        if os.path.exists(log):
            mm = re.search(r"ACCT slots=(\d+)", open(log).read())
            slots = int(mm.group(1)) if mm else None
        Nc, Kc, Ic = (N, K, I) if ep == 8 else (N1, K1, I1)
        rng = ncu.load_report(rep).range_by_idx(0)
        cnt = {}
        hel = 0
        for i in range(rng.num_actions()):
            a = rng.action_by_idx(i)
            name = a.name()
            is_hel = name.startswith("_helion_")
            cap = 2 if (is_hel and "moe_block_mm" in name) else 1
            if cnt.get(name, 0) >= cap:
                continue
            cnt[name] = cnt.get(name, 0) + 1
            side = "helion" if is_hel else "baseline"
            if is_hel and "moe_block_mm" in name:
                hel += 1
                kind = f"G{hel}"
            elif name.startswith("bmm_E4m3"):
                kind = "G1"
            elif name.startswith("bmm_Bfloat16"):
                kind = "G2"
            elif "moe_route" in name or "routingIndices" in name:
                kind = "route"
            elif "moe_silu" in name or "activationDeep" in name:
                kind = "actquant"
            elif "moe_sum" in name or "finalize" in name:
                kind = "combine"
            else:
                kind = name[:12]
            d = met(a, "gpu__time_duration.sum") or 0
            dur = d / 1000.0
            rd = (met(a, "dram__bytes_read.sum") or 0) / 1e6
            wr = (met(a, "dram__bytes_write.sum") or 0) / 1e6
            gbps = (rd + wr) * 1e3 / dur if dur else 0
            bw = max(
                met(a, "dram__bytes_read.sum.pct_of_peak_sustained_elapsed") or 0,
                met(a, "dram__bytes_write.sum.pct_of_peak_sustained_elapsed") or 0,
            )
            tflops = ""
            if kind in ("G1", "G2") and slots:
                fl = 2.0 * slots * (Nc * Kc if kind == "G1" else Kc * Ic)
                tflops = f"{fl / dur / 1e6:.1f}" if dur else ""
            def f(k):
                v = met(a, k)
                return "" if v is None else f"{v:.1f}"
            print(
                f"{ep},{nt},{side},{kind},{dur:.2f},{rd:.0f},{wr:.1f},{gbps:.0f},{bw:.0f},"
                f"{f('sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed')},"
                f"{f('sm__throughput.avg.pct_of_peak_sustained_elapsed')},"
                f"{f('sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active')},"
                f"{f('sm__warps_active.avg.pct_of_peak_sustained_active')},"
                f"{f('smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio')},"
                f"{int(met(a, 'launch__grid_size') or 0)},{int(met(a, 'launch__block_size') or 0)},"
                f"{int(met(a, 'launch__registers_per_thread') or 0)},"
                f"{(met(a, 'launch__shared_mem_per_block_dynamic') or 0) / 1024:.1f},{tflops}"
            )


if __name__ == "__main__":
    main()
