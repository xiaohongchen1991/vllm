# SPDX-License-Identifier: Apache-2.0
"""Build the derived CSVs bundled in reports/paper/data."""
import csv
import glob
import json
import os
import re
import sys

OUT = "reports/paper/data"
CFG = "vllm/kernels/helion/configs/mega_moe_block_mm/nvidia_b200.json"


def scenario1() -> None:
    cfg = {
        (e["key"]["EP"], e["key"]["num_tokens"]): e["config"]
        for e in json.load(open(CFG))
        if "key" in e
    }
    pat = re.compile(
        r"\s*(\d)\s+(\d+)\s+(G[12])\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)%\s*\|"
        r"\s*([\d.]+)\s+([\d.]+)\s+([+-][\d.]+)%\s*\|\s*(\d+)\s+(\d+)\s*\|"
        r"\s*([\d.]+)\s+([\d.]+)\s*\|\s*(\d+)\s+(\d+)"
    )
    rows = []
    for line in open("reports/align3/ab.txt"):
        m = pat.match(line)
        if not m:
            continue
        g = m.groups()
        ep, nt, gemm, al, exp, b0, bA, _dead, d0, dA, dpct, bw0, bwA, o0, oA, gr0, grA = g
        site = "moe_block_mm.0" if gemm == "G1" else "moe_block_mm.1"
        lo = cfg[(int(ep), int(nt))]["children"][site].get("loop_orders")
        dispatch = "tail" if (lo and lo[0][-1] == 0) else "spread"
        ep, nt, al, exp, b0, bA = int(ep), int(nt), int(al), int(exp), int(b0), int(bA)
        rows.append(
            dict(
                ep=ep, nt=nt, gemm=gemm, align=al, experts=exp,
                blocks_packed=b0, blocks_aligned=bA,
                dead_packed_pct=round(100 * (1 - exp / b0), 1),
                dead_aligned_pct=round(100 * (1 - exp / bA), 1),
                dur_packed_us=float(d0), dur_aligned_us=float(dA),
                delta_pct=float(dpct), bw_packed=int(bw0), bw_aligned=int(bwA),
                occ_packed=float(o0), occ_aligned=float(oA),
                grid_packed=int(gr0), grid_aligned=int(grA), dispatch=dispatch,
            )
        )
    with open(f"{OUT}/scenario1.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("scenario1 rows:", len(rows))


def pdl() -> None:
    def load(p):
        d = {}
        for line in open(p):
            a = line.strip().split(",")
            if len(a) == 3 and "FAIL" not in a[2]:
                d[(int(a[0]), int(a[1]))] = float(a[2])
        return d

    o1, n1 = load("reports/pdl/off.csv"), load("reports/pdl/on.csv")
    o2, n2 = load("reports/pdl2/off.csv"), load("reports/pdl2/on.csv")
    rows = []
    for k in sorted(set(o1) & set(n1) & set(o2) & set(n2)):
        rows.append(
            dict(
                ep=k[0], nt=k[1],
                off_run1_us=o1[k], on_run1_us=n1[k],
                delta_run1_pct=round(100 * (n1[k] / o1[k] - 1), 1),
                off_run2_us=o2[k], on_run2_us=n2[k],
                delta_run2_pct=round(100 * (n2[k] / o2[k] - 1), 1),
            )
        )
    with open(f"{OUT}/pdl_ab.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("pdl rows:", len(rows))


DEEP = [
    ("EP8 nt16 G1 packed", "reports/codegen/g1_16_packed.ncu-rep"),
    ("EP8 nt16 G1 aligned spread", "reports/codegen/g1_16_aligned.ncu-rep"),
    ("EP8 nt48 G1 packed", "reports/codegen/g1_48_packed.ncu-rep"),
    ("EP8 nt48 G1 aligned spread", "reports/codegen/g1_48_spread.ncu-rep"),
    ("EP8 nt48 G1 aligned tail", "reports/codegen/g1_48_tail.ncu-rep"),
    ("EP8 nt48 G1 aligned, loop order patched", "reports/codegen/g1_align_lo.ncu-rep"),
    ("EP8 nt48 G1 aligned, gdc_wait removed", "reports/standalone/nowait_al8_g1.ncu-rep"),
    ("EP8 nt48 G1 aligned, in-loop release removed", "reports/standalone/norel_al8_g1.ncu-rep"),
    ("EP8 nt48 G1 packed (probe)", "reports/standalone/pipe_al0_g1.ncu-rep"),
    ("EP8 nt48 G1 aligned (probe)", "reports/standalone/pipe_al8_g1.ncu-rep"),
    ("EP8 nt512 G2 packed", "reports/codegen/g2_512_packed.ncu-rep"),
    ("EP8 nt512 G2 aligned tail", "reports/codegen/g2_512_aligned.ncu-rep"),
    ("EP8 nt512 G2 aligned interleaved", "reports/codegen/g2_512_aligned_interleaved.ncu-rep"),
    ("EP8 nt256 G2 packed", "reports/codegen/g2_256_packed.ncu-rep"),
    ("EP8 nt256 G2 aligned tail", "reports/codegen/g2_256_aligned.ncu-rep"),
    ("EP8 nt512 G2 guard-commit build", "reports/codegen/with_nt512_g2.ncu-rep"),
    ("EP8 nt512 G2 pre-guard build", "reports/codegen/without_nt512_g2.ncu-rep"),
    ("EP8 nt512 G2 post-revert build", "reports/codegen/now_nt512_g2.ncu-rep"),
]


def deepdive() -> None:
    pats = glob.glob("/usr/local/cuda*/nsight-compute*/extras/python/ncu_report.py")
    pats += glob.glob("/opt/nvidia/nsight-compute/*/extras/python/ncu_report.py")
    sys.path.insert(0, os.path.dirname(pats[0]))
    import ncu_report

    def met(a, n):
        try:
            v = a.metric_by_name(n).as_double()
            return v if v == v else None
        except Exception:
            return None

    rows = []
    for label, path in DEEP:
        if not os.path.exists(path):
            continue
        rng = ncu_report.load_report(path).range_by_idx(0)
        best = None
        for i in range(rng.num_actions()):
            a = rng.action_by_idx(i)
            if "moe_block_mm" not in a.name():
                continue
            d = (met(a, "gpu__time_duration.sum") or 0) / 1000
            row = dict(
                label=label, source=path, dur_us=round(d, 1),
                grid=int(met(a, "launch__grid_size") or 0),
                smem_KB=round((met(a, "launch__shared_mem_per_block_dynamic") or 0) / 1024, 1),
                regs=int(met(a, "launch__registers_per_thread") or 0),
                dram_MB=round((met(a, "dram__bytes_read.sum") or 0) / 1e6, 0),
                inst_M=round((met(a, "smsp__inst_executed.sum") or 0) / 1e6, 1),
                uniform_M=round((met(a, "smsp__inst_executed_pipe_uniform.sum") or 0) / 1e6, 1),
                lsu_M=round((met(a, "smsp__inst_executed_pipe_lsu.sum") or 0) / 1e6, 1),
                fma_M=round((met(a, "smsp__inst_executed_pipe_fma.sum") or 0) / 1e6, 1),
                occ_pct=round(met(a, "sm__warps_active.avg.pct_of_peak_sustained_active") or 0, 1),
            )
            if best is None or d > best["dur_us"]:
                best = row
        if best:
            rows.append(best)
    with open(f"{OUT}/deepdive.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("deepdive rows:", len(rows))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    scenario1()
    pdl()
    deepdive()
