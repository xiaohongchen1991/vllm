# SPDX-License-Identifier: Apache-2.0
"""Join the align=0 and align>0 ncu reports for the scenario-1 A/B.

The align>0 runs (reports/align/ncu_align_EP*_nt*.ncu-rep) keep the tuned
child GEMM configs and only change the root align_block_size to a value that
covers the max routed tokens per expert, so the real (non-idle) block count is
the same as packed and the only difference is dead CTAs. The align=0 reports
are the ones already in reports/ncu/.

Usage: python scripts/study_moe_bound/analyze_align_ab.py
"""
import csv
import glob
import json
import math
import os
import re
import sys


def load_ncu_report():
    pats = glob.glob("/usr/local/cuda*/nsight-compute*/extras/python/ncu_report.py")
    pats += glob.glob("/opt/nvidia/nsight-compute/*/extras/python/ncu_report.py")
    if not pats:
        raise SystemExit("ncu_report.py not found")
    sys.path.insert(0, os.path.dirname(pats[0]))
    import ncu_report

    return ncu_report


NCU = load_ncu_report()


def met(a, name):
    try:
        v = a.metric_by_name(name).as_double()
        return v if v == v else None
    except Exception:
        return None


def g1g2(path):
    """Return {(kind, occ#): metrics} for the two Helion GEMM launches."""
    rng = NCU.load_report(path).range_by_idx(0)
    out = {}
    n = 0
    for i in range(rng.num_actions()):
        a = rng.action_by_idx(i)
        if not a.name().startswith("_helion_moe_block_mm"):
            continue
        n += 1
        kind = f"G{n}"
        out[kind] = dict(
            dur=(met(a, "gpu__time_duration.sum") or 0) / 1000.0,
            read=(met(a, "dram__bytes_read.sum") or 0) / 1e6,
            grid=int(met(a, "launch__grid_size") or 0),
            thr=int(met(a, "launch__block_size") or 0),
            regs=int(met(a, "launch__registers_per_thread") or 0),
            smem=(met(a, "launch__shared_mem_per_block_dynamic") or 0) / 1024,
            bw=max(
                met(a, "dram__bytes_read.sum.pct_of_peak_sustained_elapsed") or 0,
                met(a, "dram__bytes_write.sum.pct_of_peak_sustained_elapsed") or 0,
            ),
            tensor=met(a, "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"),
            occ=met(a, "sm__warps_active.avg.pct_of_peak_sustained_active"),
            longsb=met(
                a,
                "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
            ),
        )
    return out


def next_pow2(n):
    return 1 << (n - 1).bit_length()


def main() -> None:
    cfg = json.load(open("vllm/kernels/helion/configs/mega_moe_block_mm/nvidia_b200.json"))
    entries = {
        (e["key"]["EP"], e["key"]["num_tokens"]): e for e in cfg if "key" in e
    }
    acct = {}
    for f in glob.glob("reports/align/align_EP*_nt*.log") + glob.glob("reports/ncu/ncu_EP*_nt*.log"):
        m = re.search(r"EP(\d+)_nt(\d+)", os.path.basename(f))
        mm = re.search(r"ACCT slots=(\d+) experts=(\d+)", open(f, errors="ignore").read())
        if m and mm:
            acct[(int(m.group(1)), int(m.group(2)))] = (int(mm.group(1)), int(mm.group(2)))

    rows = []
    for (ep, nt), e in sorted(entries.items()):
        a0 = f"reports/ncu/ncu_EP{ep}_nt{nt}.ncu-rep"
        aA = f"reports/align/ncu_align_EP{ep}_nt{nt}.ncu-rep"
        if not (os.path.exists(a0) and os.path.exists(aA)):
            continue
        root = e["config"]["root"]
        ch = e["config"]["children"]
        N = e["key"]["N"]
        K = e["key"]["K"]
        ep_ = ep
        align = root["align_block_size"]
        experts = acct.get((ep, nt), (None, None))[1]
        for kind, site, splitname, outdim, contraction in (
            ("G1", "moe_block_mm.0", "split_k_1", N, K),
            ("G2", "moe_block_mm.1", "split_k_2", K, N // 2),
        ):
            zero = g1g2(a0).get(kind)
            alt = g1g2(aA).get(kind)
            if not zero or not alt:
                continue
            c = ch[site]
            tiles = outdim // c["block_sizes"][1]
            sk = root.get(splitname, 1)
            kb = next_pow2(-(-contraction // sk))
            ks = -(-contraction // kb)
            f = tiles * ks
            blocks0 = zero["grid"] // f
            blocksA = alt["grid"] // f
            dead0 = 1 - experts / blocks0 if blocks0 else None
            deadA = 1 - experts / blocksA if blocksA else None
            rows.append(
                dict(
                    ep=ep, nt=nt, gemm=kind, align=align, experts=experts,
                    blocks0=blocks0, blocksA=blocksA, dead0=dead0, deadA=deadA,
                    dur0=zero["dur"], durA=alt["dur"],
                    bw0=zero["bw"], bwA=alt["bw"],
                    occ0=zero["occ"], occA=alt["occ"],
                    tens0=zero["tensor"], tensA=alt["tensor"],
                    ls0=zero["longsb"], lsA=alt["longsb"],
                    smem0=zero["smem"], smemA=alt["smem"],
                    thr0=zero["thr"], thrA=alt["thr"],
                    read0=zero["read"], readA=alt["read"],
                )
            )

    os.makedirs("reports/align", exist_ok=True)
    if rows:
        with open("reports/align/ab.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    hdr = (
        f"{'EP':>2} {'nt':>4} {'G':>2} {'align':>5} {'blk0':>5} {'blkA':>5} "
        f"{'dead0':>6} {'deadA':>6} | {'dur0':>7} {'durA':>7} {'Δ%':>6} | "
        f"{'bw0':>3} {'bwA':>3} | {'occ0':>5} {'occA':>5} | {'ls0':>4} {'lsA':>4} | "
        f"{'smem0':>6} {'smemA':>6}"
    )
    print(hdr)
    for r in rows:
        d = 100 * (r["durA"] / r["dur0"] - 1) if r["dur0"] else float("nan")
        print(
            f"{r['ep']:>2} {r['nt']:>4} {r['gemm']:>2} {r['align']:>5} "
            f"{r['blocks0']:>5} {r['blocksA']:>5} "
            f"{100*(r['dead0'] or 0):>5.0f}% {100*(r['deadA'] or 0):>5.0f}% | "
            f"{r['dur0']:>7.1f} {r['durA']:>7.1f} {d:>+5.1f}% | "
            f"{r['bw0']:>3.0f} {r['bwA']:>3.0f} | "
            f"{r['occ0']:>5.1f} {r['occA']:>5.1f} | "
            f"{(r['ls0'] or 0):>4.1f} {(r['lsA'] or 0):>4.1f} | "
            f"{r['smem0']:>6.1f} {r['smemA']:>6.1f}"
        )


if __name__ == "__main__":
    main()
