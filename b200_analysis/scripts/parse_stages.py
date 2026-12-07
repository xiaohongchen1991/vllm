# SPDX-License-Identifier: Apache-2.0
"""Per-sub-kernel latency table from reports/stages/*.ncu-rep.

The Helion composite launches route, GEMM1, the act-quant epilogue, GEMM2 and
the combine, plus a zero-fill kernel when split-K or the fused combine needs a
pre-zeroed output. Some stages are fused away:
  * act-quant is fused into GEMM1 only when fuse_act_quant and split_k_1 == 1;
  * the combine is fused into GEMM2 when fuse_moe_sum is set.
"""
import glob
import json
import os
import re
import sys

CONFIG = "vllm/kernels/helion/configs/mega_moe_block_mm/nvidia_b200.json"


def load_ncu():
    pats = glob.glob("/usr/local/cuda*/nsight-compute*/extras/python/ncu_report.py")
    pats += glob.glob("/opt/nvidia/nsight-compute/*/extras/python/ncu_report.py")
    sys.path.insert(0, os.path.dirname(pats[0]))
    import ncu_report

    return ncu_report


NCU = load_ncu()


def dur(a):
    try:
        return a.metric_by_name("gpu__time_duration.sum").as_double() / 1000.0
    except Exception:
        return None


def stages(report: str) -> dict:
    rng = NCU.load_report(report).range_by_idx(0)
    out = {"route": 0.0, "G1": 0.0, "act": 0.0, "G2": 0.0, "combine": 0.0, "zero": 0.0}
    g = 0
    n_zero = 0
    unknown = []
    for i in range(rng.num_actions()):
        a = rng.action_by_idx(i)
        name = a.name()
        d = dur(a)
        if d is None:
            continue
        if "moe_route" in name:
            out["route"] += d
        elif "moe_block_mm" in name:
            g += 1
            out["G1" if g == 1 else "G2"] += d
        elif "moe_silu" in name:
            out["act"] += d
        elif "moe_sum" in name:
            out["combine"] += d
        elif "_zero_kernel" in name:
            out["zero"] += d
            n_zero += 1
        else:
            unknown.append(name)
    out["n_zero"] = n_zero
    out["last_gemm_order"] = g
    return out, unknown


def main() -> None:
    cfg = {
        (e["key"]["EP"], e["key"]["num_tokens"]): e["config"]["root"]
        for e in json.load(open(CONFIG))
        if "key" in e
    }
    rows = []
    for rep in sorted(
        glob.glob("reports/stages/ncu_EP*_nt*.ncu-rep"),
        key=lambda p: tuple(int(x) for x in re.search(r"EP(\d+)_nt(\d+)", p).groups()),
    ):
        ep, nt = (int(x) for x in re.search(r"EP(\d+)_nt(\d+)", rep).groups())
        root = cfg.get((ep, nt), {})
        fq = bool(root.get("fuse_act_quant"))
        sk1 = root.get("split_k_1", 1)
        fq_eff = fq and sk1 == 1
        fms = bool(root.get("fuse_moe_sum"))
        s, unknown = stages(rep)
        total = s["route"] + s["G1"] + s["act"] + s["G2"] + s["combine"] + s["zero"]
        rows.append(
            dict(
                ep=ep, nt=nt, align=root.get("align_block_size"),
                sk1=sk1, sk2=root.get("split_k_2", 1),
                fq=fq, fq_eff=fq_eff, fms=fms,
                route=s["route"], G1=s["G1"], act=s["act"], G2=s["G2"],
                combine=s["combine"], zero=s["zero"], n_zero=s["n_zero"],
                total=total, unknown=",".join(unknown),
            )
        )

    cols = list(rows[0]) if rows else []
    if rows:
        with open("reports/stages/stages.csv", "w", newline="") as fh:
            import csv

            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    def cell(v, fused):
        if fused:
            return "fused"
        return f"{v:.1f}" if v else "-"

    print(
        f"{'EP':>2} {'nt':>5} {'al':>4} {'sk1/2':>7} | {'route':>6} {'G1':>7} "
        f"{'act':>6} {'G2':>7} {'combine':>7} {'zero':>6} {'sum':>7}"
    )
    for r in rows:
        act = cell(r["act"], r["fq_eff"])
        comb = "fused" if r["fms"] else (f"{r['combine']:.1f}" if r["combine"] else "-")
        zero = f"{r['zero']:.1f}" if r["zero"] else "-"
        print(
            f"{r['ep']:>2} {r['nt']:>5} {r['align']:>4} {r['sk1']}/{r['sk2']:<5} | "
            f"{r['route']:>6.1f} {r['G1']:>7.1f} {act:>6} {r['G2']:>7.1f} {comb:>7} "
            f"{zero:>6} {r['total']:>7.1f}"
        )
    bad = [r for r in rows if r["unknown"]]
    if bad:
        print("\nunknown kernels:", {(r["ep"], r["nt"]): r["unknown"] for r in bad})


if __name__ == "__main__":
    main()
