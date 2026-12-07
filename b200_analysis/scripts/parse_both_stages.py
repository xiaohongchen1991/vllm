# SPDX-License-Identifier: Apache-2.0
"""Per-sub-kernel latency, Helion vs TRT-LLM baseline, from reports/both/."""
import csv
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


def stages(report):
    rng = NCU.load_report(report).range_by_idx(0)
    H = dict(route=0.0, G1=0.0, act=0.0, G2=0.0, combine=0.0, zero=0.0)
    B = dict(route=0.0, G1=0.0, act=0.0, G2=0.0, combine=0.0, other=0.0)
    hg = 0
    other = {}
    for i in range(rng.num_actions()):
        a = rng.action_by_idx(i)
        name = a.name()
        d = dur(a)
        if d is None:
            continue
        if "moe_block_mm" in name and name.startswith("_helion"):
            hg += 1
            H["G1" if hg == 1 else "G2"] += d
        elif name.startswith("_helion_moe_route"):
            H["route"] += d
        elif name.startswith("_helion_moe_silu"):
            H["act"] += d
        elif name.startswith("_helion_moe_sum"):
            H["combine"] += d
        elif "_zero_kernel" in name:
            H["zero"] += d
        elif name.startswith("bmm_E4m3"):
            B["G1"] += d
        elif name.startswith("bmm_Bfloat16"):
            B["G2"] += d
        elif "activationDeepSeek" in name:
            B["act"] += d
        elif "routingIndices" in name:
            B["route"] += d
        elif "finalizeKernel" in name:
            B["combine"] += d
        else:
            other[name] = other.get(name, 0.0) + d
    B["other"] = sum(other.values())
    return H, B, other


def fmt(hv: float, bv: float, h_flag: str | None = None) -> str:
    h = h_flag if h_flag else (f"{hv:.1f}" if hv else "-")
    b = f"{bv:.1f}" if bv else "-"
    return f"{h} / {b}"


def main() -> None:
    cfg = {
        (e["key"]["EP"], e["key"]["num_tokens"]): e["config"]["root"]
        for e in json.load(open(CONFIG))
        if "key" in e
    }
    rows = []
    for rep in sorted(
        glob.glob("reports/both/ncu_EP*_nt*.ncu-rep"),
        key=lambda p: tuple(int(x) for x in re.search(r"EP(\d+)_nt(\d+)", p).groups()),
    ):
        ep, nt = (int(x) for x in re.search(r"EP(\d+)_nt(\d+)", rep).groups())
        root = cfg.get((ep, nt), {})
        fq_eff = bool(root.get("fuse_act_quant")) and root.get("split_k_1", 1) == 1
        fms = bool(root.get("fuse_moe_sum"))
        H, B, other = stages(rep)
        hs = sum(H.values())
        bs = sum(B.values())
        rows.append(dict(ep=ep, nt=nt, H=H, B=B, hs=hs, bs=bs, other=other,
                         fq_eff=fq_eff, fms=fms))
        if other:
            print(f"note EP{ep} nt{nt} unclassified: {other}")

    with open("reports/both/stages.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ep", "nt",
                    "helion_route", "helion_g1", "helion_act", "helion_g2",
                    "helion_combine", "helion_zero", "helion_total",
                    "base_route", "base_g1", "base_act", "base_g2",
                    "base_combine", "base_other", "base_total"])
        for r in rows:
            H, B = r["H"], r["B"]
            w.writerow([r["ep"], r["nt"], *(f"{H[k]:.3f}" for k in
                       ("route", "G1", "act", "G2", "combine", "zero")),
                       f"{r['hs']:.3f}", *(f"{B[k]:.3f}" for k in
                       ("route", "G1", "act", "G2", "combine", "other")),
                       f"{r['bs']:.3f}"])

    print(f"{'EP':>2} {'nt':>5} | {'route H/B':>15} {'G1 H/B':>15} {'act H/B':>13} "
          f"{'G2 H/B':>15} {'comb H/B':>14} {'zero H':>7} {'sum H/B':>16}")
    for r in rows:
        H, B = r["H"], r["B"]
        route = fmt(H["route"], B["route"], "-" if not H["route"] else None)
        comb = fmt(H["combine"], B["combine"], "fused" if r["fms"] else None)
        zero = f"{H['zero']:.1f}" if H["zero"] else "-"
        total = f"{r['hs']:.1f} / {r['bs']:.1f}"
        print(f"{r['ep']:>2} {r['nt']:>5} | {route:>15} "
              f"{fmt(H['G1'], B['G1']):>15} {fmt(H['act'], B['act']):>13} "
              f"{fmt(H['G2'], B['G2']):>15} {comb:>14} {zero:>7} {total:>16}")


if __name__ == "__main__":
    main()
