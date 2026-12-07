# SPDX-License-Identifier: Apache-2.0
"""Patch REPORT.md with the PDL-on tables and numbers."""
import csv

P = "reports/paper/REPORT.md"


def rows(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def wall_table() -> str:
    out = ["| EP | nt | Helion | baseline | speedup |", "|---|---|---|---|---|"]
    for r in sorted(rows("reports/paper/data/wall_both.csv"),
                    key=lambda r: (int(r["ep"]), int(r["nt"]))):
        out.append(f"| {r['ep']} | {r['nt']} | {float(r['helion_us']):.2f} | "
                   f"{float(r['base_us']):.2f} | {float(r['speedup_base_over_helion']):.3f} |")
    return "\n".join(out)


def stages_table() -> str:
    out = ["| EP | nt | route H/B | G1 H/B | act H/B | G2 H/B | combine H/B | zero H | Σ H/B |",
           "|---|---|---|---|---|---|---|---|---|"]
    d = rows("reports/paper/data/stages.csv")

    def v(r, k):
        return float(r["helion_" + k] or 0), float(r["base_" + k] or 0)

    for r in sorted(d, key=lambda r: (int(r["ep"]), int(r["nt"]))):
        ep, nt = int(r["ep"]), int(r["nt"])
        hr, br = v(r, "route")
        route = "-" if hr == 0 else f"{hr:.1f}"
        hc, bc = v(r, "combine")
        comb = "fused" if hc == 0 else f"{hc:.1f}"
        g1, b1 = v(r, "g1")
        a, ba = v(r, "act")
        g2, b2 = v(r, "g2")
        z = float(r["helion_zero"] or 0)
        out.append(f"| {ep} | {nt} | {route} / {br:.1f} | {g1:.1f} / {b1:.1f} | "
                   f"{a:.1f} / {ba:.1f} | {g2:.1f} / {b2:.1f} | {comb} / {bc:.1f} | "
                   f"{z:.1f} | {float(r['helion_total']):.1f} / {float(r['base_total']):.1f} |")
    return "\n".join(out)


def metrics_table(ep: int) -> str:
    d = rows("reports/paper/data/gemm_metrics.csv")
    by = {}
    for r in d:
        by.setdefault((int(r["ep"]), int(r["nt"])), {})[f"{r['side']}-{r['gemm']}"] = r

    def cell(r):
        if not r:
            return "-"
        tf = r["tflops"] if r["tflops"] != "" else "-"
        return (f"{float(r['bw']):.0f}\\|{float(r['tensor']):.0f}\\|{float(r['occ']):.0f}\\|"
                f"{float(r['sm']):.0f}\\|{tf}\\|{r['verdict']}")

    out = ["| nt | H-G1 | B-G1 | H-G2 | B-G2 |", "|---|---|---|---|---|"]
    for (e, nt), g in sorted(by.items()):
        if e != ep:
            continue
        out.append(f"| {nt} | {cell(g.get('helion-G1'))} | {cell(g.get('base-G1'))} | "
                   f"{cell(g.get('helion-G2'))} | {cell(g.get('base-G2'))} |")
    return "\n".join(out)


def sub(s: str, old: str, new: str) -> str:
    assert old in s, f"anchor not found: {old[:70]!r}"
    return s.replace(old, new, 1)


def main() -> None:
    s = open(P).read()

    # --- tables ---
    i = s.index("| EP | nt | Helion | baseline | speedup |")
    j = s.index("\n\nObservations:", i)
    s = s[:i] + wall_table() + s[j:]

    i = s.index("| EP | nt | route H/B |")
    j = s.index("\n\nKey observations:", i)
    s = s[:i] + stages_table() + s[j:]

    i = s.index("**EP = 8**")
    j = s.index("**EP = 1**", i)
    s = s[:i] + "**EP = 8**\n\n" + metrics_table(8) + "\n\n" + s[j:]

    i = s.index("**EP = 1**")
    j = s.index("\n\nObservations:", i)
    s = s[:i] + "**EP = 1**\n\n" + metrics_table(1) + s[j:]

    # --- abstract ---
    s = sub(s,
        "1. **End-to-end**, Helion is 3–6 % faster for EP=8 at nt 4–512 and 4–8 % faster for EP=1 at\n"
        "   nt 16–256, but loses at nt ≤ 2 (EP=8) and at nt=1024 (EP=8, −1.2 %); at EP=1 the largest\n"
        "   wins are nt=512 (+42 %) and nt=1024 (+26 %), where the baseline's GEMMs collapse.",
        "1. **End-to-end**, Helion is 3.5–11.2 % faster for EP=8 across nt 1–512 (largest at nt=16),\n"
        "   and only 0.6 % slower at nt=1024; at EP=1 it is faster in every shape, by 6–72 %\n"
        "   (nt=1: +72 %, nt=512: +45 %, nt=1024: +28 %), where the baseline's GEMMs collapse.")

    s = sub(s,
        "   baseline's GEMMs are the fastest in the study (EP=8 nt=1024: 124.9 µs / 67.1 µs vs Helion\n"
        "   158.0 / 100.1), but its activation (58.1 µs) and finalize (12.6 µs) stages cost far more\n"
        "   than Helion's fused epilogue/combine (6.6 µs, 0).",
        "   baseline's GEMMs are the fastest in the study (EP=8 nt=1024: 126.0 µs / 67.5 µs vs Helion\n"
        "   157.8 / 99.9), but its activation (58.0 µs) and finalize (12.5 µs) stages cost far more\n"
        "   than Helion's fused epilogue/combine (6.5 µs, 0).")

    s = sub(s,
        "   82 % / 76 % at EP=8. Helion's own GEMM times are nearly EP-invariant.",
        "   82 % / 76 % at EP=8. Helion's own GEMM times are nearly EP-invariant (at nt=512:\n"
        "   G1 139.3 vs 138.5 µs; G2 86.0 vs 73.7).")

    # --- provenance ---
    s = sub(s,
        "**Provenance.** The scenario-1 A/B (§7.1) was captured with PDL enabled; the stage, bottleneck\n"
        "and end-to-end campaigns were captured with PDL commented out (the current tree state); the PDL\n"
        "A/B (§6) compares those two tree states directly. Standalone child-GEMM experiments have no\n"
        "inter-kernel dependencies, so their PDL state is irrelevant.",
        "**Provenance.** All campaigns in this report were captured with PDL enabled, except the\n"
        "\"off\" side of the PDL A/B (§6), which compares the PDL-disabled build against the enabled\n"
        "one. Standalone child-GEMM experiments have no inter-kernel dependencies, so their PDL state\n"
        "is irrelevant.")

    # --- section 3 observations ---
    s = sub(s,
        "- EP=8: Helion wins the mid/large band by 1–6 %, loses at nt=1–2 (−7–8 %, latency-dominated)\n"
        "  and at nt=1024 (−1.2 %), where the baseline's GEMMs win by more than Helion's cheaper\n"
        "  auxiliary stages save.\n"
        "- EP=1: Helion wins every shape; the gap grows where the baseline's GEMM2 breaks down\n"
        "  (nt=512: 343 vs 242 µs) and stays ~4–8 % in the mid band.",
        "- EP=8: Helion wins every shape up to nt=512 by 3.5–11.2 %, and loses only at nt=1024\n"
        "  (−0.6 %), where the baseline's GEMMs win by slightly more than Helion's cheaper auxiliary\n"
        "  stages save. With PDL enabled the earlier small-nt loss disappears (nt=1: 42.9 µs off vs\n"
        "  38.7 µs on).\n"
        "- EP=1: Helion wins every shape; the gap is largest at nt=1 (+72 %), nt=512 (+45 %) and\n"
        "  nt=1024 (+28 %), where the baseline's GEMM2 breaks down, and stays 6–12 % in the mid band.")

    # --- section 4 observations ---
    s = sub(s,
        "  epilogue is never taken and `act` is always a separate 3–7 µs kernel. The top-k combine is\n"
        "  fused into GEMM2 in 27/28 cases; only EP=1 nt=2 launches `moe_sum` (4.1 µs).",
        "  epilogue is never taken and `act` is always a separate 2.9–6.5 µs kernel. The top-k combine\n"
        "  is fused into GEMM2 in 27/28 cases; only EP=1 nt=2 launches `moe_sum` (4.0 µs).")

    s = sub(s,
        "- **Zero-fill**: 1–2 launches, 2.2–8.1 µs total; the baseline has no equivalent.",
        "- **Zero-fill**: 1–2 launches, 2.2–9.5 µs total; the baseline has no equivalent.")

    s = sub(s,
        "- **Where the baseline wins at large nt** is its GEMMs (EP=8 nt=1024: 124.9/67.1 vs 158.0/100.1),\n"
        "  and **where it loses** is its auxiliary stages (act 58.1 µs and finalize 12.6 µs at the same\n"
        "  shape). Helion's fused epilogue + combine plus a cheaper activation is worth ≈64 µs there.",
        "- **Where the baseline wins at large nt** is its GEMMs (EP=8 nt=1024: 126.0/67.5 vs\n"
        "  157.8/99.9, a 64 µs advantage), and **where it loses** is its auxiliary stages (act 58.0 µs\n"
        "  and finalize 12.5 µs at the same shape, versus Helion's 25.5 µs of route+act+zero — a 53 µs\n"
        "  Helion advantage). The two nearly cancel, leaving the baseline 1.6 µs ahead there.")

    # --- section 5 observations ---
    s = sub(s,
        "  19–38 %, Helion 2–35 %), SM throughput peaks at 50 % (baseline), well below the 60 % compute",
        "  19–37 %, Helion 2–36 %), SM throughput peaks at 50 % (baseline), well below the 60 % compute")

    s = sub(s,
        "  25 %, 96–176 TFLOP/s): its K loop has only `I/128 = 2` iterations, so a 6–8-stage pipeline is",
        "  25 %, 96.1–176.2 TFLOP/s): its K loop has only `I/128 = 2` iterations, so a 6–8-stage pipeline is")

    # --- section 7.2 ---
    s = sub(s,
        "- **Helion is nearly EP-invariant**: at nt=512, G1 140.6 µs (EP=1) vs 138.2 (EP=8); G2 88.5 vs\n"
        "  76.0. The speedup difference is the baseline moving, not Helion.",
        "- **Helion is nearly EP-invariant**: at nt=512, G1 139.3 µs (EP=1) vs 138.5 (EP=8); G2 86.0 vs\n"
        "  73.7. The baseline, by contrast, is 188.0 vs 126.9 µs on G1 and 132.3 vs 67.0 µs on G2.")

    # --- section 8 threats ---
    s = sub(s,
        "- **Provenance varies**: the scenario-1 A/B predates the PDL ablation; the stage/bottleneck/\n"
        "  end-to-end campaigns predate neither. Effects studied are larger than the ~1–2 % PDL term,\n"
        "  except in the PDL section itself.",
        "- **PDL is on for all tables except the off side of the §6 A/B**; the PDL term is 1–2 % at\n"
        "  large nt and up to 18 % at small nt, so cross-table comparisons at small nt should account\n"
        "  for it (all tables here use the same PDL-on setting).")

    # --- recommendation wording ---
    s = sub(s,
        "4. **Do not fold `fuse_act_quant` with split-K**: it is not taken when `split_k_1 > 1`\n"
        "   (all nine such configs here keep a separate 3–7 µs epilogue).",
        "4. **Do not fold `fuse_act_quant` with split-K**: it is not taken when `split_k_1 > 1`\n"
        "   (all nine such configs here keep a separate 2.9–6.5 µs epilogue).")

    open(P, "w").write(s)
    print("REPORT.md updated")


if __name__ == "__main__":
    main()
