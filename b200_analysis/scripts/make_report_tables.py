# SPDX-License-Identifier: Apache-2.0
"""Build REPORT.md table blocks from the current CSVs (functions return strings)."""
import csv


def _rows(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def wall_table() -> str:
    out = ["| EP | nt | Helion | baseline | speedup |", "|---|---|---|---|---|"]
    for r in sorted(_rows("reports/paper/data/wall_both.csv"),
                    key=lambda r: (int(r["ep"]), int(r["nt"]))):
        out.append(f"| {r['ep']} | {r['nt']} | {float(r['helion_us']):.2f} | "
                   f"{float(r['base_us']):.2f} | {float(r['speedup_base_over_helion']):.3f} |")
    return "\n".join(out)


def stages_table() -> str:
    walls = {(int(r["ep"]), int(r["nt"])): r for r in _rows("reports/paper/data/wall_both.csv")}
    out = ["| EP | nt | route H/B | G1 H/B | act H/B | G2 H/B | combine H/B | zero H | "
           "Σ iso H/B | wall H/B | Σ iso − wall H/B |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    d = _rows("reports/paper/data/stages.csv")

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
        w = walls.get((ep, nt))
        if w:
            wall = f"{float(w['helion_us']):.1f} / {float(w['base_us']):.1f}"
            excess = (f"{float(r['helion_total']) - float(w['helion_us']):+.1f} / "
                      f"{float(r['base_total']) - float(w['base_us']):+.1f}")
        else:
            wall = "-"
            excess = "-"
        out.append(f"| {ep} | {nt} | {route} / {br:.1f} | {g1:.1f} / {b1:.1f} | "
                   f"{a:.1f} / {ba:.1f} | {g2:.1f} / {b2:.1f} | {comb} / {bc:.1f} | "
                   f"{z:.1f} | {float(r['helion_total']):.1f} / {float(r['base_total']):.1f} | "
                   f"{wall} | {excess} |")
    return "\n".join(out)


def metrics_table(ep: int) -> str:
    by = {}
    for r in _rows("reports/paper/data/gemm_metrics.csv"):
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


if __name__ == "__main__":
    import sys

    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "wall"):
        print(wall_table())
    if which in ("all", "stages"):
        print(stages_table())
    if which in ("all", "metrics"):
        print(metrics_table(8))
        print()
        print(metrics_table(1))
