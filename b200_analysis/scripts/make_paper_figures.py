# SPDX-License-Identifier: Apache-2.0
"""Figures for reports/paper from the derived CSVs."""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "reports/paper/figures"
DATA = "reports/paper/data"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update(
    {
        "figure.dpi": 160,
        "font.size": 8,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.2,
        "lines.markersize": 3,
    }
)


def rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def fig_speedup() -> None:
    d = {(int(r["ep"]), int(r["nt"])): r for r in rows(f"{DATA}/wall_both.csv")}
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for ep, style in ((8, "-o"), (1, "-s")):
        pts = sorted((nt, float(r["base_us"]) / float(r["helion_us"]))
                     for (e, nt), r in d.items() if e == ep)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], style, label=f"EP={ep}")
    ax.axhline(1.0, color="0.4", linewidth=0.8, linestyle="--")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("num_tokens")
    ax.set_ylabel("baseline / Helion wall")
    ax.set_title("End-to-end speedup (>1: Helion faster)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_speedup.png")
    plt.close(fig)


def fig_stages() -> None:
    d = {(int(r["ep"]), int(r["nt"])): r for r in rows(f"{DATA}/stages.csv")}
    picks = [(8, 128), (8, 1024), (1, 128), (1, 1024)]
    stages = ["route", "G1", "act", "G2", "combine", "zero"]
    labels = ["route", "GEMM1", "act-quant", "GEMM2", "combine", "zero"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.4), sharey=False)
    for ax, (ep, nt) in zip(axes.flat, picks):
        r = d.get((ep, nt))
        if not r:
            continue
        h = [float(r[f"helion_{s.lower()}"] or 0) for s in stages]
        b = [float(r["base_other" if s == "zero" else f"base_{s.lower()}"] or 0) for s in stages]
        x = range(len(stages))
        ax.bar([i - 0.2 for i in x], h, width=0.4, label="Helion", color="#4C72B0")
        ax.bar([i + 0.2 for i in x], b, width=0.4, label="baseline", color="#DD8452")
        ax.set_xticks(list(x), labels, rotation=25, ha="right")
        ax.set_title(f"EP={ep}, nt={nt}", fontsize=8)
        ax.set_ylabel("µs")
    axes.flat[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Per-sub-kernel latency", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_stages.png")
    plt.close(fig)


def fig_pdl() -> None:
    d = rows(f"{DATA}/pdl_ab.csv")
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for ep, style in ((8, "-o"), (1, "-s")):
        pts = sorted((int(r["nt"]), float(r["delta_run1_pct"]))
                     for r in d if int(r["ep"]) == ep)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], style, label=f"EP={ep}")
    ax.axhline(0, color="0.4", linewidth=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("num_tokens")
    ax.set_ylabel("wall change with PDL on (%)")
    ax.set_title("PDL: negative is better")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_pdl.png")
    plt.close(fig)


def fig_bw() -> None:
    d = rows(f"{DATA}/gemm_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, ep in zip(axes, (8, 1)):
        for side, gemm, style in (
            ("helion", "G1", "-o"), ("base", "G1", "--o"),
            ("helion", "G2", "-s"), ("base", "G2", "--s"),
        ):
            pts = sorted((int(r["nt"]), float(r["bw"])) for r in d
                         if int(r["ep"]) == ep and r["side"] == side and r["gemm"] == gemm)
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], style,
                        label=f"{'H' if side == 'helion' else 'B'}-{gemm}")
        ax.set_xscale("log", base=2)
        ax.set_title(f"EP={ep}")
        ax.set_xlabel("num_tokens")
        ax.axhline(75, color="0.6", linewidth=0.6, linestyle=":")
    axes[0].set_ylabel("%DRAM BW")
    axes[0].legend(frameon=False, fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_bw.png")
    plt.close(fig)


if __name__ == "__main__":
    if os.path.exists(f"{DATA}/wall_both.csv"):
        fig_speedup()
    fig_stages()
    fig_pdl()
    fig_bw()
    print("figures written to", OUT)
