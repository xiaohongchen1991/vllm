# SPDX-License-Identifier: Apache-2.0
"""Patch REPORT.md's stage table with wall + PDL-saved columns and the note."""
import sys

sys.path.insert(0, "scripts/study_moe_bound")
from make_report_tables import stages_table  # noqa: E402

P = "reports/paper/REPORT.md"

OLD_CAPTION = (
    "Table 3. Each cell is **Helion / baseline** in µs. `fused` = stage folded into another kernel,\n"
    "`–` = not launched, `zero` lists Helion's zero-fill kernel(s) (baseline has none)."
)
NEW_CAPTION = (
    "Table 3. Each cell is **Helion / baseline** in µs. `fused` = stage folded into another\n"
    "kernel, `–` = not launched, `zero` lists Helion's zero-fill kernel(s) (baseline has none).\n"
    "`Σ iso` is the sum of the isolated Ncu kernel times (caches flushed per replay pass), which\n"
    "is **not additive to the wall**; `wall` is the end-to-end time from Table 2; `PDL saved` is\n"
    "the measured wall reduction from enabling PDL (Helion only; `–` where the A/B did not cover\n"
    "the shape)."
)

BULLET = (
    "- **`Σ iso` is not the wall.** The per-stage numbers are isolated Ncu kernel times with a\n"
    "  cache flush between replay passes. With PDL the stages overlap, so their sum exceeds the\n"
    "  wall, and cold-cache inflation raises it further. The `wall` and `PDL saved` columns\n"
    "  reconcile the two: EP=8 nt=1 has Σ iso 46.9 µs, wall 38.7 µs and PDL saving 4.2 µs; an\n"
    "  eager nsys trace (`nsys_stages.py`) gives 42.3 µs of in-pipeline kernel time, i.e. ≈4.6 µs\n"
    "  of the isolated sum is cold-cache inflation and ≈3.6 µs is overlap. Compare end-to-end\n"
    "  behaviour with Table 2, not with Σ iso.\n"
)


def main() -> None:
    s = open(P).read()
    assert OLD_CAPTION in s, "caption anchor not found"
    s = s.replace(OLD_CAPTION, NEW_CAPTION, 1)

    i = s.index("| EP | nt | route H/B |")
    j = s.index("\n\nKey observations:", i)
    s = s[:i] + stages_table() + s[j:]

    anchor = "Key observations:\n\n"
    assert anchor in s
    s = s.replace(anchor, anchor + BULLET, 1)

    open(P, "w").write(s)
    print("stage table + note updated")


if __name__ == "__main__":
    main()
