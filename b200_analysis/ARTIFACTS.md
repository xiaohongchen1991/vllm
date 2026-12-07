# Artifact inventory

Everything in this bundle was produced on a single B200 by the campaigns described in
`README.md` (provenance table). All campaigns use the PDL-enabled build; only the "off" side of
the PDL A/B uses the PDL-disabled build. Ncu reports are stored per case as
`ncu_EP<ep>_nt<nt>.ncu-rep` plus a `.log`; the logs contain the routing accounting line
`ACCT slots=<n> experts=<n> max_per_expert=<n>` that the TFLOP/s and scenario-1 analyses use.
Open a report with `ncu --import <file>.ncu-rep` or the Nsight Compute UI.

## Copied into this bundle

| path | contents | size | campaign / metrics |
|---|---|---|---|
| `data/wall_both.csv` | end-to-end wall, Helion and baseline, 28 cases, + speedup | 2 KB | CUDA-graph replay, cold L2, PDL on |
| `data/stages.csv` | per-sub-kernel latency, both sides, 28 cases | 8 KB | duration-only Ncu pass |
| `data/gemm_metrics.csv` | GEMM1/GEMM2 metrics + verdict, 28 cases × 2 sides | 40 KB | full metric set (`metrics.txt`) |
| `data/pdl_ab.csv` | PDL off/on wall, 2 passes, 22 cases | 3 KB | CUDA-graph replay |
| `data/scenario1.csv` | packed vs aligned deltas, dead ratios, dispatch, 22 GEMM rows | 5 KB | Ncu duration pass over `reports/align3` |
| `data/deepdive.csv` | mechanism experiments (standalone GEMM, spread/tail, pid order, PDL ops, guard build) | 4 KB | mixed Ncu passes |
| `figures/fig_speedup.png` | baseline/Helion wall vs nt | 37 KB | from `wall_both.csv` |
| `figures/fig_stages.png` | per-stage bars, EP=8/EP=1 at nt=128/1024 | 74 KB | from `stages.csv` |
| `figures/fig_pdl.png` | PDL wall change vs nt | 34 KB | from `pdl_ab.csv` |
| `figures/fig_bw.png` | %DRAM BW vs nt, H/B G1/G2 | 84 KB | from `gemm_metrics.csv` |
| `artifacts/stages/` | 28 Ncu reports + logs, Helion-only stage profile | 8.7 MB | `run_stage_profile.sh` |
| `artifacts/gemm_metrics/` | 28 Ncu reports + logs, GEMM metrics, both sides | 23 MB | `run_gemm_metrics.sh` |
| `artifacts/align3/` | 28 reports + logs, packed vs aligned scenario-1 campaign; `ab.txt`, `failures.txt` (empty) | 7.0 MB | `run_align_ab2.sh` |
| `artifacts/codegen/` | reports for the spread/tail, interleaved, pid-order, guard-commit and nt=256/512 GEMM2 experiments; Triton source dumps are in `scripts`-adjacent temp paths noted in the report | 2.2 MB | `run_standalone_gemm.py` |
| `artifacts/standalone/` | standalone GEMM probes (`pipe_*`, `nowait_*`, `norel_*`, `sa2_*`) | 1.3 MB | `run_standalone_gemm.py` |
| `artifacts/pdl/`, `artifacts/pdl2/` | PDL A/B raw CSVs, logs, report | 48 KB | `run_pdl_ab.sh`, `pdl_ab_report.py` |

## Not copied (too large) — regenerate or read in place

| path | contents | size |
|---|---|---|
| `reports/both/` | 28 Ncu reports + logs for the Helion **and** baseline per-stage run (the source of `data/stages.csv`; `stages.csv`/`stages.txt` are also inside) | 932 MB |
| `reports/ncu/` | earlier full-metric campaign (all cases, both sides) | 1.1 GB |

Regenerate with the commands in `README.md` (§per-sub-kernel latency and §bottleneck metrics).
The both-sides reports are large because Ncu retains raw section data even for a single metric;
only the derived CSV is needed to reproduce the tables.

## Scripts (all copied from `scripts/study_moe_bound/`)

`common.py`, `launch_align_case.py`, `launch_case.py`, `run_ncu.sh`, `parse_ncu.py`,
`analyze.py`, `tables.py`, `wall.py`, `nsys_overlap.py`, `parse_overlap.py`, `parse_nsys.py`,
`run_stage_profile.sh`, `parse_stages.py`, `run_stage_profile2.sh`, `parse_both_stages.py`,
`run_gemm_metrics.sh`, `parse_gemm_metrics.py`, `wall_both.py`, `pdl_wall.py`,
`run_pdl_ab.sh`, `pdl_ab_report.py`, `run_align_ab.sh`, `run_align_ab2.sh`, `set_align.py`,
`analyze_align_ab.py`, `analyze_align_ab2.py`, `run_standalone_gemm.py`, `nsys_stages.py`,
`build_paper_tables.py`, `make_paper_tables.py` (table blocks), `update_report_pdl.py`,
`patch_stage_table.py`, `make_paper_figures.py`, `metrics.txt`, `README.md` (harness README).

## Regeneration order

1. `run_stage_profile2.sh` → `parse_both_stages.py` (`data/stages.csv`).
2. `run_gemm_metrics.sh` → `parse_gemm_metrics.py` (`data/gemm_metrics.csv`).
3. `wall_both.py` (`data/wall_both.csv`).
4. `run_pdl_ab.sh` twice (PDL off and on) → `pdl_ab_report.py` (`data/pdl_ab.csv`).
5. `run_align_ab2.sh` → `analyze_align_ab2.py` (`reports/align3/ab.txt` → `data/scenario1.csv`).
6. Standalone experiments (`run_standalone_gemm.py`) as needed for `data/deepdive.csv`.
7. `build_paper_tables.py`, then `make_paper_figures.py`.

## Notes

- `run_pdl_ab.sh` writes a tar backup of the four ops files to `/tmp/pdl_off/` and restores it
  with a trap; it assumes the working tree currently has the PDL ops commented out and the git
  index has them enabled.
- `run_align_ab2.sh` edits `vllm/kernels/helion/configs/mega_moe_block_mm/nvidia_b200.json`
  (root `align_block_size` only) and restores it from `$OUT/nvidia_b200.json.before`.
- `launch_align_case.py` prints the routing accounting used by several analyses; use
  `--acct-only` to get it without running the kernel.
- All Ncu runs use `--clock-control none`; repeat measurements if strict clock lock is needed.
