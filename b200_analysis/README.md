# Helion vs TRT-LLM MoE on B200 — report bundle

This folder is a self-contained publication bundle for the study in `REPORT.md`:

- `REPORT.md` — the report (abstract, methodology, end-to-end, per-stage latency, bottleneck
  classification, PDL, layout/dead-CTA mechanics, validity, recommendations, reproduction).
- `figures/` — figures referenced by the report (`fig_speedup.png`, `fig_stages.png`,
  `fig_pdl.png`, `fig_bw.png`).
- `data/` — machine-readable tables (CSV) behind every table and figure:
  - `wall_both.csv` — end-to-end wall, Helion and baseline, 28 cases (+ speedup).
  - `stages.csv` — per-sub-kernel latency, Helion and baseline, 28 cases.
  - `gemm_metrics.csv` — GEMM1/GEMM2 bottleneck metrics (duration, DRAM, %BW, tensor%, sm%,
    occ%, LSU, long-scoreboard, launch params, TFLOP/s, verdict).
  - `pdl_ab.csv` — PDL on/off wall, two independent passes, 22 cases.
  - `scenario1.csv` — packed vs aligned (same live work) GEMM deltas, dead ratios, dispatch.
  - `deepdive.csv` — the mechanism experiments (standalone GEMM, spread vs tail, pid-order,
    PDL-op ablations, guard-commit regression).
- `scripts/` — all harnesses used (see below), copied from `scripts/study_moe_bound/`.
- `artifacts/` — copied Ncu reports and logs for the smaller campaigns; see `ARTIFACTS.md`.

## Environment

- NVIDIA B200 (sm_100), 148 SMs, 228 KB shared memory/SM, ~126 MB L2, ~8 TB/s peak DRAM.
- vLLM from this repository, Python via `uv` / `.venv/bin/python`.
- Nsight Compute 2026.1.1 (`/opt/nvidia/nsight-compute/2026.1.1`).
- Baseline: FlashInfer's TRT-LLM Gen fused MoE (`trtllm_fp8_block_scale_routed_moe`).
- Shapes: GLM-5.3 EP=8 (E=256, topk=8, K=6144, N=4096, 32 local experts) and the non-EP
  variant (N=512, 256 local experts); num_tokens ∈ {1,2,4,8,16,24,32,48,64,96,128,256,512,1024}.

## Provenance of the campaigns

| campaign | tree state | raw output | derived file |
|---|---|---|---|
| per-sub-kernel latency (both sides) | PDL enabled | `reports/both/` (large), `artifacts/` logs | `data/stages.csv` |
| GEMM bottleneck metrics | PDL enabled | `reports/gemm_metrics/` (copied) | `data/gemm_metrics.csv` |
| end-to-end wall (both sides) | PDL enabled | stdout of `wall_both.py` | `data/wall_both.csv` |
| PDL on/off A/B | working tree vs index | `reports/pdl`, `reports/pdl2` (copied) | `data/pdl_ab.csv` |
| aligned-vs-packed scenario-1 A/B | PDL enabled, `hl.specialize` | `reports/align3/` (copied) | `data/scenario1.csv` |
| mechanism deep dives (standalone GEMM) | no inter-kernel deps | `reports/codegen/`, `reports/standalone/` (copied) | `data/deepdive.csv` |

## Regeneration

From the repository root:

```bash
# 1. per-sub-kernel latency, Helion + baseline, all 28 cases
bash scripts/study_moe_bound/run_stage_profile2.sh
.venv/bin/python scripts/study_moe_bound/parse_both_stages.py

# 2. GEMM bottleneck metrics for both sides
bash scripts/study_moe_bound/run_gemm_metrics.sh
.venv/bin/python scripts/study_moe_bound/parse_gemm_metrics.py

# 3. end-to-end wall (CUDA graph replay, cold L2)
.venv/bin/python scripts/study_moe_bound/wall_both.py > reports/paper/data/wall_both.csv

# 4. PDL A/B (the working tree must have the PDL ops commented out; the script
#    restores the tree afterwards). Uses git index version for "PDL on".
OUT=reports/pdl  bash scripts/study_moe_bound/run_pdl_ab.sh
OUT=reports/pdl2 bash scripts/study_moe_bound/run_pdl_ab.sh
.venv/bin/python scripts/study_moe_bound/pdl_ab_report.py

# 5. aligned-vs-packed scenario-1 A/B (edits align_block_size, restores via trap)
OUT=reports/align3 bash scripts/study_moe_bound/run_align_ab2.sh
ALIGN_REPORTS=reports/align3 .venv/bin/python scripts/study_moe_bound/analyze_align_ab2.py

# 6. standalone child GEMM and code dumps
.venv/bin/python scripts/study_moe_bound/run_standalone_gemm.py 8 48 8 g1 --code /tmp/g1.py

# 7. derived tables and figures
.venv/bin/python scripts/study_moe_bound/build_paper_tables.py
.venv/bin/python scripts/study_moe_bound/make_paper_figures.py
```

## Script map

| script | purpose |
|---|---|
| `common.py` | shared helpers: case construction from `generate_inputs`, `graph_wall` (CUDA-graph + cold L2) |
| `launch_align_case.py` | build one case directly (`_generate_input`) and run Helion (and `--baseline`) once |
| `launch_case.py`, `run_ncu.sh`, `parse_ncu.py`, `analyze.py` | earlier full-metric ncu campaign plumbing |
| `run_stage_profile.sh`, `parse_stages.py` | Helion-only per-stage latency (duration metric) |
| `run_stage_profile2.sh`, `parse_both_stages.py` | Helion + baseline per-stage latency (duration metric) |
| `run_gemm_metrics.sh`, `parse_gemm_metrics.py` | GEMM-only bottleneck metrics + verdict rule |
| `wall_both.py` | end-to-end wall for both sides |
| `nsys_stages.py` | eager launch of Helion+baseline inside a cudaProfilerApi range, for in-pipeline kernel times |
| `pdl_wall.py`, `run_pdl_ab.sh`, `pdl_ab_report.py` | PDL on/off wall A/B |
| `run_align_ab2.sh`, `set_align.py`, `analyze_align_ab2.py` | aligned-vs-packed scenario-1 A/B |
| `run_standalone_gemm.py` | standalone child GEMM, optional Triton code dump, config patch |
| `wall.py`, `nsys_overlap.py`, `parse_overlap.py`, `parse_nsys.py`, `tables.py` | earlier nsys overlap plumbing |
| `build_paper_tables.py` | derives `data/*.csv` from the campaign outputs |
| `make_paper_figures.py` | builds `figures/*.png` from `data/*.csv` |
| `metrics.txt` | the Ncu metric list used by `run_gemm_metrics.sh` and the earlier campaigns |

## Caveats

- Ncu flushes caches between replay passes; per-kernel times are slightly colder than the real
  pipeline and their sum is not the wall time.
- `%BW` is relative to Nsight's theoretical peak sustained DRAM rate.
- Helion `tensor%` is unreliable across its compiled variants; the verdict rule uses `%BW`/`sm%`.
- One fixed routing draw per shape (seed 0, busiest rank for EP>1).
- Every table in the report was measured with PDL enabled; only the "off" side of the PDL A/B
  (`data/pdl_ab.csv`) uses the PDL-disabled build. The A/B script relies on the index copy of
  the four ops files retaining the PDL ops; see `run_pdl_ab.sh`.
