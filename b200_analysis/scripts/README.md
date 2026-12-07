# Helion vs TRT-LLM MoE study

Scripts backing `profile/report_moe_bound/REPORT.md`.

Cases come from `generate_inputs()` in
`vllm/kernels/helion/ops/mega_moe_block_mm.py`; set that list to the shapes you
want (EP `(256,8,8,(6144,4096))`, non-EP `(256,8,1,(6144,512))`) and the
`num_tokens_list` to the batch sizes.

## 1. Wall time (CUDA graph + cold L2)

```bash
.venv/bin/python scripts/study_moe_bound/wall.py > reports/wall.csv
# one shape:  --ep 8   one size:  --nt 1 64 512
```

## 2. Per-kernel SOL (TOPS, DRAM BW, occupancy, LSU, stalls)

```bash
# every case, one ncu process each (~30-60 s per case)
scripts/study_moe_bound/run_ncu.sh $(for nt in 1 2 4 8 16 24 32 48 64 96 128 256 512; do echo 8 $nt; echo 1 $nt; done)
.venv/bin/python scripts/study_moe_bound/parse_ncu.py > reports/kernels.csv
```

`run_ncu.sh` wraps `launch_case.py`; metrics are in `metrics.txt`.

## 3. Overlap: GPU busy vs wall span (per case, in-graph)

```bash
nsys profile -t cuda,nvtx --cuda-graph-trace=node -o reports/overlap --force-overwrite true \
    .venv/bin/python scripts/study_moe_bound/nsys_overlap.py
nsys stats -r cuda_gpu_trace:nvtx-name --format csv -o /tmp/ov reports/overlap.sqlite
.venv/bin/python scripts/study_moe_bound/parse_nsys.py /tmp/ov_cuda_gpu_trace_nvtx-name.csv \
    > reports/overlap.csv
```

`overlap = busy - span`: positive means the kernels overlap in time (PDL /
independently-scheduled CTAs), negative would mean measurement noise.

## Definitions

- `busy_us`: sum of kernel durations in one iteration (GPU work).
- `span_us`: first-kernel start to last-kernel end (what the user waits for).
- `overlap_us = busy - span`; `overlap_pct` relative to span.
- `bw_pct`: DRAM read/write % of peak sustained (ncu).
- `tflops`: useful FLOPs / duration, `2 * slots * (N*K + K*I)` with `slots` the
  on-rank routed slots (padding excluded).
