#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Re-run the scenario-1 A/B (packed vs covering alignment, same child config)
# after moving the block-level e >= 0 check outside the m loop. Both sides are
# re-profiled because the kernel source changed.
set -u
cd "$(dirname "$0")/../.."
CFG=vllm/kernels/helion/configs/mega_moe_block_mm/nvidia_b200.json
OUT=${OUT:-reports/align2}
mkdir -p "$OUT"
cp "$CFG" "$OUT/nvidia_b200.json.before"
METRICS=$(paste -sd, scripts/study_moe_bound/metrics.txt)
PROBE="gpu__time_duration.sum,dram__bytes_read.sum,lts__t_bytes.sum,l1tex__t_bytes.sum,smsp__inst_executed.sum,sm__warps_active.avg.pct_of_peak_sustained_active,launch__grid_size"

run() {  # tag ep nt outname metrics
  local tag=$1 ep=$2 nt=$3 out=$4 metrics=$5
  local log="$OUT/${tag}_EP${ep}_nt${nt}.log"
  ncu --clock-control none --target-processes application-only \
      --kernel-name "regex:moe_" --launch-count 8 --metrics "$metrics" \
      -o "$OUT/${out}" -f \
      .venv/bin/python scripts/study_moe_bound/launch_align_case.py "$ep" "$nt" \
      > "$log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ] || grep -q Traceback "$log"; then
    echo "FAIL $tag EP$ep nt$nt"
    { echo "=== $tag EP$ep nt$nt"; grep -E "Error|error:|Exception" "$log" | tail -3; } >> "$OUT/failures.txt"
  else
    echo "OK   $tag EP$ep nt$nt"
  fi
}

: > "$OUT/failures.txt"
while read -r ep nt al; do
  [ -z "${ep:-}" ] && continue
  cp "$OUT/nvidia_b200.json.before" "$CFG"
  run packed "$ep" "$nt" "ncu_packed_EP${ep}_nt${nt}" "$METRICS"
  .venv/bin/python scripts/study_moe_bound/set_align.py "$ep" "$nt" "$al" >/dev/null
  run aligned "$ep" "$nt" "ncu_aligned_EP${ep}_nt${nt}" "$METRICS"
  cp "$OUT/nvidia_b200.json.before" "$CFG"
done <<'EOF'
8 4 4
8 8 2
8 16 2
8 24 8
8 32 8
8 48 8
8 64 8
8 96 8
8 256 16
8 512 32
1 256 16
EOF

# Work counters on the case that was worst before (EP=8 nt=48 G1).
cp "$OUT/nvidia_b200.json.before" "$CFG"
run probepacked 8 48 "probe_packed_nt48" "$PROBE"
.venv/bin/python scripts/study_moe_bound/set_align.py 8 48 8 >/dev/null
run probealigned 8 48 "probe_aligned_nt48" "$PROBE"
cp "$OUT/nvidia_b200.json.before" "$CFG"
echo "done"
