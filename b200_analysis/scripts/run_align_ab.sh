#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# align_block_size A/B for the tuned packed (align=0) cases.
#
# For each case: keep the tuned child GEMM configs untouched, set the root
# align_block_size to a value that covers the max routed tokens per expert
# (scenario 1: same non-idle block count as packed; only dead CTAs differ),
# and profile the Helion GEMMs with ncu. The align=0 reports already exist in
# reports/ncu/.
set -u
cd "$(dirname "$0")/../.."
CFG=vllm/kernels/helion/configs/mega_moe_block_mm/nvidia_b200.json
OUT=reports/align
mkdir -p "$OUT"
cp "$CFG" "$OUT/nvidia_b200.json.before"
restore() { cp "$OUT/nvidia_b200.json.before" "$CFG"; }
trap restore EXIT INT TERM
: > "$OUT/failures.txt"
METRICS=$(paste -sd, scripts/study_moe_bound/metrics.txt)
while read -r ep nt align; do
  [ -z "${ep:-}" ] && continue
  .venv/bin/python scripts/study_moe_bound/set_align.py "$ep" "$nt" "$align" >/dev/null \
    || { echo "SKIP EP$ep nt$nt (config edit failed)"; continue; }
  log="$OUT/align_EP${ep}_nt${nt}.log"
  ncu --clock-control none --target-processes application-only \
      --kernel-name "regex:moe_" --launch-count 8 --metrics "$METRICS" \
      -o "$OUT/ncu_align_EP${ep}_nt${nt}" -f \
      .venv/bin/python scripts/study_moe_bound/launch_align_case.py "$ep" "$nt" \
      > "$log" 2>&1
  rc=$?
  if [ $rc -ne 0 ] || grep -q "Traceback" "$log"; then
    echo "FAIL EP$ep nt$nt align=$align rc=$rc"
    { echo "=== EP$ep nt$nt align=$align"; \
      grep -E "Error|error:|Exception|raise" "$log" | tail -4; } >> "$OUT/failures.txt"
  else
    echo "OK   EP$ep nt$nt align=$align"
  fi
done <<'EOF'
8 4 8
8 8 8
8 16 8
8 24 8
8 32 8
8 48 8
8 64 8
8 96 16
8 128 16
8 256 32
8 512 64
8 1024 64
1 128 16
1 256 16
1 512 32
1 1024 64
EOF
echo "done"
