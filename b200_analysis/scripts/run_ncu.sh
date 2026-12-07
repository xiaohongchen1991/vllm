#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Profile every case with ncu (one process per case) into reports/ncu_*.
# Usage: scripts/study_moe_bound/run_ncu.sh [EP NT]...
set -u
cd "$(dirname "$0")/../.."
OUT=reports/ncu
mkdir -p "$OUT"
METRICS=$(paste -sd, scripts/study_moe_bound/metrics.txt)
while [ $# -ge 2 ]; do
  EP=$1; NT=$2; shift 2
  ncu --clock-control none --target-processes application-only \
      --kernel-name "regex:moe_|bmm_|activationDeepSeek|finalizeKernel|routingIndices" \
      --launch-count 16 --metrics "$METRICS" \
      -o "$OUT/ncu_EP${EP}_nt${NT}" -f \
      .venv/bin/python scripts/study_moe_bound/launch_case.py "$EP" "$NT" \
      > "$OUT/ncu_EP${EP}_nt${NT}.log" 2>&1
  echo "profiled EP=$EP nt=$NT ($?)"
done
