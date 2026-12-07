#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Per-sub-kernel latency for Helion and the TRT-LLM baseline, all cases.
set -u
cd "$(dirname "$0")/../.."
OUT=reports/both
mkdir -p "$OUT"
while read -r ep nt; do
  ncu --clock-control none --target-processes application-only \
      --kernel-name "regex:_helion_moe|_zero_kernel|routingIndices|bmm_|activationDeepSeek|finalizeKernel" \
      --launch-count 12 --metrics gpu__time_duration.sum \
      -o "$OUT/ncu_EP${ep}_nt${nt}" -f \
      .venv/bin/python scripts/study_moe_bound/launch_align_case.py "$ep" "$nt" --baseline \
      > "$OUT/ncu_EP${ep}_nt${nt}.log" 2>&1
  echo "EP$ep nt$nt rc=$?"
done <<'EOF'
8 1
8 2
8 4
8 8
8 16
8 24
8 32
8 48
8 64
8 96
8 128
8 256
8 512
8 1024
1 1
1 2
1 4
1 8
1 16
1 24
1 32
1 48
1 64
1 96
1 128
1 256
1 512
1 1024
EOF
echo done
