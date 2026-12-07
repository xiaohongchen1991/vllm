#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# PDL on/off wall-time A/B for the mega MoE composite.
#
# The working tree currently has the PDL ops commented out (unstaged); the
# index still has them enabled. Run off first, then restore the index version
# for the on run, then put the user's working tree back.
set -u
cd "$(dirname "$0")/../.."
OUT=${OUT:-reports/pdl}
mkdir -p "$OUT" /tmp/pdl_off
FILES=(
  vllm/kernels/helion/ops/mega_moe_block_mm.py
  vllm/kernels/helion/ops/moe_route.py
  vllm/kernels/helion/ops/moe_silu_and_mul_per_block_quant.py
  vllm/kernels/helion/ops/moe_sum.py
)
tar cf /tmp/pdl_off/files.tar "${FILES[@]}"
restore() { tar xf /tmp/pdl_off/files.tar -C . ; }
trap restore EXIT INT TERM

.venv/bin/python scripts/study_moe_bound/pdl_wall.py > "$OUT/off.csv" 2> "$OUT/off.log"
echo "== PDL off done"

git checkout -- "${FILES[@]}"
.venv/bin/python scripts/study_moe_bound/pdl_wall.py > "$OUT/on.csv" 2> "$OUT/on.log"
echo "== PDL on done"

restore
trap - EXIT
echo done
