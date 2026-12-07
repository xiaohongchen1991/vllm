# SPDX-License-Identifier: Apache-2.0
"""Launch one case (Helion composite + baseline) once, for ncu.

Usage:  python scripts/study_moe_bound/launch_case.py EP NT

One warmup call each (compiles the config), then one profiled call. Run it
under ncu with a kernel-name filter, e.g.

  ncu --clock-control none --target-processes application-only \
      --kernel-name "regex:moe_|bmm_|activationDeepSeek|finalizeKernel|routingIndices" \
      --launch-count 16 --metrics @scripts/study_moe_bound/metrics.txt \
      -o reports/ncu_EP{EP}_nt{NT} -f python scripts/study_moe_bound/launch_case.py EP NT
"""
import sys

import torch

import common


def main() -> None:
    ep, nt = int(sys.argv[1]), int(sys.argv[2])
    from vllm.benchmarks.lib.utils import default_vllm_config

    with default_vllm_config():
        kernel, baseline = common.setup()
        for key, args in common.cases(kernel, ep, nt):
            topk_ids, expert_map = args[8], args[9]
            ids = topk_ids.flatten().to(torch.int64)
            local = expert_map[ids] if expert_map is not None else ids
            on_rank = int((local >= 0).sum())
            nexp = int(torch.unique(local[local >= 0]).numel())
            print(f"ACCT slots={on_rank} experts={nexp}", flush=True)
            kernel(*common.deep(args))
            baseline(*common.deep(args))
            return
    raise SystemExit(f"no case EP={ep} nt={nt}")


if __name__ == "__main__":
    main()
    torch.cuda.synchronize()
