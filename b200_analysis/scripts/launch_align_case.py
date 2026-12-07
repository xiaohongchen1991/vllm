# SPDX-License-Identifier: Apache-2.0
"""Launch one mega_moe_block_mm case directly, for the align A/B.

Usage: launch_align_case.py EP NT [--acct-only]

Builds the same tensors and routing draw as the kernel's ``generate_inputs()``
for the GLM-5.3 EP (N=4096, EP=8) / non-EP (N=512, EP=1) shapes at
``num_tokens = NT``, draw 0. Independent of which shape entry is currently
active in ``generate_inputs()``. Prints the routing accounting and then runs
the Helion composite once (the run ncu profiles).
"""
import sys

import torch

from vllm.benchmarks.lib.utils import default_vllm_config


def main() -> None:
    ep, nt = int(sys.argv[1]), int(sys.argv[2])
    acct_only = "--acct-only" in sys.argv

    with default_vllm_config():
        import vllm.kernels.helion.ops as ops
        from vllm.kernels.helion import get_kernel_by_name
        from vllm.kernels.helion.ops.mega_moe_block_mm import _generate_input
        from vllm.platforms import current_platform

        ops.import_all_kernels()
        E, K, N = 256, 6144, (4096 if ep == 8 else 512)
        args = _generate_input(
            E,
            K,
            N,
            nt,
            8,
            current_platform.fp8_dtype(),
            ep,
            None,
            routing_seed=0,
            fixed_seed=True,
            fp8_input=True,
        )

        topk_ids, expert_map = args[8], args[9]
        ids = topk_ids.flatten().to(torch.int64)
        local = expert_map[ids] if expert_map is not None else ids
        live = local[local >= 0]
        counts = torch.bincount(live, minlength=E // ep)
        print(
            f"ACCT slots={int(live.numel())} experts={int((counts > 0).sum())} "
            f"max_per_expert={int(counts.max())}",
            flush=True,
        )
        if acct_only:
            return

        kernel = get_kernel_by_name("mega_moe_block_mm")
        kernel(*args)
        torch.cuda.synchronize()

        if "--baseline" in sys.argv:
            from vllm.kernels.helion.custom_baselines import CUSTOM_BASELINE_FNS

            baseline = CUSTOM_BASELINE_FNS["mega_moe_block_mm"]
            baseline(*args)
            torch.cuda.synchronize()


if __name__ == "__main__":
    main()
