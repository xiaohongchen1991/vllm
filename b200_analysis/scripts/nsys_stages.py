# SPDX-License-Identifier: Apache-2.0
"""One eager launch of Helion then the baseline inside a cudaProfilerApi range."""
import sys

import torch

from vllm.benchmarks.lib.utils import default_vllm_config


def main() -> None:
    ep, nt = int(sys.argv[1]), int(sys.argv[2])
    with default_vllm_config():
        import vllm.kernels.helion.ops as ops
        from vllm.kernels.helion import get_kernel_by_name
        from vllm.kernels.helion.custom_baselines import CUSTOM_BASELINE_FNS
        from vllm.kernels.helion.ops.mega_moe_block_mm import _generate_input
        from vllm.platforms import current_platform

        ops.import_all_kernels()
        E, K, N = 256, 6144, (4096 if ep == 8 else 512)
        args = _generate_input(
            E, K, N, nt, 8, current_platform.fp8_dtype(), ep, None,
            routing_seed=0, fixed_seed=True, fp8_input=True,
        )
        kernel = get_kernel_by_name("mega_moe_block_mm")
        baseline = CUSTOM_BASELINE_FNS["mega_moe_block_mm"]
        kernel(*args)
        torch.cuda.synchronize()
        baseline(*args)
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        kernel(*args)
        torch.cuda.synchronize()
        baseline(*args)
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()


if __name__ == "__main__":
    main()
