# SPDX-License-Identifier: Apache-2.0
"""Composite wall time per case, for the PDL on/off A/B.

Uses the same CUDA-graph capture + cold-L2 methodology as
``common.graph_wall`` (the one behind profile/report_moe_bound/wall.csv), so
the number includes whatever inter-kernel overlap PDL can create.
"""
import gc

import torch

from vllm.benchmarks.lib.utils import default_vllm_config

CASES = [(8, nt) for nt in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)] + [
    (1, nt) for nt in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
]


def main() -> None:
    with default_vllm_config():
        import common
        import vllm.kernels.helion.ops as ops
        from vllm.kernels.helion import get_kernel_by_name
        from vllm.kernels.helion.ops.mega_moe_block_mm import _generate_input
        from vllm.platforms import current_platform

        ops.import_all_kernels()
        kernel = get_kernel_by_name("mega_moe_block_mm")
        fp8 = current_platform.fp8_dtype()
        cache = common.empty_cache()

        for ep, nt in CASES:
            args = None
            try:
                E, K, N = 256, 6144, (4096 if ep == 8 else 512)
                args = _generate_input(
                    E, K, N, nt, 8, fp8, ep, None,
                    routing_seed=0, fixed_seed=True, fp8_input=True,
                )
                kernel(*args)
                torch.cuda.synchronize()
                us = common.graph_wall(kernel, args, cache)
                print(f"{ep},{nt},{us:.2f}", flush=True)
            except Exception as exc:  # noqa: BLE001 - report and continue
                print(f"{ep},{nt},FAIL:{type(exc).__name__}", flush=True)
            finally:
                del args
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
