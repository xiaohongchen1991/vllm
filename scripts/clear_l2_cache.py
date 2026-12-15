# SPDX-License-Identifier: Apache-2.0
"""Clear the GPU L2 cache with Triton's benchmark helper.

Run as a separate process while the vLLM server is idle, before measuring.
"""

import torch
from triton import runtime


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    # Allocate the cache-clearing buffer once.
    cache = runtime.driver.active.get_empty_cache_for_benchmark()

    print("Clearing GPU L2 cache...")
    runtime.driver.active.clear_cache(cache)
    torch.cuda.synchronize()
    print("Done.")


if __name__ == "__main__":
    main()
