# SPDX-License-Identifier: Apache-2.0
"""Capture+replay one graph per case/side inside NVTX, for nsys overlap study.

Graphs are captured and replayed one at a time (holding many captured graphs at
once exhausts/fragments the graph pool), and only the replay is inside the NVTX
range. Kernels are attributed to a range by their timestamps (parse_overlap.py),
not by nsys' name projection, so capture-phase kernels cannot leak in.

  nsys profile -t cuda,nvtx --cuda-graph-trace=node \
      -o reports/overlap --force-overwrite true \
      .venv/bin/python scripts/study_moe_bound/nsys_overlap.py
"""
import gc

import torch

import common


def main() -> None:
    from vllm.benchmarks.lib.utils import default_vllm_config

    with default_vllm_config():
        kernel, baseline = common.setup()
        cache = common.empty_cache()

        def capture(fn, args):
            fn(*args)
            torch.cuda.synchronize()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                cache.zero_()
                fn(*args)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                cache.zero_()
                fn(*args)
            return g

        for key, args in common.cases(kernel):
            for side, fn in (("helion", kernel), ("baseline", baseline)):
                tag = f"{side}|EP{key['EP']}|nt{key['num_tokens']}"
                g = capture(fn, common.deep(args))
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_push(tag)
                g.replay()
                torch.cuda.nvtx.range_pop()
                torch.cuda.synchronize()
                del g
                gc.collect()
                torch.cuda.empty_cache()
            print(f"replayed EP={key['EP']} nt={key['num_tokens']}", flush=True)


if __name__ == "__main__":
    main()
