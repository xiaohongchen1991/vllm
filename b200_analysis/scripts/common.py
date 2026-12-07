# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for the Helion-vs-TRT-LLM MoE study.

Every case comes from the kernel's own ``generate_inputs()`` (see
``vllm/kernels/helion/ops/mega_moe_block_mm.py``), so the tensors, routing
draws and shapes match ``tools/benchmark_helion_kernels.py`` exactly.
"""
import copy
import torch

KERNEL = "mega_moe_block_mm"


def setup():
    from vllm.benchmarks.lib.utils import default_vllm_config
    import vllm.kernels.helion.ops as ops

    ops.import_all_kernels()
    from vllm.kernels.helion import get_kernel_by_name
    from vllm.kernels.helion.custom_baselines import CUSTOM_BASELINE_FNS

    kernel = get_kernel_by_name(KERNEL)
    baseline = CUSTOM_BASELINE_FNS[KERNEL]
    return kernel, baseline


def cases(kernel, ep=None, nt=None):
    """Yield (key, args) for the requested EP size / num_tokens."""
    from vllm.kernels.helion.inputs import normalize_arg_sets

    for key, ins in kernel.get_inputs().items():
        if ep is not None and key["EP"] != ep:
            continue
        if nt is not None and key["num_tokens"] != nt:
            continue
        yield key, normalize_arg_sets(ins)[0]


def graph_wall(fn, args, cache, iters=50, trials=3):
    """Wall time (us) of `fn(*args)` under graph capture with a cold L2.

    Mirrors ``do_bench_cudagraph_l2_clear`` in the benchmark tool: capture
    (clear; fn) repeated, replay, and subtract the clear-only graph.
    """
    f = lambda: fn(*args)
    f()
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        cache.zero_()
        f()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters):
            cache.zero_()
            f()

    gc = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gc):
        for _ in range(iters):
            cache.zero_()

    def t(graph):
        torch.cuda.synchronize()
        st, en = torch.cuda.Event(True), torch.cuda.Event(True)
        st.record()
        graph.replay()
        en.record()
        torch.cuda.synchronize()
        return st.elapsed_time(en) / iters * 1000.0

    clear = min(t(gc) for _ in range(trials))
    return min(t(g) for _ in range(trials)) - clear


def empty_cache():
    from vllm.triton_utils import triton

    return triton.runtime.driver.active.get_empty_cache_for_benchmark()


def deep(args):
    return copy.deepcopy(args)
