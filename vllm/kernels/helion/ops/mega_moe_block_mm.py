# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Composite block-scaled MoE layer: one grouped GEMM run twice, with silu+quant
and the routed-weight combine between.

`moe_block_mm` (below) is a generic routed grouped GEMM (fp8 activations
with per-128-group scales, 128x128 block-scaled weights, bf16 output), so the
composite runs it twice -- once as the gate_up projection (`w1`,
per-token activations gathered in-kernel) and once as the down projection
(`w2`, per-routed-row activations) -- with the production
`ops.silu_and_mul_per_block_quant` in between operating on the full
[routed, 2 * intermediate] rows. Every call passes the real model `top_k`;
the GEMM derives each stage's activation layout from `aq.shape[0]`. The down
projection scales each output row by its routed slot's `topk_weights`
coefficient in its epilogue (Triton's `mul_routed_weight`), and
the `moe_sum` combine reduces the weighted rows over top_k, so the composite
models the complete MoE layer end to end, mirroring `TritonExperts.apply`
(and the custom Triton baseline).

`permuted`, `fuse_moe_sum`, `prefetch_weight_1`, `prefetch_weight_2` and
`align_block_size` are root tunables
(`run.tunable`) and configs are exchanged across shapes, so a tunable never
disappears from the schema.
`align_block_size` is the alignment block size -- the routed rows of one
aligned block, shared by `moe_align_block_size` and both GEMM sites
(Triton fused_moe's `BLOCK_SIZE_M`); its default keeps the
one-block-per-expert-segment layout of `next_power_of_two(num_tokens)`.
`permuted=True` (the default) makes the *intermediate* expert-major: the
gate_up projection (which always reads the caller's token-order activations)
writes its output to the block's packed rows, and the down projection reads
it back from there. `moe_route` (called through `run`, so the composite
tunes it with everything else) produces that per-block packed base row from
one launch (replacing `_align_routing`), and GEMM2 scatters its weighted
output to the routed slots' token-order rows, so the top-k combine is always
a contiguous `moe_sum`. The autotuner explores both layouts per shape and
keeps the faster.
`fuse_moe_sum` folds that combine into GEMM2's store instead: each
weighted routed row atomically accumulates into its token's row of the
[num_tokens, H] layer output (pre-zeroed by the caller's zero kernel), replacing the
mm2_out staging cache and the separate `moe_sum` launch -- trading a
deterministic reduction for one fewer kernel and no [routed, H] round trip.
The gate_up projection never combines, so GEMM1 always passes False.

The interface is the fused `fused_moe_block_mm` interface plus
`topk_weights` (inserted before `topk_ids`), with the layer-level
[num_tokens, H] output in place of the fused kernel's unreduced
[num_tokens * top_k, H] one.

Autotuning searches the joint space -- the root tunables plus both GEMM call
sites' configs (sections `children.moe_block_mm.0` / `.1`) -- with
helion's own `LFBOTreeSearch`, measuring every candidate end to end::

    python scripts/autotune_helion_kernels.py --kernels mega_moe_block_mm

The composite owns the routing and the scratch buffers: it runs the
`moe_route` child kernel once at the root-tuned `align_block_size` (both GEMMs
consume that alignment; at `align_block_size == 1` with no expert map the dense
layout needs no kernel) and views the preallocated workspace caches for every
stage buffer instead of allocating: the wider-row cache hosts GEMM1's gate_up
and then GEMM2's staged output, and the other hosts the routing scratch and
then the act-quant outputs (each is dead before the next is written). At
`align_block_size == 1` the alignment is skipped: every routed slot is its own
block, so the GEMMs take the dense layout (`sorted_token_ids=None`) and
derive slot = block in-kernel (Triton fused_moe's
`naive_block_assignment`), with `expert_ids` the flat `topk_ids` view.
The routing also produces the actual padded routed-slot count
(`num_tokens_post_padded`, a [1] device tensor from moe_align /
moe_route / the dense-path synthesis): the align producers -1-fill the
`expert_ids` tail beyond it, so the GEMMs' `e >= 0` branch skips the
worst-case tail blocks, and the count gates the off-rank zero-fill to
blocks whose rows moe_sum actually reads. Everything
runs on-device with no host sync, so the composite is **CUDA-graph
compatible**.
"""

import math
from itertools import product
from typing import Any

import torch
import triton
import triton.language as tl

from vllm.kernels.helion.case_key import CaseKey
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import _ceil_to_ue8m0
from vllm.utils.import_utils import has_helion

if not has_helion():
    raise ImportError(
        "Helion kernel requires helion to be installed. "
        "Install it with: pip install helion"
    )

import helion
import helion.language as hl
from helion._testing import assert_close_with_mismatch_tolerance
from helion.autotuner import BooleanFragment, PowerOfTwoFragment

from vllm import _custom_ops as ops
from vllm.kernels.helion.composite import FREE, PIN, CompositeStagePlan
from vllm.kernels.helion.inputs import CaseInputs
from vllm.kernels.helion.ops import moe_route as _moe_route_module
from vllm.kernels.helion.ops import moe_silu_and_mul_per_block_quant as _act_quant
from vllm.kernels.helion.ops import moe_sum as _moe_sum_module
from vllm.kernels.helion.ops import per_token_group_fp8_quant as _per_token_quant_module
from vllm.kernels.helion.ops.moe_silu_and_mul_per_block_quant import (
    W1_GATE_UP,
    W1_UP_GATE,
)
from vllm.kernels.helion.register import (
    create_helion_decorated_kernel,
    register_kernel,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    fused_topk,
)

# Layout of the fused gate_up tensor this kernel is tuned and measured for.
# It is a property of the loaded weights, not a tuning axis: change it here when
from vllm.model_executor.layers.fused_moe.utils import (
    _resize_cache,
    moe_kernel_quantize_input,
    swiglu_limit_func,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_fp8_min_max,
)

logger = init_logger(__name__)

GROUP_K = 128
GROUP_N = 128

# Layout of the fused gate_up tensor this kernel is tuned and measured for.
# It is a property of the loaded weights, not a tuning axis: change it here when
# the loader converts them (W1_UP_GATE is what the FlashInfer CUTLASS and
# TRT-LLM baselines read), and every generated case follows. It stays out of the
# case key: the layouts trace the same program shape, so one tuned config serves
# all three.
W1_STYLE = W1_GATE_UP


class _DefaultTrueBooleanFragment(BooleanFragment):
    """Boolean tunable whose default is True."""

    def default(self) -> bool:
        return True


# The unfused act+quant stage as a composite child site: the same kernel the
# registered op wraps, but dispatched through ``run`` so the composite owns its
# config (and its grid is pruned by the routed-slot count in-kernel).
_ACT_QUANT_CHILD = create_helion_decorated_kernel(
    _act_quant.moe_silu_and_mul_per_block_quant.raw_kernel_func,
    _act_quant.moe_silu_and_mul_per_block_quant.helion_settings,
    {},
)

# The routing stage, likewise as a child site: the same kernel its registered
# op wraps, so the composite tunes it jointly instead of dispatching an op with
# its own separately tuned configs.
_MOE_ROUTE_CHILD = create_helion_decorated_kernel(
    _moe_route_module.moe_route.raw_kernel_func,
    _moe_route_module.moe_route.helion_settings,
    {},
)

# Internal block quant for an unquantized activation (``fp8_input=False``),
# also a child site rather than its registered op: the op carries a per-GPU
# pre-tuned config, while the composite tunes this stage against the GEMMs it
# feeds.
_PER_TOKEN_GROUP_FP8_QUANT_CHILD = create_helion_decorated_kernel(
    _per_token_quant_module.per_token_group_fp8_quant.raw_kernel_func,
    _per_token_quant_module.per_token_group_fp8_quant.helion_settings,
    {},
)

# The unfused combine, as a child site: reducing the weighted routed rows over
# top_k is a pass over the H-wide staging cache, so the composite tunes it
# against the GEMM that wrote it instead of dispatching the pre-tuned op.
_MOE_SUM_CHILD = create_helion_decorated_kernel(
    _moe_sum_module.moe_sum.raw_kernel_func,
    _moe_sum_module.moe_sum.helion_settings,
    {},
)

# Masked atomic accumulate into the output rows. Mirrors ``hl.atomic_add``,
# which has no mask argument: masked lanes are skipped outright instead of being
# redirected to a valid row, so a padded lane's sentinel index (one row past the
# output) is never issued and no lane contends on the redirect row.
# ``{p}`` output base pointer, ``{r}`` element row offset, ``{n}`` column tile
# index, ``{v}`` values, ``{m}`` lane mask.
_MASKED_ATOMIC_ADD = (
    "tl.atomic_add({p} + {r}[:, None] + {n}[None, :], {v}, mask={m}, sem='relaxed')"
)


@triton.jit
def _zero_kernel(out, numel, BLOCK: tl.constexpr):
    """Zero `out` as a programmatic dependent of the kernel before it.

    The release comes first so the following GEMM may be launched (and prefetch
    its weights) while this kernel is still ordered behind its own predecessor;
    the wait comes before the stores because the zeroed buffer may still be read
    by that predecessor -- the unfused GEMM2 staging aliases GEMM1's gate_up.
    """
    tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(
        out + offsets,
        tl.zeros([BLOCK], dtype=out.dtype.element_ty),
        mask=offsets < numel,
    )


_ZERO_BLOCK = 2048


def _zero_output(out: torch.Tensor) -> None:
    """Zero a GEMM output ahead of its launch, PDL-ordered.

    A plain `out.zero_()` is a normal kernel launch, so the GEMM behind it
    cannot start until it completes; `_zero_kernel` releases that GEMM at its
    own entry instead.
    """
    numel = out.view(-1).numel()
    _zero_kernel[(triton.cdiv(numel, _ZERO_BLOCK),)](
        out.view(-1), numel, _ZERO_BLOCK, num_warps=4, launch_pdl=True
    )


# Tuning schedule (see CompositeStagePlan): the layer's layout -- routing and
# the silu+quant epilogue -- is cheap to search against a fixed GEMM structure,
# and the GEMMs are then searched against the chosen layout. Both GEMM sites
# are frozen at their defaults in stage 1 and freed in stage 2; moe_route is
# searched in both, because its block sizes track the layout the GEMMs consume.
# Site names are `<child kernel>.<call index>`, in body call order.
STAGE_PLAN = CompositeStagePlan(
    # Stage 1: the layout and the quant epilogues are searched against the
    # default structure.
    (PIN, "root", "moe_block_mm.0", "moe_block_mm.1", {"polish_rounds": 5}),
    # Stage 2: the structure and root are searched against that layout, with
    # everything not named (the quant epilogues) pinned where stage 1 left it.
    (
        FREE,
        "root",
        "moe_block_mm.0",
        "moe_block_mm.1",
        "moe_route.0",
        {"initial_population": 30},
    ),
    final_stage=True,
    final_stage_kwargs={"min_improvement_delta": 0.005, "polish_rounds": 2},
    # Bind the other branch of each root tunable too: the sites' structure
    # spaces and their tile ranges (m/n block sizes) are fixed at trace time,
    # so a search built on the default branch alone cannot propose the values
    # another branch admits (see `_widen_block_sizes`). Costs one body pass per
    # root tunable at bind time.
    survey_root=True,
)


def _align_sizes(
    num_tokens: int, top_k: int, local_num_experts: int, align_block_size: int
) -> tuple[int, int]:
    """Worst-case layout sizes for the compact routing.

    Only local experts can receive slots -- off-rank slots get no block -- and a
    token routes to at most `min(top_k, local_num_experts)` of them, so this
    rank receives at most `numel` such slots. The aligned layout pads at most
    `min(local_num_experts, numel)` of its experts to `align_block_size` rows:
    `numel * align_block_size` while there are fewer slots than local experts,
    and `numel + local_num_experts * (align_block_size - 1)` after that.
    """
    numel = num_tokens * min(top_k, local_num_experts)
    if numel < local_num_experts:
        max_padded = numel * align_block_size
    else:
        max_padded = numel + local_num_experts * (align_block_size - 1)
    num_blocks = (max_padded + align_block_size - 1) // align_block_size
    return max_padded, num_blocks


# The composite's child GEMM: a plain helion kernel (the composite owns tuning
# and accuracy). static_shapes=False keeps the align outputs' runtime sizes
# (max_padded / num_blocks) unspecialized, as in the fused kernel. Codegen-shape
# tunables are pinned by the composite's stage-1 scheduling (composite.py), not
# here, so this kernel carries no autotune overrides of its own.
@helion.kernel(
    static_shapes=False,
    fast_math=True,
    ignore_warnings=[
        helion.exc.TensorOperationInWrapper,
        helion.exc.ProcessGroupNameNotFound,
    ],
)
def moe_block_mm(
    output: torch.Tensor,  # [routed, N] (out; [num_tokens, N] when fuse_moe_sum)
    aq: torch.Tensor,  # [M, K] fp8; M = num_tokens (gate_up) or routed rows
    aq_scale: torch.Tensor,  # [M, K // 128]
    w: torch.Tensor,  # [E, N, K] fp8
    w_scale: torch.Tensor,  # [E, N // 128, K // 128]
    sorted_token_ids: torch.Tensor | None,  # align output, int32; None = dense layout
    expert_ids: torch.Tensor,  # align output, int32; the dense layout's flat ids
    num_tokens: int,
    top_k: int,  # real model top_k (routed experts per token)
    align_block_size: hl.constexpr,  # routed rows per aligned block (one M tile)
    split_k: hl.constexpr,
    num_tokens_post_padded: torch.Tensor,  # [1] int32: padded routed-slot count
    topk_weights: torch.Tensor | None = None,  # [num_tokens, top_k] routed weights
    block_base: torch.Tensor | None = None,  # [num_blocks] packed row of block b
    fuse_moe_sum: hl.constexpr = False,  # accumulate into the [num_tokens, N] output
    clamp_limit: hl.constexpr | None = None,  # silu/up clamp of the fused epilogue
    output_scale: torch.Tensor | None = None,  # [routed, N // 2 // 128] fp32 (out)
    # Transposed operand order (weights as the MMA's lhs). An input rather than a
    # tunable so the branch resolves at trace time: only the selected orientation
    # is traced.
    swap_ab: hl.constexpr = False,
    # Expert-major intermediate: the gate_up writes the block's packed rows and
    # the down projection reads them back. An input rather than a tunable so the
    # branch resolves at trace time.
    permuted: hl.constexpr = False,
    # Load the first weight tile before waiting on the preceding stage, so the
    # wait lands after the (producer-independent) weight load and before the
    # activation. The caller sets it only when everything read before the wait
    # is already published: the down projection always does, and the gate_up
    # does when its predecessor is the composite's internal input quant, which
    # publishes nothing this kernel reads.
    prefetch_weight: hl.constexpr = False,
    # Without the prefetch the wait can still be delayed past the routing
    # reads, to just before the K loop, whenever the predecessor publishes
    # nothing this kernel reads above it: the down projection's predecessor
    # always qualifies, the gate_up's only when the composite's input quant
    # sits in between. `prefetch_weight` already covers that case.
    wait_before_loop: hl.constexpr = False,
    # Weight layout of the fused gate_up tensor (see the W1_* constants). Only
    # the fused epilogue reads both halves, so only it is layout-aware.
    w1_style: hl.constexpr = W1_GATE_UP,
) -> None:
    M, K = aq.shape
    E, N = w.shape[0], w.shape[1]
    routed = num_tokens * top_k

    hl.specialize(M)
    hl.specialize(K)
    hl.specialize(E)
    hl.specialize(N)
    hl.specialize(top_k)

    # Each activation row serves slots_per_row consecutive routed slots: top_k
    # when aq holds one row per token (the unpermuted gate_up projection), 1
    # when one row per routed slot (everything else). num_tokens, top_k and M
    # are all specialized, so this folds to a compile-time constant.
    slots_per_row = routed // M
    assert slots_per_row >= 1 and slots_per_row * M == routed

    assert w.shape == (E, N, K)
    if fuse_moe_sum:
        # Fused combine (the down projection only): output is the
        # [num_tokens, N] layer output; each weighted routed row accumulates
        # into its token's row.
        assert topk_weights is not None
        assert output.shape == (num_tokens, N)
    else:
        # The gate_up projection stores the full gate_up row, or -- with the
        # fused silu+block-quant epilogue -- one column per intermediate
        # element.
        proj_N = N // 2 if output_scale is not None else N
        assert output.shape == (routed, proj_N)
    assert aq.dtype == w.dtype
    assert output.dtype.is_floating_point
    assert aq.stride(1) == 1
    assert output.stride(1) == 1
    if fuse_moe_sum or split_k > 1:
        # The masked atomic below builds its pointer by hand, so the row stride
        # must be the projection width (the fused act+quant epilogue implies
        # split_k == 1, so its [routed, N // 2] output never reaches it).
        assert output.shape[1] == N
        assert output.stride(0) == N
    # aq_scale may be transposed (e.g. the ue8m0 activation scales arrive as
    # [K // 128, num_tokens].t()); loads index it by (row, group) strides.
    assert w.stride(2) == 1
    assert num_tokens >= 1
    assert top_k >= 1

    # Permuted intermediate: the gate_up projection (topk_weights is None)
    # writes its output to the block's packed rows and the down projection reads
    # them back. A block's lanes are one expert's consecutive ranks, so lane i
    # of block b is row `block_base[b] + i`. The activations the gate_up reads
    # stay the
    # caller's token-order rows, and the down projection scatters its weighted
    # output to the routed slots' token-order rows, so the combine is a
    # contiguous moe_sum.
    if block_base is not None:
        assert block_base.ndim == 1
        # One base row per aligned block, the grid the down projection prunes.
        assert block_base.numel() == expert_ids.size(0)

    # Optional routed weights (the MoE combine coefficients), one value per
    # routed slot, applied per output row in the epilogue like Triton's
    # mul_routed_weight. Only the down projection passes them (slots_per_row
    # == 1, where the routed slot offs_token is also the store's row index in
    # both layouts).
    apply_weights = topk_weights is not None
    if apply_weights:
        assert slots_per_row == 1
        # Flat per-slot view under a distinct name: the branch must not rebind
        # topk_weights to a different rank. reshape(-1) always yields a
        # stride-1 flat tensor (view or copy).
        topk_weights_flat = topk_weights.reshape(-1)
        assert topk_weights_flat.numel() == routed
        assert topk_weights_flat.dtype.is_floating_point

    assert expert_ids.ndim == 1
    assert expert_ids.dtype == torch.int32
    if sorted_token_ids is not None:
        assert sorted_token_ids.ndim == 1
        assert sorted_token_ids.dtype == torch.int32

    # The routing's actual padded routed-slot count: stays on the device (the
    # grid is sized from the worst-case buffers; the count only prunes
    # in-kernel), so the composite keeps CUDA-graph compatibility.
    assert num_tokens_post_padded.dtype == torch.int32
    assert num_tokens_post_padded.numel() == 1

    assert aq_scale.ndim == 2 and w_scale.ndim == 3
    assert aq_scale.dtype == w_scale.dtype and aq_scale.is_floating_point()

    num_group_k = aq_scale.shape[1]
    num_group_n = w_scale.shape[1]
    assert w_scale.shape == (E, num_group_n, num_group_k)
    assert aq_scale.shape == (M, num_group_k)

    assert K % num_group_k == 0
    assert N % num_group_n == 0

    # aq_scale group shape must be [1, 128], w_scale group shape [128, 128].
    group_k = K // num_group_k
    group_n = N // num_group_n
    assert group_k == 128 and group_n == 128

    hl.specialize(num_group_n)
    hl.specialize(num_group_k)

    hl.specialize(group_n)
    hl.specialize(group_k)

    acc_dtype = torch.float32 if aq.is_floating_point() else torch.int32
    out_dtype = output.dtype

    # Routing contract -- aligned layout (`align_block_size > 0`): the caller
    # aligned at that block size, so each aligned block holds routed rows of
    # exactly one expert (real rows at the head, padding after) and expert_ids
    # holds the active experts in ascending order followed by a -1 tail. The
    # grid covers the worst-case buffers (num_blocks = expert_ids.size(0), the
    # tight host-computable bound); num_tokens_post_padded, the actual
    # per-batch count, stays on device -- the count gates the zero-fill branch.
    # `sorted_token_ids=None` selects the dense layout instead
    # (Triton fused_moe's naive_block_assignment): block b is routed slot b
    # with no padding, the slot mapping is derived in-kernel, and expert_ids is
    # the caller's flat topk_ids view.
    if sorted_token_ids is None:
        assert align_block_size == 1
        max_padded = routed
    else:
        max_padded = sorted_token_ids.size(0)
    num_blocks = expert_ids.size(0)
    assert num_blocks <= routed
    assert not (prefetch_weight and wait_before_loop), (
        "the prefetch waits inside the K loop; the two placements are exclusive"
    )
    assert num_blocks * align_block_size >= max_padded

    hl.specialize(max_padded)
    hl.specialize(num_blocks)

    if permuted:
        # The expert-major intermediate needs every block's packed base row.
        assert block_base is not None

    k_block_size = helion.next_power_of_2(helion.cdiv(K, split_k))
    # [E, N, K] / [E, N // 128, K // 128] with the expert axis folded into the
    # row axis, so a block's row is `expert * rows_per_expert + row`.
    w_flat = w.reshape(w.shape[0] * N, K)
    w_scale_flat = w_scale.reshape(w_scale.shape[0] * num_group_n, num_group_k)

    # Passing a scale output asks for the fused silu+block-quant epilogue; it is
    # taken only when a program owns a whole 128-wide quantization group and K
    # is accumulated in full (split-K partials cannot be quantized
    # independently). Both arms of the flag are traced, so everything they
    # produce is unified on out_dtype.
    if output_scale is not None:
        assert not apply_weights
        assert split_k == 1

    # The clamp is part of the fused silu epilogue (MoEActivation.SILU with a
    # swiglu_limit); the unfused path applies it before quantizing instead.
    if clamp_limit is not None:
        assert output_scale is not None

    fuse_act_quant = output_scale is not None
    adjusted_N = N // 2 if fuse_act_quant else N
    min_n_block_size = 128 if fuse_act_quant else 1

    qtype_max = 448.0
    qtype_min = -qtype_max
    min_scaling_factor = 1.0 / (qtype_max * 512.0)

    # One M tile covers a whole block (its extent is the root-tuned
    # `align_block_size`), so only the N tile is a block-size tunable. The
    # bound registered here is this traced branch's; the composite widens the
    # *search* range over the root branches it surveys (see
    # `_widen_block_sizes`).
    n_block_size = hl.register_block_size(min_n_block_size, adjusted_N)

    # Grid-dependency waits are inlined inside the tile loop instead of using
    # ``hl.pdl_wait`` at entry, because a site that prefetches weights must
    # issue its weight tile before waiting while a site that does not must wait
    # before its first read. ``prefetch_weight`` decides which placement this
    # compiled variant gets; either way the wait stays outside the M loop, so
    # there is one wait (or release) per program, not per row tile.
    for tile_e, tile_n, outer_k in hl.tile(
        [num_blocks, adjusted_N, K],
        block_size=[1, n_block_size, k_block_size],
    ):
        if not prefetch_weight and not wait_before_loop:
            # No prefetch and the predecessor publishes the routing ids below:
            # wait before the first read.
            hl.inline_triton("tl.extra.cuda.gdc_wait()", args=(), output_like=None)
        if not apply_weights or not fuse_moe_sum:
            # Early release: the next stage reads this kernel's output behind
            # its own grid-dependency wait, so it may be scheduled while this
            # grid is still waiting on its predecessor. The fused-combine site
            # has an unknown successor, so it keeps only the exit release.
            hl.inline_triton(
                "tl.extra.cuda.gdc_launch_dependents()", args=(), output_like=None
            )
        blk = tile_e.begin
        ntp = num_tokens_post_padded[0]
        # A block covers `align_block_size` routed rows of one expert (real
        # rows at the head, padding after), so a block is exactly one M tile:
        # its lanes are a plain arange over the block -- no M loop and no M
        # block size. The expert id is block-level, so it is read once per
        # program, and the count gate lets blocks past the count exit early.
        if blk * align_block_size < ntp:  # noqa: SIM102 - traced scalars
            e = expert_ids[blk]
            if e >= 0:
                lanes = hl.arange(align_block_size)
                rows = blk * align_block_size + lanes
                if sorted_token_ids is None:
                    # Dense layout: block b is routed slot b, derived
                    # arithmetically -- no sorted-ids load, no padding.
                    offs_token = rows
                    token_mask = rows < routed
                else:
                    row_mask = rows < max_padded
                    offs_token = hl.load(sorted_token_ids, [rows], extra_mask=row_mask)
                    token_mask = row_mask & (offs_token < routed)

                # Whether the intermediate is expert-major (`permuted`)
                # resolves at trace time, so only the taken layout is traced.
                if permuted:
                    # Lane i of the block is row `block_base[blk] + i`. The
                    # gate_up reads the caller's token-order activations and
                    # writes there; the down projection reads there and
                    # lands on the routed slot's token-order row, so the
                    # combine stays a contiguous moe_sum.
                    permuted_rows = block_base[blk] + lanes
                    aq_rows = (
                        permuted_rows if apply_weights else offs_token // slots_per_row
                    )
                    store_rows = offs_token if apply_weights else permuted_rows
                else:
                    # Routed slot offs_token reads activation row offs_token
                    # // slots_per_row (the token's row for the per-token
                    # gate_up layout; the identity for per-slot activations)
                    # and writes output row offs_token.
                    aq_rows = offs_token // slots_per_row
                    store_rows = offs_token

                if fuse_moe_sum:
                    # The combine target is the token's row in the
                    # [num_tokens, N] layer output.
                    store_rows = offs_token // top_k

                if apply_weights:
                    # Masked load: padded lanes' sentinel index is never read.
                    weight_blk = hl.load(
                        topk_weights_flat, [offs_token], extra_mask=token_mask
                    )

                # Fused silu+quant reads both halves of gate_up, so its tile
                # spans them: one dot per K step, split in the epilogue.
                acc_gu = hl.zeros(
                    [align_block_size, 2 * n_block_size if fuse_act_quant else tile_n],
                    torch.float32,
                )
                if fuse_act_quant:
                    # One row index per lane pair, gate first: the epilogue's
                    # split is then layout-independent. `adjusted_N` is the
                    # half width, and the scale blocks are `group_n` rows, so
                    # every layout below permutes whole scale groups.
                    # Literals, not the W1_* names: a name is lifted into a
                    # kernel argument, which turns the branch into a device-side
                    # `if` and widens every launch.
                    if w1_style == 0:  # W1_GATE_UP
                        w_cols = (
                            tile_n.index[None, :] + (hl.arange(2) * adjusted_N)[:, None]
                        )
                    elif w1_style == 1:  # W1_UP_GATE
                        w_cols = (
                            tile_n.index[None, :]
                            + ((1 - hl.arange(2)) * adjusted_N)[:, None]
                        )
                    else:
                        # Group-interleaved: gate group 2g precedes up group 2g+1.
                        block, lane_in = (
                            tile_n.index // group_n,
                            tile_n.index % group_n,
                        )
                        w_cols = (block * (2 * group_n) + lane_in)[None, :] + (
                            hl.arange(2) * group_n
                        )[:, None]
                    w_cols = w_cols.reshape(-1)

                if wait_before_loop:
                    # Delayed as far as the placement allows: the routing reads
                    # above are published, only the activation inside the loop
                    # waits on the preceding stage. Outside the loop, so the K
                    # loop keeps its software pipeline.
                    hl.inline_triton(
                        "tl.extra.cuda.gdc_wait()", args=(), output_like=None
                    )

                # Keep block_size = group_k for the K dimension so the
                # block scale is constant across each inner tile.
                for tile_k in hl.tile(outer_k.begin, outer_k.end, block_size=group_k):
                    gk_idx = tile_k.id
                    # Weight tiles never depend on the producing stage: issue
                    # them before the down projection's in-loop wait.
                    # Row indices through flattened [E * N, K] views: triton 3.9
                    # rejects a 0-dim index tensor, and a 1-wide vector would
                    # make the load 3-D (a leading extent-1 axis). Folded into
                    # the row axis the load stays 2-D.
                    if fuse_act_quant:
                        # Both gate_up halves; a padded lane of the last n tile
                        # (>= adjusted_N, or past N off the up half) is masked.
                        w_blk = hl.load(
                            w_flat,
                            [e * N + w_cols, tile_k],
                            extra_mask=(w_cols < N)[:, None],
                        )
                        w_scale_blk = hl.load(
                            w_scale_flat,
                            [
                                e * num_group_n + w_cols // group_n,
                                gk_idx + hl.arange(1),
                            ],
                            extra_mask=(w_cols // group_n < num_group_n)[:, None],
                        ).t()
                    else:
                        w_blk = hl.load(w_flat, [e * N + tile_n.index, tile_k])
                        w_scale_blk = hl.load(
                            w_scale_flat,
                            [
                                e * num_group_n + tile_n.index // group_n,
                                gk_idx + hl.arange(1),
                            ],
                        ).t()
                    if prefetch_weight:
                        # Wait after the weight tile (and the routing reads
                        # above) but before the activation, so the prefetch
                        # overlaps the preceding stage's tail.
                        hl.inline_triton(
                            "tl.extra.cuda.gdc_wait()",
                            args=(),
                            output_like=None,
                        )
                    aq_blk = hl.load(
                        aq, [aq_rows, tile_k], extra_mask=token_mask[:, None]
                    )

                    if swap_ab:
                        acc_blk = (
                            hl.dot(w_blk, aq_blk.t(), out_dtype=acc_dtype)
                            .t()
                            .to(torch.float32)
                        )
                    else:
                        acc_blk = hl.dot(aq_blk, w_blk.t(), out_dtype=acc_dtype).to(
                            torch.float32
                        )

                    aq_scale_blk = hl.load(
                        aq_scale,
                        [aq_rows, gk_idx + hl.arange(1)],
                        extra_mask=token_mask[:, None],
                    )

                    acc_gu = acc_gu + (aq_scale_blk * w_scale_blk) * acc_blk

                if fuse_act_quant:
                    # silu(gate) * up, then per-128-group fp8 quantization --
                    # the epilogue form of ops.silu_and_mul_per_block_quant
                    # (scale = amax / 448 clamped, q = act / scale, RN cast).
                    # act is [align_block_size, n_block_size] with n_block_size a power
                    # of two >= 128, so the grouped reshape yields one 128-wide
                    # group per (row, group) pair and the reduction keeps that
                    # [align_block_size, groups] shape.
                    # The two halves are contiguous along the last axis; the
                    # split removes the size-two axis after permuting it last.
                    gate, up = hl.split(
                        acc_gu.reshape(align_block_size, 2, n_block_size).permute(
                            0, 2, 1
                        )
                    )
                    if clamp_limit is None:
                        act = gate * torch.sigmoid(gate) * up
                    else:
                        # MoEActivation.SILU with a swiglu_limit, as
                        # swiglu_limit_func applies it: the gate is clamped from
                        # above only, the up half symmetrically, and both before
                        # the nonlinearity so the group scale quantizes the
                        # clamped activation.
                        gate = torch.clamp_max(gate, clamp_limit)
                        act = (
                            gate
                            * torch.sigmoid(gate)
                            * torch.clamp(up, -clamp_limit, clamp_limit)
                        )
                    num_group_tile = n_block_size // 128
                    act_grouped = act.reshape(align_block_size, num_group_tile, 128)
                    s = torch.amax(torch.abs(act_grouped), dim=-1).to(torch.float32)
                    s = (s * (1.0 / qtype_max)).clamp(min=min_scaling_factor)
                    q = (act_grouped / s[:, :, None]).clamp(qtype_min, qtype_max)
                    acc = q.reshape(act.shape)
                    group_idx = tile_n.begin // 128 + hl.arange(num_group_tile)
                    hl.store(
                        output_scale,
                        [store_rows, group_idx],
                        s,
                        extra_mask=token_mask[:, None]
                        & (group_idx < (adjusted_N // 128))[None, :],
                    )
                else:
                    acc = acc_gu

                # Routed weight per output row (Triton's
                # mul_routed_weight), indexed by the routed slot (aq_rows
                # would be wrong in the permuted layout, where it holds
                # permuted rows). Split-K partials are disjoint K-slices
                # of the same output row, so weighting each partial
                # equals weighting the total: sum_k(w * P_k) == w * P.
                if apply_weights:
                    acc = acc * weight_blk[:, None]

                if split_k == 1 and not fuse_moe_sum:
                    hl.store(
                        output,
                        [store_rows, tile_n],
                        acc.to(out_dtype),
                        extra_mask=token_mask[:, None],
                    )
                else:
                    # Atomic accumulate: split-K partials are disjoint K-slices
                    # of the same output row, and the folded top_k combine
                    # (fuse_moe_sum) lands several rows on one token, so both
                    # need read-modify-write (the output was pre-zeroed above).
                    # Masked lanes must not be issued at all: their index is the
                    # padding sentinel, which is one row past the output, and
                    # redirecting them to a valid row (the previous
                    # ``torch.where(..., 0)``) serializes every padded lane of
                    # every block on one address. ``hl.atomic_add`` has no mask
                    # parameter, so emit the Triton atomic directly -- it masks
                    # the address, not just the value.
                    hl.inline_triton(
                        _MASKED_ATOMIC_ADD,
                        args={
                            "p": output,
                            "r": store_rows * N,  # element row offset
                            "n": tile_n.index,
                            "v": acc.to(out_dtype),
                            "m": token_mask[:, None],
                        },
                        output_like=None,
                    )

    # Exit release: the next kernel may be scheduled as this grid's warps
    # finish. PDL ops must be bare top-level statements, and this kernel serves
    # both GEMM sites, so the release cannot be conditional on the site.
    hl.pdl_launch_dependents()


def _align_routing(
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor | None,
    global_num_experts: int,
    block_size: int,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Align the routing once for both GEMMs at `block_size`, so each
    aligned block holds routed rows of exactly one expert.

    The layout is compact (`ignore_invalid_experts=True`): a slot routed to
    another rank gets no block, so both GEMMs prune their grids to the blocks
    this rank computes. Those slots' staged rows stay unwritten, which the
    pad-aware `ops.moe_sum` skips at the combine.

    At block_size == 1 (and no expert_map) the alignment is skipped: every
    routed slot is its own block, so the dense layout (sorted_token_ids=None,
    expert = topk_ids[p]) satisfies the stage contract, and the padded count
    is synthesized like `_prepare_expert_assignment`'s naive path. The GEMM
    only reads `expert_ids[blk]`, so block order does not matter.
    """
    if block_size == 1 and expert_map is None:
        return (
            None,
            topk_ids.view(-1),
            torch.full(
                (1,),
                topk_ids.numel() * block_size,
                dtype=torch.int32,
                device=topk_ids.device,
            ),
        )

    return moe_align_block_size(
        topk_ids,
        block_size,
        global_num_experts,
        expert_map,
        ignore_invalid_experts=True,
    )


def _simulate_routing(
    num_tokens: int,
    E: int,
    top_k: int,
    routing_seed: int = 0,
    scale_dtype: torch.dtype = torch.float32,
    fixed_seed: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One synthetic routing draw: top_k expert ids and their routed weights.

    Gaussian gating logits (i.i.d. across experts, i.e. uniform expected load)
    pushed through the production router, `fused_topk`. With `fixed_seed`
    the draw is seeded per shape and draw so autotuning is reproducible;
    otherwise it comes from the global RNG. Runs eagerly so it produces
    concrete values under the autotuner's FakeTensorMode.

    Ids are in the global expert space; the caller decides which rank the case
    models (see `_local_rank_for`).
    """
    from torch._subclasses.fake_tensor import unset_fake_temporarily

    with unset_fake_temporarily():
        gen = (
            torch.Generator(device="cuda").manual_seed(
                num_tokens * 1000 + E * 10 + top_k + routing_seed * 7919
            )
            if fixed_seed
            else None
        )
        gating = torch.randn(
            num_tokens, E, dtype=scale_dtype, device="cuda", generator=gen
        )
        topk_weights, topk_ids, _ = fused_topk(gating, gating, top_k, renormalize=True)
    return topk_ids, topk_weights


def _local_rank_for(topk_ids: torch.Tensor, num_local_experts: int) -> int:
    """The expert-parallel rank this draw loads most heavily.

    A step's latency is set by its busiest rank: the others finish their expert
    kernel early and wait in the finalize collective, so tuning for the busiest
    rank approximates the step time. It also guarantees the case has work -- at
    small batches most ranks get no slot at all (34% at EP=8, one token), and a
    no-op rank's timing says nothing about any config.

    `topk_ids` comes from `_simulate_routing`'s fake-mode escape, so this
    runs under the same escape: the ids are concrete tensors even while the
    autotuner traces the input generator under FakeTensorMode.
    """
    from torch._subclasses.fake_tensor import unset_fake_temporarily

    with unset_fake_temporarily():
        slots_per_rank = torch.bincount(
            topk_ids.flatten().to(torch.int64) // num_local_experts
        )
        return int(slots_per_rank.argmax())


def _expert_map_for(
    topk_ids: torch.Tensor, num_experts: int, num_local_experts: int
) -> torch.Tensor | None:
    """The dispatch map of the rank this draw loads most heavily.

    None when every expert is local. The local shard is contiguous and
    reindexed from 0, every other expert -1, as a TP+EP rank receives it. Only
    the map's length and shard size reach the traced kernel, so a map chosen for
    tuning costs nothing at runtime -- where the real dispatch map is used.
    """
    if num_local_experts == num_experts:
        return None
    rank = _local_rank_for(topk_ids, num_local_experts)
    expert_map = torch.full(
        (num_experts,), -1, dtype=torch.int32, device=topk_ids.device
    )
    expert_map[rank * num_local_experts : (rank + 1) * num_local_experts] = (
        torch.arange(num_local_experts, dtype=torch.int32, device=topk_ids.device)
    )
    return expert_map


def _replace_routing(
    args: tuple[Any, ...], topk_weights: torch.Tensor, topk_ids: torch.Tensor
) -> tuple[Any, ...]:
    """Reuse a case's tensors with a different routing draw (multi-input).

    The modelled rank follows the new draw -- its busiest rank, like the base
    input -- so a draw is never scored on a rank that this draw leaves empty.
    """
    (
        output,
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        a1q_scale,
        _topk_weights,
        _topk_ids,
        expert_map,
        global_num_experts,
        workspace13,
        workspace2,
        clamp_limit,
        w1_style,
    ) = args
    # The modelled rank follows the new draw: E is the map's length (or, with
    # every expert local, the shard's own width).
    return (
        output,
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        a1q_scale,
        topk_weights,
        topk_ids,
        _expert_map_for(
            topk_ids,
            expert_map.numel() if expert_map is not None else w1.shape[0],
            w1.shape[0],
        ),
        global_num_experts,
        workspace13,
        workspace2,
        clamp_limit,
        w1_style,
    )


def _generate_input(
    E: int,
    K: int,
    N: int,
    num_tokens: int,
    top_k: int,
    fp8: torch.dtype,
    ep_size: int = 1,
    clamp_limit: float | None = None,
    routing_seed: int = 0,
    fixed_seed: bool = True,
    fp8_input: bool = True,
) -> tuple[Any, ...]:
    assert E % ep_size == 0
    num_local_experts = E // ep_size

    scale_dtype = torch.float32
    out_dtype = torch.bfloat16
    scale = 1.0 / math.sqrt(K)

    num_group_k = K // GROUP_K
    num_group_n = N // GROUP_N

    # GEMM1 projects to the gate_up tensor [*, N]; silu_and_mul folds it to the
    # [*, N // 2] intermediate; GEMM2 (down projection) maps the intermediate
    # back to the model hidden dim H == K, producing the layer's [num_tokens, H]
    # output (the weighted routed rows reduced over top_k).
    intermediate = N // 2
    H = K
    num_group_i = intermediate // GROUP_N
    num_group_h = H // GROUP_N

    # topk_ids live in the global expert space, as a TP+EP rank receives them;
    # the routed combine weights come from the same seeded draw.
    topk_ids, topk_weights = _simulate_routing(
        num_tokens, E, top_k, routing_seed, scale_dtype, fixed_seed
    )

    scale2 = 1.0 / math.sqrt(intermediate)
    # fp8_input=False leaves the activation unquantized (bf16): the kernel then
    # quantizes it internally and a1q_scale is None.
    hidden_states = (scale * (0.5 + torch.rand(num_tokens, K, device="cuda"))).to(
        fp8 if fp8_input else out_dtype
    )
    w1 = (scale * (0.5 + torch.rand(num_local_experts, N, K, device="cuda"))).to(fp8)
    w2 = (
        scale2 * (0.5 + torch.rand(num_local_experts, H, intermediate, device="cuda"))
    ).to(fp8)
    # Layer-level output: the top_k-weighted rows reduced over top_k.
    output = torch.zeros((num_tokens, H), dtype=out_dtype, device="cuda")

    a1q_scale = None
    if fp8_input:
        # Row-major [num_tokens, K // GROUP_K], as the modular prepare's
        # moe_kernel_quantize_input produces it (the column-major
        # [K // GROUP_K, num_tokens] form is DeepGEMM's internal layout).
        a1q_scale = 0.5 + torch.rand(
            num_tokens, num_group_k, dtype=scale_dtype, device="cuda"
        )
        a1q_scale = _ceil_to_ue8m0(a1q_scale)

    # Weight scales: w1 [E, num_group_n, num_group_k], w2 [E, num_group_h,
    # num_group_i].
    w1_scale = 0.5 + torch.rand(
        num_local_experts, num_group_n, num_group_k, dtype=scale_dtype, device="cuda"
    )
    w1_scale = _ceil_to_ue8m0(w1_scale)
    w2_scale = 0.5 + torch.rand(
        num_local_experts, num_group_h, num_group_i, dtype=scale_dtype, device="cuda"
    )
    w2_scale = _ceil_to_ue8m0(w2_scale)

    # A TP+EP rank's view: the rank this draw loads most heavily owns the local
    # experts (reindexed from 0), every other expert is -1. Off-rank slots never
    # get blocks, so GEMM2 zero-fills their output rows -- the rank's partial
    # sum.
    expert_map = _expert_map_for(topk_ids, E, num_local_experts)
    global_num_experts = E

    # Scratch workspaces shared by the Helion kernel and the custom baselines
    # (the same tuple is forwarded to both): workspace2 stages the bf16 gate_up
    # cache [num_tokens, top_k, N] and workspace13 the bf16 GEMM2 output
    # [num_tokens, top_k, H] (TritonExperts' intermediate_cache1 / _3 roles).
    workspace13 = torch.empty(
        (num_tokens, top_k, max(intermediate, H)), dtype=out_dtype, device="cuda"
    )
    workspace2 = torch.empty(
        (num_tokens, top_k, max(N, H)), dtype=out_dtype, device="cuda"
    )
    return (
        output,
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        a1q_scale,
        topk_weights,
        topk_ids,
        expert_map,
        global_num_experts,
        workspace13,
        workspace2,
        clamp_limit,
        W1_STYLE,
    )


def generate_inputs() -> dict[CaseKey, CaseInputs]:
    # Hardcoded switch: with a fixed seed the weights, scales and routing draws
    # are identical on every run, so autotuning and benchmarking reproduce. Set
    # it to False to draw fresh inputs per call, e.g. to check that a tuned
    # config is not fitted to one sample.
    fixed_seed = True

    # Hardcoded switch: fp8 activations are the production input (the layer
    # quantizes before the MoE). Set it to False to hand the kernel bf16
    # activations instead, which it quantizes internally -- the shape
    # FlashInfer's block-scale kernel expects, so it can be compared directly.
    fp8_input = False

    # The Helion kernel is autotuned per shape.
    # num_tokens_list follows the cudagraph_capture_sizes pattern but is capped
    # here to cover only small values.
    num_tokens_list = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256]

    fp8: torch.dtype = current_platform.fp8_dtype()

    # (E, top_k, EP, (K, N), clamp_limit) entries. E is the model's global
    # expert count and EP the deployment's expert-parallel size: the rank under
    # test owns E // EP experts at full intermediate width (N = 2 *
    # intermediate). clamp_limit is the model config's ``swiglu_limit`` -- the
    # MoEActivation.SILU clamp the fused epilogue applies -- or None when the
    # config sets none.
    # - Qwen3-30B-A3B, 1x H100 (~34GB fp8 weights), TP=1/EP=1: 128 experts,
    #   hidden 2048, intermediate 768. silu, no swiglu_limit.
    # - Qwen3-235B-A22B, 4x H100 (~240GB fp8 weights), TP=4/EP=4: 128
    #   experts, hidden 4096, intermediate 1536. silu, no swiglu_limit.
    # - GLM-5.3, 8x H200 (~745GB fp8 weights, the minimum single-node fit),
    #   TP=8/EP=8: 256 experts, hidden 6144, intermediate 2048. silu, no
    #   swiglu_limit.
    # - GLM-5.3-Flash, 8x H100: 288 experts, hidden 4096, intermediate 2048.
    #   silu with swiglu_limit 10.0, so the fused epilogue must clamp.
    e_topk_ep_kn_clamp_list: list[
        tuple[int, int, int, tuple[int, int], float | None]
    ] = [
        # (128, 8, 1, (2048, 1536), None),  # Qwen3-30B-A3B
        # (128, 8, 4, (4096, 3072), None),  # Qwen3-235B-A22B
        (256, 8, 8, (6144, 4096), None),  # GLM-5.3
        # (256, 8, 1, (6144, 512), None),  # GLM-5.3
        # (256, 8, 1, (2048, 1024), None),  # Qwen4-35B-A3B
        # (288, 8, 8, (4096, 4096), 10.0),  # GLM-5.3-Flash
    ]

    inputs = {}
    for num_tokens, (E, top_k, ep_size, (K, N), clamp_limit) in product(
        num_tokens_list, e_topk_ep_kn_clamp_list
    ):
        # Tune over two routing draws: a single draw is a poor estimate of the
        # padding/occupancy a config sees because per-expert load varies between
        # draws, and two independent draws take that sampling noise below the
        # gap between candidates.
        base = _generate_input(
            E,
            K,
            N,
            num_tokens,
            top_k,
            fp8,
            ep_size,
            clamp_limit,
            fixed_seed=fixed_seed,
            fp8_input=fp8_input,
        )
        n_routing = 4
        arg_sets = [base]
        for seed in range(1, n_routing):
            topk_ids, topk_weights = _simulate_routing(
                num_tokens, E, top_k, seed, fixed_seed=fixed_seed
            )
            arg_sets.append(_replace_routing(base, topk_weights, topk_ids))
        inputs[
            CaseKey(
                {
                    "E": E,
                    "EP": ep_size,
                    "K": K,
                    "N": N,
                    "topk": top_k,
                    "num_tokens": num_tokens,
                    "in_dtype": str(fp8),
                }
            )
        ] = tuple(arg_sets)

    return inputs


_pick_cache: dict[tuple[int, int, int, int, int, int, str], CaseKey | None] = {}


def pick_config(args: tuple[Any, ...], config_keys: list[CaseKey]) -> CaseKey | None:
    """Pick the best pre-tuned joint config for the given input shape.

    Candidates share the runtime input dtype and EP: EP decides the traced body
    of the routing child (its `expert_map` gather is trace-time conditional, so
    a section from another EP bucket would mis-adapt its per-op lists). Among
    those, the ranking is total, so exactly one key is returned:

    1. an exact key match (same E, EP, K, N, top_k and num_tokens);
    2. routed slots per local expert, `num_tokens * top_k * EP / E`, as a
       log-ratio distance -- the routing child's work is set by this regime,
       and the ratio folds in `E`, `EP`, `top_k` and `num_tokens` (nt=1024 at
       EP=1, E=256, topk=8 is the same regime as nt=128 at EP=8);
    3. the local expert count, then N, then K -- what sizes the projections;
    4. the batch size bucketed to the smallest tuned value >= runtime, then the
       nearest `num_tokens`, then the nearest `top_k` (which, with equal load,
       is the key's remaining distinction).
    """
    if not config_keys:
        return None

    output, hidden_states, w1, w2, w1_s, w2_s, a1q_s, topk_w, topk_ids = args[:9]
    global_num_experts = args[10]

    num_tokens, K = hidden_states.shape
    top_k = topk_ids.shape[1]
    # w1 holds this rank's local experts; EP follows from the global count.
    num_local_experts, N = w1.shape[0], w1.shape[1]
    ep_size = global_num_experts // num_local_experts
    in_dtype = str(hidden_states.dtype)
    if hidden_states.dtype != current_platform.fp8_dtype():
        # A non-fp8 input is quantized inside the kernel, so the compiled stages
        # are the fp8 ones: match their configs.
        in_dtype = str(current_platform.fp8_dtype())

    cache_key = (global_num_experts, ep_size, K, N, top_k, num_tokens, in_dtype)
    if cache_key in _pick_cache:
        return _pick_cache[cache_key]

    candidates: list[CaseKey] = []
    for key in config_keys:
        if key.is_default():
            continue
        if not all(
            k in key for k in ("E", "EP", "K", "N", "num_tokens", "topk", "in_dtype")
        ):
            continue
        if key["in_dtype"] != in_dtype or key["EP"] != ep_size:
            continue
        candidates.append(key)

    if not candidates:
        _pick_cache[cache_key] = None
        return None

    # Routed slots per local expert for the runtime shape, the load regime the
    # tuned configs are ranked against.
    want_load = num_tokens * top_k * ep_size / global_num_experts

    def load_distance(key: CaseKey) -> float:
        have = key["num_tokens"] * key["topk"] * key["EP"] / key["E"]
        return abs(math.log2(have / want_load))

    def sort_key(key: CaseKey) -> tuple[Any, ...]:
        nt = key["num_tokens"]
        exact = not (
            key["E"] == global_num_experts
            and key["K"] == K
            and key["N"] == N
            and key["topk"] == top_k
            and nt == num_tokens
        )
        return (
            0 if not exact else 1,
            load_distance(key),
            abs(key["E"] // key["EP"] - num_local_experts),
            abs(key["N"] - N),
            abs(key["K"] - K),
            abs(key["topk"] - top_k),
            0 if nt >= num_tokens else 1,
            abs(nt - num_tokens),
        )

    result = min(candidates, key=sort_key)
    _pick_cache[cache_key] = result
    return result


def fake_impl(
    output: torch.Tensor,  # [num_tokens, H] (reduced layer output)
    hidden_states: torch.Tensor,  # [num_tokens, K] fp8
    w1: torch.Tensor,  # [E, N, K] fp8 (gate_up, N = 2 * intermediate)
    w2: torch.Tensor,  # [E, H, intermediate] fp8 (down projection)
    w1_scale: torch.Tensor,  # [E, N // 128, K // 128]
    w2_scale: torch.Tensor,  # [E, H // 128, intermediate // 128]
    a1q_scale: torch.Tensor | None,  # [num_tokens, K // 128]; None if not fp8
    topk_weights: torch.Tensor,  # [num_tokens, top_k] routed combine weights
    topk_ids: torch.Tensor,  # [num_tokens, top_k]
    expert_map: torch.Tensor | None,  # [global_num_experts] or None
    global_num_experts: int,
    workspace13: torch.Tensor,  # scratch for intermediate scales
    workspace2: torch.Tensor,  # scratch for quantized intermediate
    clamp_limit: float | None = None,  # swiglu_limit of the gated activation
) -> None:
    return


def _silu_mul_block_quant(
    gate_up: torch.Tensor,  # [routed, N] bf16, gate || up
    clamp_limit: float | None,
    act_out: torch.Tensor | None = None,  # [routed, N // 2] bf16 scratch
) -> tuple[torch.Tensor, torch.Tensor]:
    """silu(gate) * up, then per-128-group fp8 quantization of each row.

    Without a clamp limit this is the fused CUDA op. With one it takes the two
    steps `TritonExperts` falls back to -- `swiglu_limit_func` into bf16,
    then the block quantization -- because the fused op has no clamp argument.
    """
    if clamp_limit is None:
        return ops.silu_and_mul_per_block_quant(
            gate_up, group_size=GROUP_K, quant_dtype=torch.float8_e4m3fn
        )
    routed, N = gate_up.shape
    act = (
        torch.empty((routed, N // 2), dtype=gate_up.dtype, device=gate_up.device)
        if act_out is None
        else act_out
    )
    swiglu_limit_func(act, gate_up, clamp_limit)
    return moe_kernel_quantize_input(
        act, None, torch.float8_e4m3fn, False, [GROUP_K, GROUP_K]
    )


def _stage_pair(
    cache: torch.Tensor | None,  # bf16 workspace cache; None = always allocate
    device: torch.device,
    val_nbytes: int,
    val_dtype: torch.dtype,
    val_shape: tuple[int, ...],
    scale_shape: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Carve an (fp8 values, float32 scales) pair out of `cache`.

    The stage scratch these replace is dead before the next stage writes, so one
    cache covers all of them; a shape whose pair does not fit gets fresh buffers
    instead (decided at trace time, so still outside any captured region).
    """
    n_scale = math.prod(scale_shape) * 4
    capacity = 0 if cache is None else cache.numel() * cache.element_size()
    if cache is None or val_nbytes + n_scale > capacity:
        return (
            torch.empty(val_shape, dtype=val_dtype, device=device),
            torch.empty(scale_shape, dtype=torch.float32, device=device),
        )
    buf = cache.view(-1).view(torch.uint8)
    values = buf[:val_nbytes].view(val_dtype).view(val_shape)
    scales = (
        buf[val_nbytes : val_nbytes + n_scale].view(torch.float32).view(scale_shape)
    )
    return values, scales


def baseline(
    output: torch.Tensor,  # [num_tokens, H] out_dtype (reduced layer output)
    hidden_states: torch.Tensor,  # [num_tokens, K] fp8
    w1: torch.Tensor,  # [E, N, K] fp8 (gate_up, N = 2 * intermediate)
    w2: torch.Tensor,  # [E, H, intermediate] fp8 (down projection)
    w1_scale: torch.Tensor,  # [E, N // 128, K // 128]
    w2_scale: torch.Tensor,  # [E, H // 128, intermediate // 128]
    a1q_scale: torch.Tensor | None,  # [num_tokens, K // 128]; None if not fp8
    topk_weights: torch.Tensor,  # [num_tokens, top_k] routed combine weights
    topk_ids: torch.Tensor,  # [num_tokens, top_k]
    expert_map: torch.Tensor | None,  # [global_num_experts] or None
    global_num_experts: int,
    workspace13: torch.Tensor,  # scratch, unused by this reference
    workspace2: torch.Tensor,  # scratch, unused by this reference
    clamp_limit: float | None = None,  # swiglu_limit of the gated activation
    w1_style: int = W1_GATE_UP,  # layout of the fused gate_up tensor
) -> None:
    """Eager layer reference: GEMM1 reference, silu+quant op, weighted GEMM2
    reference, then moe_sum.

    Mode-agnostic (the permuted kernel computes the same layer values in a
    different row order, so the unpermuted reference validates both).
    """
    num_tokens = hidden_states.shape[0]
    top_k = topk_ids.shape[1]
    N = w1.shape[1]
    H = w2.shape[1]
    routed = num_tokens * top_k
    assert w1_style in (W1_GATE_UP, W1_UP_GATE), f"unknown w1_style={w1_style}"

    if a1q_scale is None:
        # Non-fp8 input: quantize with the same block quantizer the kernel uses,
        # so the reference models the kernel's arithmetic instead of carrying
        # independent fp8 rounding.
        hidden_states, a1q_scale = moe_kernel_quantize_input(
            hidden_states,
            None,
            current_platform.fp8_dtype(),
            False,
            [GROUP_K, GROUP_K],
        )

    # GEMM1 reference: bf16 gate_up in routed-row order. The reference aligns
    # at its own block size; the layer output is invariant to the layout.
    gate_up = torch.empty((routed, N), dtype=output.dtype, device=hidden_states.device)
    align_block_size = helion.next_power_of_2(num_tokens)
    sorted_token_ids, expert_ids, _ = _align_routing(
        topk_ids, expert_map, global_num_experts, align_block_size
    )
    if sorted_token_ids is None:
        # Dense layout (align_block_size == 1): block b is routed slot b.
        # Materialize the identity mapping so the loops below stay
        # layout-agnostic.
        sorted_token_ids = torch.arange(
            routed, dtype=torch.int32, device=hidden_states.device
        )
    max_padded = sorted_token_ids.numel()
    a_deq = hidden_states.to(torch.float32) * a1q_scale.to(
        torch.float32
    ).repeat_interleave(GROUP_K, dim=1)
    for blk in range(expert_ids.numel()):
        e = int(expert_ids[blk])
        if e < 0:
            continue
        rows = torch.arange(align_block_size, device=sorted_token_ids.device)
        rows = rows + blk * align_block_size
        rows = rows[rows < max_padded]
        offs = sorted_token_ids[rows].to(torch.long)
        offs = offs[offs < routed]
        if offs.numel() == 0:
            continue
        w1_e = w1[e].to(torch.float32)
        w1_s = (
            w1_scale[e]
            .to(torch.float32)
            .repeat_interleave(GROUP_N, dim=0)
            .repeat_interleave(GROUP_K, dim=1)
        )
        gate_up[offs] = (a_deq[offs // top_k] @ (w1_e * w1_s).t()).to(output.dtype)
    if w1_style == W1_GATE_UP:
        hq, hq_scale = _silu_mul_block_quant(gate_up, clamp_limit)
    else:
        # `gate_up` is in the caller's layout, so the reference applies the same
        # 128-row group permutation the child's baseline does.
        intermediate = N // 2
        hq = torch.empty(
            (routed, intermediate),
            dtype=current_platform.fp8_dtype(),
            device=gate_up.device,
        )
        hq_scale = torch.empty(
            (routed, intermediate // GROUP_K),
            dtype=torch.float32,
            device=gate_up.device,
        )
        _act_quant.baseline(
            hq, gate_up, hq_scale, GROUP_K, clamp_limit, w1_style=w1_style
        )

    # GEMM2 reference: weighted routed rows, then reduce over top_k.
    hq_deq = hq.to(torch.float32) * hq_scale.to(torch.float32).repeat_interleave(
        GROUP_K, dim=1
    )
    w_flat = topk_weights.reshape(-1).to(torch.float32)
    out_rows = torch.zeros((routed, H), dtype=output.dtype, device=hidden_states.device)
    for blk in range(expert_ids.numel()):
        e = int(expert_ids[blk])
        if e < 0:
            continue
        rows = torch.arange(align_block_size, device=sorted_token_ids.device)
        rows = rows + blk * align_block_size
        rows = rows[rows < max_padded]
        offs = sorted_token_ids[rows].to(torch.long)
        offs = offs[offs < routed]
        if offs.numel() == 0:
            continue
        w2_e = w2[e].to(torch.float32)
        w2_s = (
            w2_scale[e]
            .to(torch.float32)
            .repeat_interleave(GROUP_N, dim=0)
            .repeat_interleave(GROUP_K, dim=1)
        )
        result = hq_deq[offs] @ (w2_e * w2_s).t()
        out_rows[offs] = (result * w_flat[offs][:, None]).to(output.dtype)
    output.copy_(out_rows.view(num_tokens, top_k, H).sum(dim=1).to(output.dtype))


def _baseline_accuracy_check(actual: object, expected: object) -> None:
    """Accuracy check that compares only `output`.

    The workspace caches hold the bf16 gate_up and weighted GEMM2 scratch (and
    the silu+quant op mints its own outputs), which the reference does not
    reproduce byte-identically; the GEMM sites are validated end to end by the
    whole-output comparison.
    """
    if isinstance(actual, tuple | list):
        assert isinstance(expected, tuple | list)
        assert_close_with_mismatch_tolerance(
            actual[0], expected[0], atol=1e-1, rtol=1e-1
        )
    elif actual is not None:
        assert_close_with_mismatch_tolerance(actual, expected, atol=1e-1, rtol=1e-1)


# Quantized GEMM kernels can have relatively large numerical differences from
# the baseline, so the accuracy check runs at a loose 1e-1 tolerance. It also
# compares only ``output``: the workspace caches hold gate_up / GEMM2 scratch
# the reference does not reproduce, so autotune_baseline_accuracy_check_fn
# excludes them (see _baseline_accuracy_check).
@register_kernel(
    mutates_args=["output", "workspace13", "workspace2"],
    config_picker=pick_config,
    input_generator=generate_inputs,
    fake_impl=fake_impl,
    use_variant_config=True,
    stage_plan=STAGE_PLAN,
    helion_settings=helion.Settings(
        autotune_baseline_fn=baseline,
        autotune_baseline_accuracy_check_fn=_baseline_accuracy_check,
        ignore_warnings=[
            helion.exc.TensorOperationInWrapper,
            helion.exc.ProcessGroupNameNotFound,
        ],
    ),
)
def mega_moe_block_mm(
    run,
    output: torch.Tensor,  # [num_tokens, H] (reduced layer output)
    hidden_states: torch.Tensor,  # [num_tokens, K] fp8
    w1: torch.Tensor,  # [E, N, K] fp8 (gate_up, N = 2 * intermediate)
    w2: torch.Tensor,  # [E, H, intermediate] fp8 (down projection)
    w1_scale: torch.Tensor,  # [E, N // 128, K // 128]
    w2_scale: torch.Tensor,  # [E, H // 128, intermediate // 128]
    a1q_scale: torch.Tensor | None,  # [num_tokens, K // 128]; None if not fp8
    topk_weights: torch.Tensor,  # [num_tokens, top_k]
    topk_ids: torch.Tensor,  # [num_tokens, top_k]
    expert_map: torch.Tensor | None,
    global_num_experts: int,
    workspace13: torch.Tensor,
    workspace2: torch.Tensor,
    clamp_limit: float | None = None,
    # Layout of the fused gate_up tensor (see the W1_* constants). An input
    # rather than a tunable: it is a property of the weights the backend
    # loaded, so it selects a traced branch but never a search dimension.
    w1_style: int = W1_GATE_UP,
) -> None:
    num_tokens = hidden_states.shape[0]
    top_k = topk_ids.shape[1]
    N = w1.shape[1]
    H = w2.shape[1]
    routed = num_tokens * top_k

    # ``permuted`` keeps the intermediate expert-major: GEMM1 writes its output
    # to the block's packed rows and GEMM2 reads it back from there. Nothing is
    # permuted on the routing side -- GEMM1 always reads the caller's
    # token-order activations.
    permuted = run.tunable("permuted", _DefaultTrueBooleanFragment())
    # Each GEMM site's operand order; the child takes it as a constexpr input so
    # only the selected orientation is traced.
    swap_ab_1 = run.tunable("swap_ab_1", BooleanFragment())
    swap_ab_2 = run.tunable("swap_ab_2", BooleanFragment())

    # The alignment is the routed rows of one aligned block, i.e. one M tile's
    # extent; its default is the small-batch formula (a block per expert
    # segment), and the search covers every power of two up to the batch.
    _align_hi = helion.next_power_of_2(num_tokens)
    _align_default = min(
        helion.next_power_of_2(routed // global_num_experts) * 2, _align_hi
    )
    align_block_size = run.tunable(
        "align_block_size",
        PowerOfTwoFragment(1, _align_hi, default_val=_align_default),
    )

    # Fold the top_k combine into GEMM2's store: each weighted routed row
    # atomically accumulates into its token's output row (the child pre-zeroes
    # the output), replacing the mm2_out staging cache + moe_sum.
    fuse_moe_sum = run.tunable("fuse_moe_sum", BooleanFragment())
    # Whether each site issues its first weight tile before waiting on the
    # preceding stage. Worth tunables rather than always-on: an in-loop GDC wait
    # makes Triton skip software pipelining for that loop (as it does for CTA
    # barriers, triton PR #11906), so prefetching and a pipelined K loop are
    # mutually exclusive, and the two sites have different predecessors. The
    # gate_up site can only prefetch when the stage before it publishes nothing
    # it reads (the composite's internal input quant); the down projection
    # always can.
    prefetch_weight_1 = run.tunable("prefetch_weight_1", BooleanFragment())
    prefetch_weight_2 = run.tunable("prefetch_weight_2", BooleanFragment())

    # The child GEMM takes split-K as an input (one kernel serves both stages),
    # so each stage gets its own root tunable; their K ranges differ (the
    # hidden dim for the gate_up projection, the intermediate for the down
    # projection). fuse_act_quant folds silu+block-quant into GEMM1's
    # epilogue, which needs the whole K accumulated there.
    intermediate = N // 2
    num_group_i = intermediate // GROUP_K
    split_k_1 = run.tunable(
        "split_k_1",
        PowerOfTwoFragment(
            1, helion.next_power_of_2(hidden_states.shape[1] // GROUP_K)
        ),
    )
    split_k_2 = run.tunable(
        "split_k_2",
        PowerOfTwoFragment(1, helion.next_power_of_2(num_group_i)),
    )
    fuse_act_quant = run.tunable("fuse_act_quant", BooleanFragment())
    fused_act_quant = fuse_act_quant and split_k_1 == 1

    # Both modes route through the moe_route kernel as a child site (``run``),
    # so its config is tuned with the composite's other sites. One fused launch
    # produces the aligned layout (sorted_token_ids / expert_ids) and the padded
    # routed-slot count -- replacing ``_align_routing`` -- plus, when
    # ``permuted``, the per-block packed base row (``block_base``) that both
    # GEMM stages address the expert-major *intermediate* through: GEMM1 writes
    # there (keeping it contiguous per expert) and GEMM2 reads it back there,
    # while GEMM2 scatters its weighted output to the routed slots' token-order
    # rows so the combine is always a contiguous moe_sum. The activations GEMM1
    # reads are the caller's token-order rows in both modes. The one
    # shortcut left is the dense layout at align_block_size == 1 with no
    # expert_map, where every routed slot is its own block and no routing
    # kernel is needed.
    # Either way the count flows to both GEMMs as a device tensor -- their
    # grids stay at the worst-case bound and prune the tail in-kernel, so
    # nothing reads back to the host.

    # Internal quantization: a non-fp8 activation is quantized here, one dynamic
    # scale per 128-column group, exactly as the Triton block-quant path does
    # ahead of its GEMMs -- so the routing child and both GEMM sites always see
    # fp8 plus scales, and a caller may hand over the layer's bf16 input (the
    # shape FlashInfer's block-scale kernel takes).
    # Workspace roles: ``big`` is the cache whose row is wide enough for
    # max(N, H), so it hosts GEMM1's gate_up and then GEMM2's staged output
    # (gate_up is dead once the act-quant consumed it). ``small`` hosts the
    # routing scratch -- the internally quantized activations -- and then the
    # act-quant's outputs, all of which are dead before the next one is written.
    # Every allocation in this body is therefore a view of a caller-owned cache.
    if fused_act_quant:
        # GEMM1 writes the act-quant outputs itself, so it is the one that needs
        # two free caches: hq rides workspace2, GEMM2 stages into workspace13
        # (the historical layout), and the routing scratch has no cache left --
        # it is allocated up front instead.
        big, small = workspace13, workspace2
        route_cache = None
    else:
        big, small = (workspace2, workspace13) if N >= H else (workspace13, workspace2)
        route_cache = small
    internal_quant = hidden_states.dtype != current_platform.fp8_dtype()
    if not internal_quant:
        assert a1q_scale is not None
        aq, aq_scale = hidden_states, a1q_scale
    else:
        assert a1q_scale is None
        # One row per token, like the fp8-input path: the gate_up projection
        # reads a routed slot's activation row as ``aq[slot // top_k]``.
        aq, aq_scale = _stage_pair(
            route_cache,
            hidden_states.device,
            hidden_states.numel(),
            current_platform.fp8_dtype(),
            hidden_states.shape,
            (num_tokens, hidden_states.shape[1] // GROUP_K),
        )
    # Layout outputs, set by the branch that produces them: the aligned layout
    # may carry a per-block packed base (`permuted`), the dense layout carries
    # neither.
    block_base = None
    num_valid = None
    device = hidden_states.device
    # Routing scratch, allocated up front so it lives to the end of the call.
    route_counts = torch.empty(w1.shape[0] + 1, dtype=torch.int32, device=device)
    route_ranks = torch.empty(routed, dtype=torch.int32, device=device)
    route_offs = torch.empty(w1.shape[0], dtype=torch.int32, device=device)
    route_block_offs = torch.empty(w1.shape[0], dtype=torch.int32, device=device)
    # The unfused act-quant outputs are views of the routing cache (carved here,
    # before the child launches). Nothing in this body allocates after a child
    # launch: ``moe_route`` is multi-phase, so helion allocates its grid-barrier
    # semaphore at the end of that child's call, and inside a CUDA graph a later
    # allocation in the same capture would take that block and leave the
    # recorded barrier pointing at it (faults at replay).
    hq = hq_scale = None
    if not fused_act_quant:
        hq, hq_scale = _stage_pair(
            small,
            device,
            routed * intermediate,
            torch.float8_e4m3fn,
            (routed, intermediate),
            (routed, num_group_i),
        )
    if not permuted and align_block_size == 1 and expert_map is None:
        # Dense layout: every routed slot is its own block, so the alignment --
        # and its kernel -- is skipped entirely (sorted_token_ids=None selects
        # the GEMMs' naive block assignment) and the count is the routed total.
        sorted_token_ids = None
        expert_ids = topk_ids.view(-1)
        num_tokens_post_pad = torch.full((1,), routed, dtype=torch.int32, device=device)
    else:
        # Compact routing: off-rank slots get no block, so the layout pads only
        # this rank's experts.
        max_padded, num_blocks = _align_sizes(
            num_tokens, top_k, w1.shape[0], align_block_size
        )
        sorted_token_ids = torch.empty(max_padded, dtype=torch.int32, device=device)
        num_tokens_post_pad = torch.empty(1, dtype=torch.int32, device=device)
        expert_ids = torch.empty(num_blocks, dtype=torch.int32, device=device)
        # The permuted intermediate needs the packed base row of every block;
        # leaving it unset skips that store (and its prefix scan).
        if permuted:
            # One packed base row per aligned block; a block's lanes are
            # consecutive rows from there (see `moe_block_mm`).
            block_base = torch.empty(num_blocks, dtype=torch.int32, device=device)
            num_valid = torch.empty(1, dtype=torch.int32, device=device)
        run(
            _MOE_ROUTE_CHILD,
            topk_ids,
            expert_map,
            sorted_token_ids,
            expert_ids,
            num_tokens,
            top_k,
            align_block_size,
            global_num_experts,
            w1.shape[0],  # local experts: moe_route keys its config on EP
            block_base,
            num_tokens_post_pad,
            num_valid,
            # Routing's census scratch, owned here so it outlives the launch:
            # with programmatic dependent launch the kernel can still be running
            # when its launcher returns, and a per-launch temporary would be
            # handed back to the allocator and reused mid-kernel.
            route_counts,
            route_ranks,
            route_offs,
            route_block_offs,
        )

    if internal_quant:
        # Quantize the caller's bf16 activations after routing: the two stages
        # share no data, so routing's metadata is published without waiting for
        # this pass. The buffers were carved above, before the first child
        # launch (a later allocation could take the routing kernel's barrier
        # semaphore inside a CUDA graph capture).
        fp8_min, fp8_max = get_fp8_min_max()
        run(
            _PER_TOKEN_GROUP_FP8_QUANT_CHILD,
            hidden_states,
            aq,
            aq_scale,
            GROUP_K,
            1e-10,
            fp8_min,
            fp8_max,
            False,  # scale_ue8m0: hl.dot reads fp32 scales directly
            w1_style,
        )

    # GEMM1: gate_up projection, staged in workspace2 like the Triton baseline
    # (TritonExperts' intermediate_cache1). The fused epilogue writes fp8
    # activations plus per-block scales instead of bf16 rows, both carved out
    # of that cache so the timed region allocates nothing: the fp8 rows first,
    # then the float32 scales (whose offset stays 4-byte aligned because the
    # intermediate is a multiple of GROUP_K).
    if fused_act_quant:
        # The fused epilogue writes the act-quant outputs, so they take the
        # routing cache's place and ``big`` is left for GEMM2's staging.
        hq, hq_scale = _stage_pair(
            small,
            device,
            routed * intermediate,
            torch.float8_e4m3fn,
            (routed, intermediate),
            (routed, num_group_i),
        )
        # No zeroing: the fused epilogue owns every row it writes, and it is
        # taken only without split-K.
        run(
            moe_block_mm,
            hq,
            aq,
            aq_scale,
            w1,
            w1_scale,
            sorted_token_ids,
            expert_ids,
            num_tokens,
            top_k,
            align_block_size,
            split_k_1,
            num_tokens_post_pad,
            None,
            block_base,
            False,  # fuse_moe_sum: the gate_up projection never combines
            clamp_limit,
            hq_scale,
            swap_ab_1,
            permuted,
            # Only safe when the preceding stage publishes nothing this site
            # reads, i.e. the composite's own input quant; otherwise the wait
            # also stays above it.
            prefetch_weight_1 and internal_quant,
            internal_quant and not prefetch_weight_1,
            w1_style,
        )
    else:
        gate_up = _resize_cache(big, (num_tokens, top_k, N)).view(routed, N)
        if split_k_1 > 1:
            # Split-K partials accumulate, so the output starts zeroed.
            _zero_output(gate_up)
        run(
            moe_block_mm,
            gate_up,
            aq,
            aq_scale,
            w1,
            w1_scale,
            sorted_token_ids,
            expert_ids,
            num_tokens,
            top_k,
            align_block_size,
            split_k_1,
            num_tokens_post_pad,
            None,
            block_base,
            False,  # fuse_moe_sum: the gate_up projection never combines
            None,  # clamp_limit: applied before quantizing, not in the GEMM
            None,  # output_scale: no fused epilogue
            swap_ab_1,
            permuted,
            # Only safe when the preceding stage publishes nothing this site
            # reads, i.e. the composite's own input quant; otherwise the wait
            # also stays above it.
            prefetch_weight_1 and internal_quant,
            internal_quant and not prefetch_weight_1,
            w1_style,
        )

        # silu_and_mul + per-block fp8 quant, run as a child site so the
        # composite owns its config. Routing arguments are needed only under EP:
        # the permuted layout stages its on-rank rows compactly, so the exact
        # count prunes them, while the gather/scatter layout stages by
        # routed-slot id (scattered), so it masks rows per slot from the
        # routing instead -- the same test ``ops.moe_sum`` applies. Without EP
        # every routed slot is on-rank in either layout, so every staged row is
        # valid and the count equals the row extent. Its outputs are the ones
        # allocated up front (workspace2 still holds gate_up and workspace13
        # stages GEMM2's output, so neither can host them).
        masked = expert_map is not None and not permuted
        counted = expert_map is not None and permuted
        run(
            _ACT_QUANT_CHILD,
            hq,
            gate_up,
            hq_scale,
            GROUP_K,
            clamp_limit,
            num_valid if counted else None,
            topk_ids if masked else None,
            expert_map if masked else None,
            False,  # scale_ue8m0: hl.dot reads fp32 scales directly
            w1_style,
        )

    # GEMM2: down projection over the per-routed-row quantized intermediate.
    # Each row is scaled by its routed weight in the epilogue (Triton's
    # mul_routed_weight). Unfused, the weighted rows are staged in workspace13
    # (TritonExperts' intermediate_cache3 role) and reduced over top_k by
    # moe_sum; fused (fuse_moe_sum), GEMM2 stores straight into the layer
    # output, accumulating each token's top_k contributions atomically.
    mm2_out = (
        None
        if fuse_moe_sum
        else _resize_cache(big, (num_tokens, top_k, H)).view(routed, H)
    )
    if split_k_2 > 1 or fuse_moe_sum:
        # Both accumulate -- split-K partials and the fused combine's atomics --
        # so the output starts zeroed.
        _zero_output(output if fuse_moe_sum else mm2_out)
    run(
        moe_block_mm,
        output if fuse_moe_sum else mm2_out,
        hq,
        hq_scale,
        w2,
        w2_scale,
        sorted_token_ids,
        expert_ids,
        num_tokens,
        top_k,
        align_block_size,
        split_k_2,
        num_tokens_post_pad,
        topk_weights,
        block_base,
        fuse_moe_sum,
        None,  # clamp_limit: the down projection has no act epilogue
        None,  # output_scale
        swap_ab_2,
        permuted,
        prefetch_weight_2,
        not prefetch_weight_2,
    )

    # Combine: reduce the weighted routed rows over top_k into the layer
    # output. GEMM2 writes token-order rows in both modes, so this is always
    # a contiguous moe_sum; the fused combine skipped it above. The routed ids
    # make it the pad-aware variant, which skips slots routed to another rank:
    # both layouts are compact, so GEMM2 never writes those rows and their
    # contribution from this rank is zero by construction.
    if not fuse_moe_sum:
        run(
            _MOE_SUM_CHILD,
            mm2_out.view(num_tokens, top_k, H),
            output,
            topk_ids,
            expert_map,
        )
