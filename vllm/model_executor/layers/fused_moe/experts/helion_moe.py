# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block-FP8 routed experts on the Helion ``mega_moe_block_mm`` composite.

Opt-in through ``--moe-backend helion``; it is deliberately absent from the
``auto`` priority list. The kernel
(``vllm/kernels/helion/ops/mega_moe_block_mm.py``) consumes precomputed routing
(``topk_ids``/``topk_weights``) plus the per-128x128-block weight scales and
fuses the compact routing, the gate_up projection, silu with the per-block fp8
quantization, and the down projection into one composite launch, so this class
is a thin adapter onto that interface.

The dispatch is hybrid: the Helion composite only pays off inside a captured
CUDA graph and at small batch sizes, so it runs for at most
``min(max_cudagraph_capture_size, 1024)`` tokens and larger batches go to the
deployment's production kernel -- Triton on TP, FlashInfer CUTLASS on EP for
Hopper, and FlashInfer TRT-LLM Gen on Blackwell. Those fallbacks all take
precomputed routing (the kernel does not cover routing), i.e. the modular
interface rather than TRT-LLM's monolithic one.

Supported hardware is Hopper (sm90), Blackwell (sm100) and, for local testing,
consumer Blackwell (sm120).

Activation quantization runs in a different place per generation: Hopper lets
the composite quantize inside the kernel (the prepare step defers it), which is
how the H200 configs were tuned; Blackwell quantizes outside and hands the
kernel fp8 activations plus their scales, which is how the B200 and 5090 configs
were tuned.
"""

import itertools

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.config import (
    CUDAGraphMode,
    get_current_vllm_config_or_none,
)
from vllm.kernels.helion import get_kernel_by_name
from vllm.kernels.helion.ops.moe_silu_and_mul_per_block_quant import (
    W1_GATE_UP,
    W1_UP_GATE,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
)
from vllm.platforms import current_platform

logger = init_logger(__name__)

HELION_MOE_KERNEL = "mega_moe_block_mm"

# The Helion composite is only worth its launch overhead inside a captured CUDA
# graph, so the hybrid dispatch hands it batches up to the graph capture size,
# capped here (the ceiling also bounds what the config files must cover).
HELION_MOE_MAX_NUM_TOKENS = 1024

# 128x128 blocks: one scale per quantization group of both weight axes.
_BLOCK_SHAPE = [128, 128]

# Fallback kernel choices, passed to the dispatch op as an int so the op's
# schema stays tensor/schema-friendly (the callables themselves are resolved
# inside its body).
_FALLBACK_TRITON = 0
_FALLBACK_FLASHINFER = 1
_FALLBACK_TRTLLM = 2


def _select_fallback_kind(
    ep_size: int,
    trtllm_available: bool,
    flashinfer_available: bool,
) -> int:
    """The production kernel for batches beyond the Helion threshold.

    Blackwell runs FlashInfer TRT-LLM Gen; on Hopper the sharded (expert
    parallel) case runs FlashInfer CUTLASS and the unsharded one Triton, which
    is what vLLM picks for each. The layout a fallback needs is produced once at
    load by `prepare_fp8_weights` -- never per call -- and the Hopper two are
    driven through their production experts class. Blackwell TRT-LLM Gen still
    runs the benchmarking baseline: its kernel reads BlockMajorK-shuffled
    weights, which the Helion kernel cannot share.
    """
    p = current_platform
    if p.is_device_capability_family(100) and trtllm_available:
        return _FALLBACK_TRTLLM
    if p.is_device_capability(90) and ep_size > 1 and flashinfer_available:
        return _FALLBACK_FLASHINFER
    return _FALLBACK_TRITON


def _fallback_kind_for(moe_config: FusedMoEConfig) -> int:
    """`_select_fallback_kind` for a layer's config.

    Shared with `prepare_fp8_weights`, which runs as a static hook and only
    sees the config: the layout it converts to must be the one `apply` assumes.
    """
    from vllm.utils.flashinfer import (
        has_flashinfer_cutlass_fused_moe,
        has_flashinfer_trtllm_fused_moe,
    )

    return _select_fallback_kind(
        moe_config.moe_parallel_config.ep_size,
        trtllm_available=has_flashinfer_trtllm_fused_moe(),
        flashinfer_available=has_flashinfer_cutlass_fused_moe(),
    )


def _w1_style_for(fallback_kind: int) -> int:
    """Weight layout the fallback reads.

    CUTLASS pairs the halves of the fused gate_up at a fixed `+intermediate`
    offset (gate second), and TRT-LLM Gen reads W31 too, so those two need the
    halves swapped; Triton and the Helion kernel read vLLM's `[gate; up]`.
    """
    if fallback_kind in (_FALLBACK_FLASHINFER, _FALLBACK_TRTLLM):
        return W1_UP_GATE
    return W1_GATE_UP


_FALLBACK_BY_KIND: dict[int, str] = {
    _FALLBACK_TRITON: "TritonExperts",
    _FALLBACK_FLASHINFER: "FlashInferExperts",
    _FALLBACK_TRTLLM: "TrtLlmFp8ExpertsModular",
}

# Production experts objects, one per layer, for the batch sizes beyond the
# Helion threshold. The dispatch custom op carries an int handle because its
# schema has to stay tensor/scalar-only; the lookup runs while the graph is
# being traced, never per replayed step.
_FALLBACK_DELEGATES: dict[int, mk.FusedMoEExperts] = {}
_next_delegate_id = itertools.count()


# Experts per block exchange: 8 keeps the temporary at a few hundred MiB for the
# widest served model while staying one pass over the weights.
_SWAP_EXPERT_CHUNK = 8


def _swap_gate_up_(w: torch.Tensor, rows_dim: int = -2) -> None:
    """Swap the two halves of the fused gate_up rows, in place.

    Turns vLLM's `[gate; up]` into the `[up; gate]` ("W31") order the FlashInfer
    CUTLASS and TRT-LLM Gen kernels read -- the same permutation vLLM's own
    `swap_w13_to_w31`, but done as a block exchange so the layer keeps one copy
    of the weights instead of gaining a second one. Runs over expert chunks to
    bound the temporary.
    """
    rows = w.shape[rows_dim]
    half = rows // 2
    for start in range(0, w.shape[0], _SWAP_EXPERT_CHUNK):
        stop = min(start + _SWAP_EXPERT_CHUNK, w.shape[0])
        lo = w[start:stop].narrow(rows_dim, 0, half)
        hi = w[start:stop].narrow(rows_dim, half, half)
        tmp = lo.clone()
        lo.copy_(hi)
        hi.copy_(tmp)


def _make_fallback_delegate(
    kind: int, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig
) -> mk.FusedMoEExperts:
    """The production experts object this deployment would run."""
    if kind == _FALLBACK_FLASHINFER:
        from vllm.model_executor.layers.fused_moe.experts import (
            flashinfer_cutlass_moe,
        )

        return flashinfer_cutlass_moe.FlashInferExperts(moe_config, quant_config)
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts

    return TritonExperts(moe_config, quant_config)


_HYBRID_OP = "moe_hybrid_dispatch"


@torch.library.custom_op(
    f"vllm_helion::{_HYBRID_OP}",
    mutates_args=("output", "workspace13", "workspace2"),
)
def _moe_hybrid_dispatch(
    output: torch.Tensor,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    a1q_scale: torch.Tensor | None,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor | None,
    global_num_experts: int,
    workspace13: torch.Tensor,
    workspace2: torch.Tensor,
    clamp_limit: float | None,
    max_num_tokens: int,
    fallback_kind: int,
    w1_style: int,
    fallback_handle: int,
) -> None:
    """One opaque entry point for the small-batch Helion / large-batch fallback.

    The batch-size branch has to live inside a custom op: the fallback kernels
    are plain Python around Triton/FlashInfer launches, which torch.compile
    cannot trace, so a visible `if` in the layer would graph-break (the Helion
    linear backend solves the same problem with a fused
    ``helion_cutlass_hybrid_scaled_mm`` op). Here the branch runs eagerly against
    the real batch size, and each captured graph records just its own path.
    """
    if hidden_states.size(0) <= max_num_tokens:
        getattr(torch.ops.vllm_helion, HELION_MOE_KERNEL)(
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
            w1_style,
        )
        return
    # The deployment's own experts object (built once in `__init__`), not a
    # benchmarking baseline: its kernels, its layout, its tp/ep.
    if fallback_handle < 0:
        # Blackwell TRT-LLM Gen: no delegate, because that kernel reads
        # BlockMajorK-shuffled weights, which the Helion kernel cannot share, so
        # this path still runs the benchmarking baseline. Its weights are the
        # same W31 copy `prepare_fp8_weights` produced.
        from vllm.kernels.helion import custom_baselines

        custom_baselines.trtllm_moe_block_mm(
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
            w1_style,
        )
        return
    # The experts interface, which the delegate shares with us: it reads its
    # scales from its own quant config and takes the weights as arguments, so a
    # converted layout arrives here already applied. The layer validates SILU,
    # no `a2_scale`, no token metadata and no weight-on-input before we get here.
    _FALLBACK_DELEGATES[fallback_handle].apply(
        output=output,
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=global_num_experts,
        expert_map=expert_map,
        a1q_scale=a1q_scale,
        a2_scale=None,
        workspace13=workspace13,
        workspace2=workspace2,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )


@_moe_hybrid_dispatch.register_fake
def _moe_hybrid_dispatch_fake(*args, **kwargs) -> None:
    # Every output is a mutated argument; nothing new to allocate.
    return None


def _quantize_inside_kernel() -> bool:
    """Hopper in-kernel activation quant; Blackwell quantizes outside."""
    p = current_platform
    return p.is_cuda() and p.is_device_capability(90)


def _helion_moe_supported_device() -> bool:
    """sm90 (Hopper), sm100 (Blackwell) and sm120 (local testing)."""
    p = current_platform
    return p.is_cuda() and (
        p.is_device_capability(90)
        or p.is_device_capability_family(100)
        or p.is_device_capability(120)
    )


class HelionFp8BlockExperts(mk.FusedMoEExpertsModular):
    """Block-FP8 routed experts executed by the Helion mega MoE composite."""

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        supported, reason = mk.FusedMoEExperts.is_supported_config(
            cls,
            moe_config,
            weight_key,
            activation_key,
            activation_format,
        )
        if not supported:
            return supported, reason
        if activation_format is not mk.FusedMoEActivationFormat.Standard:
            return False, "the Helion mega kernel expects the Standard format"
        kernel = get_kernel_by_name(HELION_MOE_KERNEL)
        if kernel is None:
            return False, f"Helion kernel '{HELION_MOE_KERNEL}' is not registered"
        if getattr(kernel, "_disabled", False):
            # No tuned configs for this platform (or the kernel failed to
            # build); say so here instead of failing on the first forward.
            return False, (
                f"Helion kernel '{HELION_MOE_KERNEL}' is unavailable: "
                f"{getattr(kernel, '_disabled_reason', None)}"
            )
        vllm_config = get_current_vllm_config_or_none()
        compilation = None if vllm_config is None else vllm_config.compilation_config
        # The Helion composite is captured and replayed; without graphs it has
        # no batch size at which it beats the production kernels.
        if (
            compilation is None
            or compilation.cudagraph_mode in (None, CUDAGraphMode.NONE)
            or not compilation.max_cudagraph_capture_size
        ):
            return False, "the Helion MoE backend requires CUDA graph capture"
        return True, None

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        return _helion_moe_supported_device()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        # 128x128 block scales with dynamic per-128-group activation scales.
        return (weight_key, activation_key) == (
            kFp8Static128BlockSym,
            kFp8Dynamic128Sym,
        )

    @staticmethod
    def _supports_parallel_config(
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> bool:
        # TP shards the expert weights and EP hands the kernel an `expert_map`,
        # both of which the composite already implements.
        return True

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        # The composite applies the routed weights in the down projection's
        # epilogue and reduces over top_k itself.
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        activation_out_dim = self.adjust_N_for_activation(N, activation)
        # workspace13 stages the gate_up projection and then the down
        # projection's output, so it spans max(N, K); workspace2 stages the
        # quantized activations and the act-quant outputs, which are at most
        # `activation_out_dim` (or K) wide.
        workspace13 = (M, topk, max(N, K))
        workspace2 = (M, topk, max(activation_out_dim, K))
        return (workspace13, workspace2, (M, K))

    @property
    def expects_unquantized_inputs(self) -> bool:
        """Defer activation quantization to the kernel on Hopper.

        The composite quantizes right after its routing child when it is handed
        unquantized activations, and the Hopper configs are tuned for that
        (they carry a `per_token_group_fp8_quant` site). Blackwell takes fp8
        activations with precomputed scales.
        """
        return _quantize_inside_kernel()

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ):
        super().__init__(moe_config, quant_config)
        # Resolve the registered custom op once: `apply` then calls a
        # `torch.ops` handle, which torch.compile and CUDA-graph capture treat as
        # an opaque kernel (the op carries its own fake implementation).
        self._op = getattr(torch.ops.vllm_helion, HELION_MOE_KERNEL)

        # Helion up to the graph capture size, the deployment's production
        # kernel beyond it. Both sides see the same precomputed routing.
        vllm_config = get_current_vllm_config_or_none()
        capture = (
            0
            if vllm_config is None
            else (vllm_config.compilation_config.max_cudagraph_capture_size or 0)
        )
        self.max_num_tokens = min(capture, HELION_MOE_MAX_NUM_TOKENS)
        self.fallback_kind = _fallback_kind_for(moe_config)
        # Layout the fallback reads, decided once here so `apply` and the
        # load-time conversion cannot disagree. TRT-LLM never quantizes the
        # activations itself; the other two do (or accept fp8), so only that
        # fallback needs fp8 handed to it.
        self.w1_style = _w1_style_for(self.fallback_kind)
        self._fallback_takes_fp8 = self.fallback_kind == _FALLBACK_TRTLLM
        # The deployment's own experts object (Blackwell TRT-LLM is still
        # served by the baseline in benchmarks only, so it has no delegate).
        self._fallback_handle = -1
        if self.fallback_kind != _FALLBACK_TRTLLM:
            self._fallback_handle = next(_next_delegate_id)
            _FALLBACK_DELEGATES[self._fallback_handle] = _make_fallback_delegate(
                self.fallback_kind, moe_config, quant_config
            )
        logger.info_once(
            "Helion MoE: %s up to %d tokens, %s beyond",
            HELION_MOE_KERNEL,
            self.max_num_tokens,
            _FALLBACK_BY_KIND[self.fallback_kind],
        )

    @staticmethod
    def prepare_fp8_weights(
        layer: torch.nn.Module,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_input_scale: torch.Tensor | None,
        w2_input_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Produce the layer's weight layout for the selected fallback, once.

        Called while the model loads. The Helion kernel and the fallback share
        one copy of the weights, so the layout has to be one both can read: the
        CUTLASS and TRT-LLM kernels pair the gate/up halves at a fixed
        `+intermediate` offset, and the Helion kernel is told about the swap
        through `w1_style` (see `_w1_style_for`). Converting here, in place,
        keeps that from becoming a second copy of the expert weights.
        """
        if _w1_style_for(_fallback_kind_for(layer.moe_config)) != W1_UP_GATE:
            return w13, w2, w13_scale, w2_scale
        _swap_gate_up_(w13)
        # A 2-D scale ([E, 2 * intermediate]) carries its rows flattened.
        if w13_scale.ndim == 2:
            w13_scale = w13_scale.reshape(w13_scale.shape[0], w13.shape[-2], -1)
            _swap_gate_up_(w13_scale)
            w13_scale = w13_scale.reshape(w13_scale.shape[0], -1)
        else:
            _swap_gate_up_(w13_scale)
        return w13, w2, w13_scale, w2_scale

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        assert activation == MoEActivation.SILU
        assert expert_tokens_meta is None, "Standard format carries no metadata"
        assert a2_scale is None, "block-FP8 experts use a single activation scale"
        assert not apply_router_weight_on_input, (
            "the routed weight is applied in the down projection's epilogue"
        )
        assert self.block_shape == _BLOCK_SHAPE, (
            f"the Helion mega kernel needs 128x128 weight blocks, got "
            f"{self.block_shape}"
        )
        assert not self.quant_config.is_scale_transposed, (
            "the Helion mega kernel reads row-major activation scales"
        )
        w1_scale = self.w1_scale
        w2_scale = self.w2_scale
        assert w1_scale is not None and w2_scale is not None

        if hidden_states.dtype != self.quant_dtype:
            if _quantize_inside_kernel():
                # Hopper: the kernel quantizes, so hand it the raw activations.
                assert a1q_scale is None, (
                    "in-kernel quantization takes unquantized activations"
                )
            else:
                # Blackwell: the prepare step deferred the quantization to us.
                hidden_states, a1q_scale = moe_kernel_quantize_input(
                    hidden_states,
                    self.a1_scale,
                    self.quant_dtype,
                    self.per_act_token_quant,
                    self.block_shape,
                )
        else:
            assert a1q_scale is not None, "fp8 activations need their scales"

        if self._fallback_takes_fp8 and hidden_states.dtype != self.quant_dtype:
            # TRT-LLM takes fp8 activations only. The dtype check is static
            # under tracing, so this stays inside the compiled graph.
            hidden_states, a1q_scale = moe_kernel_quantize_input(
                hidden_states,
                self.a1_scale,
                self.quant_dtype,
                self.per_act_token_quant,
                self.block_shape,
            )
        # Helion up to the captured batch sizes, the deployment's production
        # kernel beyond, decided inside one opaque op (`_moe_hybrid_dispatch`).
        torch.ops.vllm_helion.moe_hybrid_dispatch(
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
            self.moe_config.swiglu_limit,
            self.max_num_tokens,
            self.fallback_kind,
            self.w1_style,
            self._fallback_handle,
        )
