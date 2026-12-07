# SPDX-License-Identifier: Apache-2.0
"""Run one moe_block_mm child GEMM standalone (no composite neighbours).

Usage: run_standalone_gemm.py EP NT ALIGN KIND   # KIND = g1 | g2

Builds the same tensors/routing draw as generate_inputs(), materialises the
routing layout the composite's moe_route child would produce (packed or
aligned), and launches the tuned child GEMM directly with its composite child
config. No other kernel runs in the stream, so the grid-dependency wait has no
producer to wait for.
"""
import sys

import torch

from vllm.benchmarks.lib.utils import default_vllm_config

CONFIG = "vllm/kernels/helion/configs/mega_moe_block_mm/nvidia_b200.json"


def main() -> None:
    ep, nt, align, kind = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    assert kind in ("g1", "g2")

    with default_vllm_config():
        import json

        import helion

        from vllm.kernels.helion.ops.mega_moe_block_mm import (
            GROUP_K,
            _align_sizes,
            _generate_input,
            moe_block_mm,
        )
        from vllm.platforms import current_platform

        E, K, N = 256, 6144, (4096 if ep == 8 else 512)
        args = _generate_input(
            E, K, N, nt, 8, current_platform.fp8_dtype(), ep, None,
            routing_seed=0, fixed_seed=True, fp8_input=True,
        )
        output, hidden_states, w1, w2, w1_scale, w2_scale, a1q_scale, topk_weights, topk_ids, expert_map, _, _, _, _ = args
        dev = hidden_states.device
        num_tokens = nt
        top_k = topk_ids.shape[1]
        routed = num_tokens * top_k
        local_experts = w1.shape[0]
        intermediate = N // 2
        H = w2.shape[1]

        # ---- routing layout (what moe_route writes) ----
        ids = topk_ids.flatten().to(torch.int64)
        local = expert_map[ids] if expert_map is not None else ids
        on_rank = local >= 0
        counts = torch.bincount(local[on_rank], minlength=local_experts)
        order = torch.argsort(local[on_rank], stable=True)
        slot_ids = torch.arange(routed, device=dev)[on_rank][order].to(torch.int32)
        n_rank = int(on_rank.sum())

        max_padded, num_blocks = _align_sizes(num_tokens, top_k, local_experts, align)
        ntp = torch.empty(1, dtype=torch.int32, device=dev)
        if align == 0:
            block_offset = torch.zeros(local_experts + 1, dtype=torch.int32, device=dev)
            block_offset[1:] = torch.cumsum(counts, 0).to(torch.int32)
            sorted_ids = torch.full((routed,), routed, dtype=torch.int32, device=dev)
            sorted_ids[:n_rank] = slot_ids
            expert_ids = None
            block_base = None
            block_offset_t = block_offset
            ntp[0] = n_rank
        else:
            a = align
            padded = torch.div(counts + a - 1, a, rounding_mode="floor") * a
            live_blocks = padded // a
            expert_ids = torch.full((num_blocks,), -1, dtype=torch.int32, device=dev)
            block_base = torch.zeros(num_blocks, dtype=torch.int32, device=dev)
            # cumulative padded base per expert
            base = torch.zeros(local_experts + 1, dtype=torch.int64, device=dev)
            base[1:] = torch.cumsum(padded, 0)
            block_start = torch.zeros(local_experts, dtype=torch.int64, device=dev)
            block_start[1:] = torch.cumsum(live_blocks, 0)[:-1]
            e_ids = torch.repeat_interleave(torch.arange(local_experts, device=dev), live_blocks)
            expert_ids[: e_ids.numel()] = e_ids.to(torch.int32)
            block_base[: e_ids.numel()] = torch.repeat_interleave(
                base[:-1], live_blocks
            ).to(torch.int32)
            # slot j of expert e sits at packed row base[e] + j
            experts_of_slot = local[on_rank][order]
            offsets = torch.zeros(local_experts, dtype=torch.int64, device=dev)
            offsets[1:] = torch.cumsum(counts, 0)[:-1]
            j = torch.arange(n_rank, device=dev) - offsets[experts_of_slot]
            rows = base[experts_of_slot] + j
            sorted_ids = torch.full((max_padded,), routed, dtype=torch.int32, device=dev)
            sorted_ids[rows] = slot_ids
            block_offset_t = None
            ntp[0] = int(padded.sum())

        entry = next(
            e for e in json.load(open(CONFIG))
            if e["key"]["EP"] == ep and e["key"]["num_tokens"] == nt
        )
        root = entry["config"]["root"]
        site = "moe_block_mm.0" if kind == "g1" else "moe_block_mm.1"
        cfg_dict = dict(entry["config"]["children"][site])
        if "--cfg-patch" in sys.argv:
            cfg_dict.update(json.loads(sys.argv[sys.argv.index("--cfg-patch") + 1]))
            print("patched config:", sys.argv[sys.argv.index("--cfg-patch") + 1], flush=True)
        cfg = helion.Config(**cfg_dict)
        permuted = root.get("permuted", False)
        print(
            f"ACCT slots={n_rank} experts={int((counts > 0).sum())} "
            f"align={align} kind={kind}",
            flush=True,
        )

        if kind == "g1":
            split_k = root.get("split_k_1", 1)
            swap_ab = root.get("swap_ab_1", False)
            out = torch.empty((routed, N), dtype=torch.bfloat16, device=dev)
            call = (
                out, hidden_states, a1q_scale, w1, w1_scale,
                sorted_ids, expert_ids, num_tokens, top_k, align, split_k, ntp,
                None, block_base, False, None, None, swap_ab,
                block_offset_t, permuted,
            )
        else:
            split_k = root.get("split_k_2", 1)
            swap_ab = root.get("swap_ab_2", False)
            fuse_sum = root.get("fuse_moe_sum", False)
            hq = torch.empty((routed, intermediate), dtype=current_platform.fp8_dtype(), device=dev)
            hq_scale = torch.empty(
                (routed, intermediate // GROUP_K), dtype=torch.float32, device=dev
            )
            out = torch.zeros(
                (num_tokens, H) if fuse_sum else (routed, H),
                dtype=torch.bfloat16,
                device=dev,
            )
            call = (
                out, hq, hq_scale, w2, w2_scale,
                sorted_ids, expert_ids, num_tokens, top_k, align, split_k, ntp,
                topk_weights, block_base, fuse_sum, None, None, swap_ab,
                block_offset_t, permuted,
            )

        torch.cuda.synchronize()
        if "--code" in sys.argv:
            path = sys.argv[sys.argv.index("--code") + 1]
            bound = moe_block_mm.bind(call)
            with open(path, "w") as fh:
                fh.write(bound.to_triton_code(cfg))
            print(f"wrote {path}", flush=True)
            return
        bound = moe_block_mm.bind(call)
        compiled = bound.compile_config(cfg)
        torch.cuda.synchronize()
        compiled(*call)
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
