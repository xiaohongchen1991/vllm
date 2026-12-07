# Helion vs TRT-LLM Fused MoE on B200: Stage Decomposition, Bottleneck Classification, PDL, and Layout Effects

*Measurement report and artifact bundle. All numbers were produced on the machine and kernel
builds described in §2; every table has a machine-readable CSV in `data/` and the raw Nsight
Compute reports are listed in `ARTIFACTS.md`.*

---

## Abstract

We characterize a Helion fused MoE composite (route → gate_up GEMM → silu+block-quant →
down GEMM → top-k combine) against FlashInfer's TRT-LLM fused MoE megakernel (routing →
GEMM1 → activation → GEMM2 → finalize) on a B200, across 28 shapes: GLM-5.3 under EP=8
(K=6144, gate_up N=4096, 32 local experts) and the narrow non-EP variant (N=512, 256 local
experts), for 1 ≤ num_tokens ≤ 1024.

The main results are:

1. **End-to-end**, Helion is 3.5–11.2 % faster for EP=8 across nt 1–512 (largest at nt=16),
   and only 0.6 % slower at nt=1024; at EP=1 it is faster in every shape, by 6–72 %
   (nt=1: +72 %, nt=512: +45 %, nt=1024: +28 %), where the baseline's GEMMs collapse.
2. **Stage decomposition** shows the two designs win in different places: at large nt the
   baseline's GEMMs are the fastest in the study (EP=8 nt=1024: 126.0 µs / 67.5 µs vs Helion
   157.8 / 99.9), but its activation (58.0 µs) and finalize (12.5 µs) stages cost far more
   than Helion's fused epilogue/combine (6.5 µs, 0).
3. **Bottleneck classification** with Nsight Compute finds no compute-bound GEMM in any shape;
   the kernels are latency-bound at nt ≤ 2, memory-bound from nt ≈ 4–8, and near DRAM
   saturation (75–90 % of peak) from nt ≥ 16. The only latency-bound region at large nt is the
   baseline GEMM2 at EP=1 nt ≥ 512 (39 % BW), caused by a two-iteration K loop.
4. **PDL** is worth a *constant* 3–6 µs per composite invocation (−0.4 % to −18 %, mean
   −5.5 %, second pass −5.9 %), i.e. it removes fixed launch gaps between the five stages; it is
   not streaming overlap, and its relative value is largest at small nt.
5. **Aligned-layout dead CTAs** (the "one block per aligned segment" layout) cost between
   ≈0 % and +147 % on GEMMs in a controlled scenario-1 A/B where the live work is identical.
   The cost is CTA residency × per-CTA prologue × dispatch exposure, not memory or MMA:
   DRAM/L2/L1 bytes, LSU instructions and tensor-pipe cycles are unchanged.
6. **The baseline's EP=1 degradation is a shape effect, not a weight-size effect**: per-rank
   weight bytes are identical between EP=8 and EP=1 (805.3 MB + 402.7 MB), but EP=1 makes
   GEMM2's contraction 256 (two K iterations against a 6–8 stage pipeline) and its 8-token tile
   splits each expert into ~2.4 blocks, so the baseline runs at 56 % / 39 % BW versus
   82 % / 76 % at EP=8. Helion's own GEMM times are nearly EP-invariant (at nt=512:
   G1 139.3 vs 138.5 µs; G2 86.0 vs 73.7).

---

## 1. Testbed

**Hardware.** NVIDIA B200 (sm_100), 148 SMs, 228 KB shared memory per SM, ~126 MB L2,
theoretical DRAM bandwidth ≈ 8 TB/s (Nsight's `% of peak sustained` reference).

**Models / shapes** (Table 1). Both cases use E=256 global experts and top-k=8.

| | EP=8 (GLM-5.3 EP) | EP=1 (non-EP) |
|---|---|---|
| K (hidden) | 6144 | 6144 |
| N (gate_up width) | 4096 (intermediate 2048) | 512 (intermediate 256) |
| Local experts | 32 | 256 |
| `w1` bytes / rank | 805.3 MB | 805.3 MB |
| `w2` bytes / rank | 402.7 MB | 402.7 MB |
| on-rank slots at nt=512 | 538 | 4096 |

Note that E_local × N is invariant, so the per-rank weight footprint and the per-rank FLOPs
(≈26 GFLOP at nt=512) are the same in both cases. The per-expert slab is 8× smaller at EP=1
(3.15 MB vs 25.2 MB) but there are 8× more experts.

**Kernels.** Helion composite: `moe_route`, `moe_block_mm` (gate_up), optional
`moe_silu_and_mul_per_block_quant`, `moe_block_mm` (down), optional `moe_sum`, plus a
zero-fill kernel when split-K or the fused combine needs a pre-zeroed output. Baseline:
`routingIndices*Kernel`, `bmm_E4m3_*` (GEMM1), `activationDeepSeekKernel`, `bmm_Bfloat16_*`
(GEMM2), `finalizeKernel*`.

**Fusion rules in the composite.**

- `fuse_act_quant` is taken only when `split_k_1 == 1`; with split-K the epilogue is a separate
  kernel even if the flag is set.
- `fuse_moe_sum` folds the top-k combine into GEMM2's atomic store; otherwise `moe_sum` runs.

## 2. Methodology

- **Nsight Compute** (`--clock-control none`, `--target-processes application-only`) with the
  metric set in `scripts/metrics.txt`: duration, DRAM read/write bytes and % of peak, SM
  throughput, tensor-pipe cycles, LSU instructions, warp occupancy, long-scoreboard stalls,
  grid/block/registers/smem. Ncu flushes caches between replay passes, so per-kernel times are
  slightly colder than in the real pipeline; the per-kernel sums are therefore *not* the wall
  time.
- **End-to-end wall**: CUDA-graph replay with a cold-L2 clear between iterations, subtracting a
  clear-only graph (the benchmark tool's `do_bench_cudagraph_l2_clear`), 50 iterations × 3
  trials, minimum reported.
- **Standalone child GEMM**: `moe_block_mm.bind(args); compile_config(tuned child config)`, with
  the routing layout materialised exactly as `moe_route` writes it (padding sentinel = `routed`).
  No other kernel runs in the stream, so grid-dependency waits have no producer and no
  successor.
- **Alignment A/B**: only the root `align_block_size` changes; the tuned child GEMM config is
  kept, and the alignment is chosen as `max token per expert ≤ align ≤ min(m_G1, m_G2)` so the
  aligned layout has the same live block count as packed (scenario 1: only dead CTAs differ).
- **Verdict rule** for the bottleneck tables: `compute` if tensor ≥ 40 % or SM ≥ 60 %;
  `mem(sat)` if %BW ≥ 75; `mem` if 55 ≤ %BW < 75; `latency` if %BW < 40 or occupancy < 15;
  else `mixed`.

**Provenance.** All campaigns in this report were captured with PDL enabled, except the
"off" side of the PDL A/B (§6), which compares the PDL-disabled build against the enabled
one. Standalone child-GEMM experiments have no inter-kernel dependencies, so their PDL state
is irrelevant.

## 3. End-to-end results

![speedup](figures/fig_speedup.png)

Table 2 (wall, µs; speedup = baseline/Helion; >1 means Helion faster).

| EP | nt | Helion | baseline | speedup |
|---|---|---|---|---|
| 1 | 1 | 16.82 | 28.92 | 1.719 |
| 1 | 2 | 23.86 | 33.86 | 1.419 |
| 1 | 4 | 36.47 | 45.90 | 1.259 |
| 1 | 8 | 60.05 | 71.15 | 1.185 |
| 1 | 16 | 94.11 | 104.32 | 1.108 |
| 1 | 24 | 124.49 | 136.53 | 1.097 |
| 1 | 32 | 141.71 | 150.29 | 1.061 |
| 1 | 48 | 159.25 | 173.05 | 1.087 |
| 1 | 64 | 172.60 | 191.96 | 1.112 |
| 1 | 96 | 189.90 | 206.33 | 1.087 |
| 1 | 128 | 190.48 | 212.91 | 1.118 |
| 1 | 256 | 216.65 | 235.13 | 1.085 |
| 1 | 512 | 236.76 | 343.44 | 1.451 |
| 1 | 1024 | 303.71 | 387.26 | 1.275 |
| 8 | 1 | 38.67 | 40.01 | 1.035 |
| 8 | 2 | 46.05 | 48.82 | 1.060 |
| 8 | 4 | 63.28 | 70.24 | 1.110 |
| 8 | 8 | 76.00 | 83.51 | 1.099 |
| 8 | 16 | 103.90 | 115.54 | 1.112 |
| 8 | 24 | 140.36 | 150.20 | 1.070 |
| 8 | 32 | 136.43 | 147.18 | 1.079 |
| 8 | 48 | 162.36 | 174.17 | 1.073 |
| 8 | 64 | 171.82 | 188.39 | 1.096 |
| 8 | 96 | 190.90 | 203.47 | 1.066 |
| 8 | 128 | 197.48 | 209.90 | 1.063 |
| 8 | 256 | 214.26 | 224.79 | 1.049 |
| 8 | 512 | 231.00 | 247.31 | 1.071 |
| 8 | 1024 | 277.97 | 276.40 | 0.994 |

Observations:

- EP=8: Helion wins every shape up to nt=512 by 3.5–11.2 %, and loses only at nt=1024
  (−0.6 %), where the baseline's GEMMs win by slightly more than Helion's cheaper auxiliary
  stages save. With PDL enabled the earlier small-nt loss disappears (nt=1: 42.9 µs off vs
  38.7 µs on).
- EP=1: Helion wins every shape; the gap is largest at nt=1 (+72 %), nt=512 (+45 %) and
  nt=1024 (+28 %), where the baseline's GEMM2 breaks down, and stays 6–12 % in the mid band.

## 4. Per-sub-kernel decomposition

![stages](figures/fig_stages.png)

Table 3. Each cell is **Helion / baseline** in µs. `fused` = stage folded into another
kernel, `–` = not launched, `zero` lists Helion's zero-fill kernel(s) (baseline has none).
`Σ iso` is the sum of the isolated Ncu kernel times (caches flushed per replay pass), which
is **not additive to the wall**; `wall` is the end-to-end time from Table 2; `Σ iso − wall`
is the difference between the two. It is positive when cold-cache inflation and inter-stage
overlap exceed the inter-kernel launch gaps and negative when the gaps dominate; it is a
reconciliation term, not a pure overlap measurement (the two are separate campaigns).

| EP | nt | route H/B | G1 H/B | act H/B | G2 H/B | combine H/B | zero H | Σ iso H/B | wall H/B | Σ iso − wall H/B |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | - / 3.8 | 11.4 / 16.4 | 2.9 / 3.9 | 7.7 / 10.7 | fused / 4.0 | 4.3 | 26.3 / 38.8 | 16.8 / 28.9 | +9.5 / +9.8 |
| 1 | 2 | - / 4.3 | 14.0 / 17.3 | 3.1 / 3.7 | 9.3 / 12.7 | 4.0 / 4.1 | 2.2 | 32.6 / 42.1 | 23.9 / 33.9 | +8.7 / +8.3 |
| 1 | 4 | - / 4.5 | 24.4 / 19.7 | 3.0 / 3.7 | 13.1 / 15.6 | fused / 4.1 | 4.9 | 45.3 / 47.6 | 36.5 / 45.9 | +8.9 / +1.7 |
| 1 | 8 | - / 5.0 | 34.2 / 35.8 | 3.5 / 3.8 | 19.0 / 21.1 | fused / 4.2 | 5.2 | 62.0 / 69.9 | 60.0 / 71.2 | +1.9 / -1.2 |
| 1 | 16 | 7.2 / 5.7 | 52.6 / 53.0 | 3.3 / 3.8 | 28.7 / 30.8 | fused / 4.2 | 4.8 | 96.6 / 97.5 | 94.1 / 104.3 | +2.5 / -6.8 |
| 1 | 24 | 7.1 / 6.1 | 71.1 / 71.0 | 3.6 / 4.0 | 39.1 / 40.7 | fused / 4.3 | 5.1 | 125.9 / 126.2 | 124.5 / 136.5 | +1.4 / -10.4 |
| 1 | 32 | 8.0 / 6.4 | 80.3 / 80.1 | 3.4 / 3.9 | 46.6 / 45.8 | fused / 4.4 | 4.8 | 143.1 / 140.6 | 141.7 / 150.3 | +1.4 / -9.7 |
| 1 | 48 | 8.3 / 6.0 | 92.0 / 95.2 | 3.5 / 5.3 | 52.0 / 52.8 | fused / 4.6 | 5.1 | 160.8 / 163.9 | 159.2 / 173.1 | +1.6 / -9.2 |
| 1 | 64 | 7.3 / 6.2 | 102.0 / 103.5 | 3.6 / 5.4 | 56.1 / 58.6 | fused / 7.9 | 4.9 | 174.0 / 181.6 | 172.6 / 192.0 | +1.4 / -10.3 |
| 1 | 96 | 8.4 / 6.3 | 113.8 / 113.2 | 3.6 / 5.5 | 64.1 / 62.9 | fused / 8.0 | 5.0 | 194.8 / 195.9 | 189.9 / 206.3 | +4.9 / -10.5 |
| 1 | 128 | 7.4 / 6.2 | 113.1 / 116.2 | 3.3 / 5.3 | 60.7 / 67.2 | fused / 8.3 | 5.2 | 189.7 / 203.2 | 190.5 / 212.9 | -0.8 / -9.7 |
| 1 | 256 | 7.6 / 7.2 | 136.1 / 121.5 | 3.9 / 7.6 | 69.0 / 81.6 | fused / 9.2 | 6.3 | 222.8 / 227.0 | 216.7 / 235.1 | +6.2 / -8.1 |
| 1 | 512 | 7.4 / 7.3 | 139.3 / 188.0 | 4.3 / 12.2 | 86.0 / 132.3 | fused / 12.3 | 7.2 | 244.1 / 352.0 | 236.8 / 343.4 | +7.4 / +8.6 |
| 1 | 1024 | 9.5 / 7.3 | 154.8 / 203.1 | 5.8 / 17.2 | 135.7 / 144.9 | fused / 20.6 | 9.5 | 315.4 / 393.1 | 303.7 / 387.3 | +11.7 / +5.9 |
| 8 | 1 | 7.4 / 3.8 | 20.5 / 18.9 | 3.1 / 4.0 | 11.7 / 14.2 | fused / 3.7 | 4.2 | 46.9 / 44.7 | 38.7 / 40.0 | +8.2 / +4.7 |
| 8 | 2 | 7.5 / 4.0 | 23.8 / 22.5 | 3.6 / 3.7 | 13.9 / 17.4 | fused / 3.8 | 4.5 | 53.4 / 51.5 | 46.0 / 48.8 | +7.3 / +2.7 |
| 8 | 4 | 8.2 / 4.6 | 32.4 / 35.7 | 3.4 / 4.0 | 20.9 / 22.4 | fused / 3.8 | 4.8 | 69.8 / 70.5 | 63.3 / 70.2 | +6.5 / +0.3 |
| 8 | 8 | 7.7 / 4.7 | 40.9 / 41.2 | 3.6 / 5.0 | 24.4 / 25.0 | fused / 4.0 | 4.8 | 81.4 / 79.8 | 76.0 / 83.5 | +5.4 / -3.7 |
| 8 | 16 | 8.0 / 5.5 | 57.2 / 62.4 | 3.6 / 5.4 | 31.9 / 33.3 | fused / 3.9 | 4.9 | 105.5 / 110.5 | 103.9 / 115.5 | +1.6 / -5.0 |
| 8 | 24 | 7.9 / 5.8 | 81.4 / 83.7 | 3.8 / 5.1 | 43.7 / 45.5 | fused / 4.1 | 5.2 | 142.1 / 144.3 | 140.4 / 150.2 | +1.7 / -5.9 |
| 8 | 32 | 8.3 / 6.6 | 79.1 / 77.9 | 3.4 / 6.0 | 43.0 / 43.7 | fused / 4.2 | 5.4 | 139.3 / 138.4 | 136.4 / 147.2 | +2.9 / -8.8 |
| 8 | 48 | 8.0 / 5.6 | 92.1 / 94.9 | 3.7 / 7.4 | 50.3 / 53.4 | fused / 4.4 | 5.4 | 159.5 / 165.7 | 162.4 / 174.2 | -2.9 / -8.5 |
| 8 | 64 | 7.7 / 5.7 | 102.2 / 102.7 | 4.3 / 8.3 | 54.5 / 55.0 | fused / 7.3 | 5.6 | 174.3 / 178.9 | 171.8 / 188.4 | +2.5 / -9.4 |
| 8 | 96 | 8.9 / 5.8 | 110.4 / 111.9 | 5.2 / 10.1 | 61.1 / 60.1 | fused / 7.3 | 6.1 | 191.8 / 195.2 | 190.9 / 203.5 | +0.9 / -8.3 |
| 8 | 128 | 7.7 / 5.6 | 117.0 / 114.6 | 3.8 / 11.2 | 63.1 / 63.6 | fused / 7.3 | 6.8 | 198.3 / 202.4 | 197.5 / 209.9 | +0.9 / -7.5 |
| 8 | 256 | 10.0 / 6.7 | 135.5 / 119.2 | 4.9 / 18.5 | 64.9 / 65.7 | fused / 7.7 | 2.7 | 218.0 / 217.8 | 214.3 / 224.8 | +3.8 / -7.0 |
| 8 | 512 | 11.5 / 6.8 | 138.5 / 126.9 | 5.0 / 32.7 | 73.7 / 67.0 | fused / 8.7 | 3.5 | 232.1 / 242.0 | 231.0 / 247.3 | +1.1 / -5.3 |
| 8 | 1024 | 13.5 / 7.5 | 157.8 / 126.0 | 6.5 / 58.0 | 99.9 / 67.5 | fused / 12.5 | 5.5 | 283.2 / 271.6 | 278.0 / 276.4 | +5.2 / -4.8 |

Key observations:

- **`Σ iso` is not the wall.** The per-stage numbers are isolated Ncu kernel times with a
  cache flush between replay passes; the pipeline also overlaps stages and has launch gaps.
  The `Σ iso − wall` column shows which effect wins: at EP=8 nt=1 Helion's Σ iso is 46.9 µs
  against a wall of 38.7 µs (+8.2 µs; an eager nsys trace gives 42.3 µs of in-pipeline kernel
  time, ≈4.6 µs cold-cache inflation and ≈3.6 µs overlap), while the baseline is +4.7 µs. At
  EP=8 nt=48 Helion is −2.9 µs because launch gaps dominate there. Compare end-to-end
  behaviour with Table 2, not with Σ iso.
- **Fusion reality.** In the tuned config set, `fuse_act_quant=True` occurs at EP=1
  nt=2,16,24,32,48,64,96,128 and EP=8 nt=64, always with `split_k_1 ∈ {16, 32}`, so the fused
  epilogue is never taken and `act` is always a separate 2.9–6.5 µs kernel. The top-k combine
  is fused into GEMM2 in 27/28 cases; only EP=1 nt=2 launches `moe_sum` (4.0 µs).
- **Helion routing is skipped** at EP=1 nt ≤ 8: those configs use the dense layout
  (`permuted=False`, `align_block_size=1`, no expert map), so the slot→block mapping is derived
  in-kernel.
- **Zero-fill**: 1–2 launches, 2.2–9.5 µs total; the baseline has no equivalent.
- **Where the baseline wins at large nt** is its GEMMs (EP=8 nt=1024: 126.0/67.5 vs
  157.8/99.9, a 64 µs advantage), and **where it loses** is its auxiliary stages (act 58.0 µs
  and finalize 12.5 µs at the same shape, versus Helion's 25.5 µs of route+act+zero — a 53 µs
  Helion advantage). The two nearly cancel, leaving the baseline 1.6 µs ahead there.

## 5. Bottleneck classification of GEMM1/GEMM2

![bw](figures/fig_bw.png)

Table 4. Cell = `%BW | tensor% | occ% | sm% | TFLOP/s | verdict` (TFLOP/s from the on-rank
slot count and the Ncu duration).

**EP = 8**

| nt | H-G1 | B-G1 | H-G2 | B-G2 |
|---|---|---|---|---|
| 1 | 47\|10\|8\|15\|7.2\|latency | 47\|2\|19\|17\|7.2\|mixed | 38\|8\|6\|10\|5.8\|latency | 32\|2\|16\|11\|4.9\|latency |
| 2 | 53\|12\|6\|16\|8.2\|latency | 53\|3\|18\|18\|8.1\|mixed | 44\|9\|8\|12\|6.7\|latency | 36\|2\|17\|12\|5.5\|latency |
| 4 | 69\|15\|15\|26\|10.6\|mem | 61\|3\|20\|21\|9.3\|mem | 53\|12\|14\|24\|8.2\|latency | 48\|3\|19\|17\|7.3\|mixed |
| 8 | 70\|15\|13\|26\|14.2\|mem | 67\|4\|21\|24\|13.6\|mem | 58\|13\|18\|26\|11.8\|mem | 55\|3\|19\|20\|11.3\|mem |
| 16 | 79\|17\|15\|29\|16.3\|mem(sat) | 71\|4\|22\|25\|14.8\|mem | 67\|15\|21\|30\|13.9\|mem | 65\|4\|21\|23\|13.5\|mem |
| 24 | 85\|19\|17\|31\|19.1\|mem(sat) | 81\|4\|23\|29\|18.4\|mem(sat) | 74\|16\|22\|34\|16.7\|mem | 73\|4\|22\|26\|16.4\|mem |
| 32 | 84\|18\|17\|30\|22.4\|mem(sat) | 80\|4\|23\|29\|21.5\|mem(sat) | 73\|16\|22\|33\|19.6\|mem | 71\|4\|22\|25\|19.0\|mem |
| 48 | 87\|2\|31\|40\|29.4\|mem(sat) | 83\|5\|23\|30\|28.1\|mem(sat) | 78\|17\|23\|36\|26.4\|mem(sat) | 75\|4\|22\|27\|25.3\|mem(sat) |
| 64 | 87\|19\|17\|31\|40.3\|mem(sat) | 85\|5\|23\|30\|39.6\|mem(sat) | 79\|4\|38\|48\|36.5\|mem(sat) | 76\|4\|23\|27\|35.1\|mem(sat) |
| 96 | 88\|20\|18\|32\|51.1\|mem(sat) | 86\|9\|24\|31\|49.9\|mem(sat) | 79\|18\|40\|56\|45.7\|mem(sat) | 79\|9\|23\|29\|45.7\|mem(sat) |
| 128 | 87\|20\|9\|26\|60.7\|mem(sat) | 87\|10\|24\|32\|60.8\|mem(sat) | 79\|36\|21\|42\|55.5\|mem(sat) | 78\|9\|23\|28\|54.7\|mem(sat) |
| 256 | 78\|35\|12\|35\|103.6\|mem(sat) | 86\|19\|24\|34\|115.0\|mem(sat) | 79\|9\|36\|51\|105.4\|mem(sat) | 78\|17\|24\|31\|104.4\|mem(sat) |
| 512 | 76\|8\|23\|27\|193.9\|mem(sat) | 82\|37\|24\|50\|209.4\|mem(sat) | 71\|8\|12\|23\|180.9\|mem | 76\|34\|23\|45\|196.4\|mem(sat) |
| 1024 | 67\|15\|12\|30\|333.1\|mem | 82\|37\|24\|50\|407.5\|mem(sat) | 53\|9\|12\|25\|258.3\|latency | 76\|34\|23\|45\|380.0\|mem(sat) |

**EP = 1**

| nt | H-G1 | B-G1 | H-G2 | B-G2 |
|---|---|---|---|---|
| 1 | 27\|6\|21\|12\|4.1\|latency | 19\|1\|20\|6\|2.8\|latency | 20\|4\|8\|6\|3.1\|latency | 13\|1\|16\|7\|1.9\|latency |
| 2 | 44\|9\|15\|16\|6.7\|latency | 36\|2\|20\|13\|5.5\|latency | 32\|7\|14\|10\|4.9\|latency | 24\|1\|21\|12\|3.7\|latency |
| 4 | 51\|12\|22\|23\|8.1\|mixed | 58\|3\|19\|20\|9.2\|mem | 46\|10\|20\|15\|7.3\|mixed | 37\|2\|22\|17\|5.9\|latency |
| 8 | 67\|16\|11\|20\|11.4\|mem | 59\|3\|20\|21\|10.6\|mem | 57\|15\|21\|26\|10.2\|mem | 49\|3\|22\|22\|8.8\|mixed |
| 16 | 78\|17\|17\|28\|15.2\|mem(sat) | 75\|4\|22\|27\|14.6\|mem(sat) | 68\|15\|22\|27\|13.3\|mem | 63\|3\|23\|28\|12.2\|mem |
| 24 | 83\|18\|18\|31\|16.9\|mem(sat) | 81\|4\|23\|29\|16.3\|mem(sat) | 73\|16\|22\|29\|14.9\|mem | 69\|4\|24\|31\|14.0\|mem |
| 32 | 84\|18\|17\|31\|19.8\|mem(sat) | 82\|4\|23\|29\|19.5\|mem(sat) | 72\|16\|22\|28\|17.0\|mem | 72\|4\|24\|32\|17.0\|mem |
| 48 | 87\|19\|18\|32\|26.2\|mem(sat) | 83\|5\|23\|30\|25.0\|mem(sat) | 77\|17\|23\|30\|22.9\|mem(sat) | 72\|4\|24\|32\|21.6\|mem |
| 64 | 87\|19\|18\|32\|31.3\|mem(sat) | 86\|5\|23\|31\|31.0\|mem(sat) | 77\|17\|22\|30\|27.6\|mem(sat) | 74\|4\|25\|33\|26.7\|mem |
| 96 | 87\|19\|18\|32\|42.2\|mem(sat) | 86\|5\|24\|31\|41.8\|mem(sat) | 77\|17\|23\|30\|37.1\|mem(sat) | 75\|4\|24\|33\|36.2\|mem |
| 128 | 90\|2\|33\|30\|56.1\|mem(sat) | 87\|5\|24\|31\|53.9\|mem(sat) | 83\|2\|30\|24\|51.2\|mem(sat) | 75\|4\|24\|33\|46.6\|mem |
| 256 | 77\|8\|18\|26\|93.8\|mem(sat) | 85\|6\|24\|42\|103.6\|mem(sat) | 76\|4\|21\|25\|92.1\|mem(sat) | 63\|5\|25\|39\|77.5\|mem |
| 512 | 77\|8\|18\|26\|184.7\|mem(sat) | 56\|8\|24\|49\|135.9\|mem | 62\|5\|22\|27\|146.6\|mem | 39\|5\|25\|42\|96.1\|latency |
| 1024 | 70\|15\|12\|32\|328.4\|mem | 53\|14\|24\|47\|250.4\|mixed | 41\|5\|23\|28\|186.9\|mixed | 36\|10\|25\|42\|176.2\|latency |

Observations:

- **No compute-bound GEMM exists in this study**: tensor-pipe utilisation stays low (baseline
  19–37 %, Helion 2–36 %), SM throughput peaks at 50 % (baseline), well below the 60 % compute
  threshold. This is consistent with arithmetic intensity ≈ 2–17 FLOP/byte against an fp8 ridge
  point of ≈ 560 FLOP/byte.
- **Latency-bound at nt ≤ 2** for every kernel (occupancy < 15 % and %BW < 40 % in most cells).
- **Memory-bound from nt ≈ 4–8**, near-saturated (≥ 75 % BW) from nt ≥ 16 for most kernels.
- **The one large-nt latency case** is the baseline GEMM2 at EP=1 nt ≥ 512 (39 % BW, occupancy
  25 %, 96.1–176.2 TFLOP/s): its K loop has only `I/128 = 2` iterations, so a 6–8-stage pipeline is
  mostly prologue/drain.
- **Helion tensor% is not a reliable signal** across its compiled variants (e.g. EP=8 nt=48
  H-G1 reports 2 % while nt=32/64 report 18/20 %); the verdicts rely on %BW/SM, as the rule
  does. Baseline tensor% is stable.

## 6. PDL: programmatic dependent launch

![pdl](figures/fig_pdl.png)

A/B: the PDL-disabled build (all `gdc_wait`/`gdc_launch_dependents`/`hl.pdl_*` calls commented
out) versus the enabled build (the git-index version). Two independent passes. Every other table
in this report uses the enabled build.

Table 5. Wall time, µs, and change with PDL on.

| EP | nt | off | on | Δ | Δ% (pass 2) |
|---|---|---|---|---|---|
| 1 | 1 | 20.4 | 16.7 | −3.7 | −18.0 (−18.1) |
| 1 | 2 | 27.2 | 24.0 | −3.2 | −11.7 (−20.1) |
| 1 | 4 | 40.5 | 36.5 | −4.0 | −9.9 (−9.8) |
| 1 | 8 | 66.0 | 61.9 | −4.1 | −6.3 (−6.6) |
| 1 | 16 | 99.5 | 94.0 | −5.4 | −5.5 (−5.3) |
| 1 | 32 | 144.2 | 141.3 | −2.9 | −2.0 (−1.9) |
| 1 | 64 | 177.0 | 172.3 | −4.7 | −2.7 (−2.6) |
| 1 | 128 | 196.9 | 190.8 | −6.1 | −3.1 (−3.4) |
| 1 | 256 | 222.4 | 217.5 | −5.0 | −2.2 (−2.2) |
| 1 | 512 | 241.4 | 236.9 | −4.5 | −1.9 (−1.9) |
| 1 | 1024 | 307.0 | 303.2 | −3.8 | −1.2 (−1.1) |
| 8 | 1 | 42.9 | 38.7 | −4.2 | −9.9 (−9.7) |
| 8 | 2 | 52.5 | 46.4 | −6.2 | −11.7 (−12.0) |
| 8 | 4 | 69.9 | 63.5 | −6.4 | −9.1 (−9.4) |
| 8 | 8 | 83.1 | 76.7 | −6.4 | −7.7 (−8.0) |
| 8 | 16 | 110.0 | 104.1 | −5.9 | −5.4 (−5.3) |
| 8 | 32 | 141.8 | 136.3 | −5.5 | −3.9 (−4.0) |
| 8 | 64 | 177.9 | 172.1 | −5.8 | −3.3 (−3.3) |
| 8 | 128 | 200.8 | 196.7 | −4.1 | −2.0 (−2.2) |
| 8 | 256 | 217.8 | 214.5 | −3.3 | −1.5 (−1.5) |
| 8 | 512 | 235.3 | 231.9 | −3.4 | −1.4 (−1.2) |
| 8 | 1024 | 279.6 | 278.4 | −1.2 | −0.4 (−0.5) |

Interpretation:

- The saving is a **constant 3–6 µs per invocation**, not proportional to runtime. That is the
  signature of removing fixed launch gaps at the five stage boundaries (≈1 µs each), not of
  overlapping streaming.
- Its *relative* value is therefore largest at small nt (10–18 %) and vanishes into 1–2 % at
  large nt.
- This supersedes an earlier conclusion drawn only from nt=256/512 (where the effect is indeed
  ≈1.5 %). Ncu/nsys "overlap" spans are dominated by the grid-dependency spin and are not a
  measure of the benefit; wall time is.
- Caveat: PDL is captured inside CUDA graphs; the graph preserves the launch attribute, and the
  A/B is symmetric, so the delta is attributable to the PDL ops.

## 7. Mechanistic studies

### 7.1 The aligned-layout dead-CTA tax (scenario 1)

Setup: same tuned child GEMM config; root `align_block_size` changed from 0 (packed, one block
per local expert) to a value that covers the maximum tokens per expert and does not exceed the
smaller GEMM's m block. Then the live block count is identical and only *dead* CTAs differ.
11 shapes are feasible; 5 shapes (EP=8 nt=128, nt=1024; EP=1 nt=128, 512, 1024) cannot satisfy
the constraint and are excluded.

Table 6. Dead ratios (packed vs aligned) and GEMM deltas; dispatch = position of the block dim
in the tuned pid mapping (`tail` = outermost, dead blocks last; `spread` = interleaved).

| EP | nt | align | experts | blocks packed→aligned (dead packed/aligned) | G1 Δ | G2 Δ | dispatch G1/G2 |
|---|---|---|---|---|---|---|---|
| 8 | 4 | 4 | 7 | 32→32 (78/78 %) | +4.7 % | −1.9 % | spread/tail |
| 8 | 8 | 2 | 9 | 32→48 (72/81 %) | +0.5 % | +0.4 % | spread/tail |
| 8 | 16 | 2 | 14 | 32→80 (56/82 %) | +2.0 % | +24.4 % | spread/tail |
| 8 | 24 | 8 | 21 | 32→52 (34/60 %) | +5.8 % | −1.0 % | tail/tail |
| 8 | 32 | 8 | 20 | 32→60 (38/67 %) | +11.7 % | +5.5 % | tail/tail |
| 8 | 48 | 8 | 25 | 32→76 (22/67 %) | +51.9 % | +7.8 % | spread/tail |
| 8 | 64 | 8 | 27 | 32→92 (16/71 %) | +20.9 % | +82.9 % | tail/tail |
| 8 | 96 | 8 | 30 | 32→124 (6/76 %) | +28.1 % | +51.5 % | tail/tail |
| 8 | 256 | 16 | 32 | 32→158 (0/80 %) | +1.4 % | +146.6 % | spread/tail |
| 8 | 512 | 32 | 32 | 32→159 (0/80 %) | +3.2 % | +22.0 % | spread/tail |
| 1 | 256 | 16 | 256 | 256→368 (0/30 %) | +3.9 % | +9.8 % | spread/tail |

Findings:

- The dead-CTA penalty ranges from ≈0 % to +147 % (median +7.8 %, mean +21.9 %) and is **not**
  a function of the dead fraction. It scales with the absolute number of dead CTAs, the
  variant's per-CTA prologue, and whether those CTAs are dispatched as a tail.
- **Not memory, not MMA.** In every matched pair, DRAM bytes, L2 bytes, L1 bytes, LSU
  instructions and tensor-pipe cycles are identical (e.g. EP=8 nt=48 G1: 630 MB DRAM, 978 vs
  974 MB L2, 4.5 M LSU both, tensor 2.3 vs 2.3).
- **Not PDL.** Running the child GEMM standalone (no producer, no successor) reproduces the
  penalty exactly (190.3 vs 190.0 µs at nt=48 G1); removing `gdc_wait` changes nothing
  (190.1 µs); removing the in-loop release recovers only 16 % (159.3 µs) and no instructions.
- **It is CTA residency.** Each dead CTA still pays the kernel prologue and occupies a CTA slot
  before exiting. At nt=48 G1: 19 584 dead vs 9 600 live CTAs, occupancy 31.6 % → 18.6 %,
  achieved BW 87 % → 58 % on identical bytes, duration 95 → 143.5 µs.
- **Dispatch order matters**: with the same grid, moving the dead blocks from a tail to
  interleaved recovers part of the loss (EP=8 nt=512 G2: 94.9 → 85.3 µs; nt=48 G1 tail 174.0
  vs spread 143.5 µs), but not all of it — the distributed residency tax remains.
- **Per-CTA cost is variant-specific**, which is why the same policy gives +2 % at EP=8 nt=16
  (dead CTAs ≈ 36 instructions each, occupancy unchanged at 15.0 → 15.1 %) and +52 % at nt=48
  (≈500–750 instructions each, occupancy halved). Configs tuned under packed are not
  alignment-neutral.
- **A pid-mapping artifact amplifies it.** With `loop_orders=[[2,0,1]]` and a dynamic
  `num_blocks`, GEMM1's pid decomposition divides by a runtime value, adding 13.9 M uniform-pipe
  instructions; `hl.specialize(num_blocks)` removes them (uniform 22.1 → 8.1 M, duration
  189.8 → 143.5 µs). GEMM2's `[[2,1,0]]` mapping never had this problem, which is why the
  "extra uniform instructions" appeared only on GEMM1.
- **A cautionary regression.** Hoisting the block-level `e >= 0` check above the m loop changed
  the Triton codegen for packed GEMM2 (EP=8 nt=512): shared memory 111.4 → 115.4 KB crossed the
  2-CTA/SM threshold, instructions 18.4 → 35.4 M, duration 77.3 → 189.5 µs. The change is
  functionally unreachable in both layouts (aligned `e = -1` blocks lie beyond
  `num_tokens_post_padded` and are rejected earlier) and was reverted.

### 7.2 Why the baseline degrades at EP=1 (and why it is not the weight size)

Per-rank weight bytes and FLOPs are identical between EP=8 and EP=1 (Table 1). The baseline's
EP=1 loss comes from the shape:

- **GEMM2 contraction**: `I = 256` at EP=1 → 2 K-iterations vs 16 at EP=8. Its 6–8-stage
  pipeline is mostly prologue/drain: 39 % BW vs 76 %.
- **Token tile / mnLimit**: the baseline picks an 8-token tile at EP=1 nt=512 (16 tokens per
  expert → ~2.4 live blocks per expert) and a 64-token tile at EP=8 (one block per expert).
  The EP=1 choice re-streams each expert's slab through L2 and doubles CTA prologues; G1 runs
  at 56 % vs 82 % BW.
- **Helion is nearly EP-invariant**: at nt=512, G1 139.3 µs (EP=1) vs 138.5 (EP=8); G2 86.0 vs
  73.7. The baseline, by contrast, is 188.0 vs 126.9 µs on G1 and 132.3 vs 67.0 µs on G2.

The smaller per-expert slab at EP=1 (3.15 MB vs 25.2 MB) actually helps the baseline's duplicate
streams hit L2, so it is not an "extra Helion optimization opportunity".

## 8. Threats to validity

- **Single routing draw per shape** (fixed-seed draw 0, busiest rank for EP>1). Per-expert counts
  vary between draws; the aligned-layout conclusions are conditioned on `align ≥ max tokens per
  expert` for this draw.
- **Ncu replay flushes caches** between passes; per-kernel times are slightly colder than the
  real pipeline, and per-kernel sums are not wall time.
- **Helion `tensor%` is unreliable across compiled variants**; classification uses `%BW` and
  `sm%`.
- **`%BW` is relative to Nsight's theoretical peak sustained DRAM rate**, not a measured peak.
- **PDL inside CUDA graphs** is measured symmetrically; the delta is attributable but the
  absolute overlap may differ in eager launches.
- **Clock control is off**; measurements were repeated where it mattered (PDL pass 2, stage
  values reproduced within ~0.3 pp).
- **PDL is on for all tables except the off side of the §6 A/B**; the PDL term is 1–2 % at
  large nt and up to 18 % at small nt, so cross-table comparisons at small nt should account
  for it (all tables here use the same PDL-on setting).

## 9. Practical recommendations

1. **Keep PDL**: a consistent 3–6 µs win per invocation, 10–18 % at small nt.
2. **Use the packed layout (align=0) at EP>1** when the aligned bound would multiply the grid:
   the dead-CTA tax is real and can reach 2×. If an aligned layout is required, (a) choose a pid
   mapping that spreads the block dimension rather than making it the outermost axis, (b)
   specialize `num_blocks`/`max_padded`, and (c) keep smem below the residency threshold
   (e.g. 114 KB for 2 CTAs/SM on B200).
3. **Retune per layout**: packed-tuned configs are not alignment-neutral; aligned builds can
   differ by 2× on the same shape (nt=16 vs nt=48).
4. **Do not fold `fuse_act_quant` with split-K**: it is not taken when `split_k_1 > 1`
   (all nine such configs here keep a separate 2.9–6.5 µs epilogue).
5. **EP=1 GEMM2 is the remaining opportunity**: with a two-iteration contraction both kernels
   underuse bandwidth (Helion 61 %, baseline 39 %); fewer stages or avoiding split-K on that
   stage are the levers, not weight caching.
6. **For the baseline**, the token-tile heuristic ignores the EP partition (it sizes from
   expanded tokens over local experts), which over-provisions at EP=8 and under-tiles at EP=1.

---

## Appendix A — Reproduction

Environment: B200 (sm_100), vLLM inside `.venv`, Nsight Compute 2026.1.1, FlashInfer
(TRT-LLM Gen backend) for the baseline. Run from the repository root.

```bash
# 1. Per-sub-kernel latency, Helion + baseline, all 28 cases (duration only)
bash scripts/study_moe_bound/run_stage_profile2.sh
.venv/bin/python scripts/study_moe_bound/parse_both_stages.py

# 2. GEMM bottleneck metrics (both sides)
bash scripts/study_moe_bound/run_gemm_metrics.sh
.venv/bin/python scripts/study_moe_bound/parse_gemm_metrics.py

# 3. End-to-end wall, both sides (CUDA graph, cold L2)
.venv/bin/python scripts/study_moe_bound/wall_both.py > reports/paper/data/wall_both.csv

# 4. PDL A/B (working tree has PDL off; the script restores it)
OUT=reports/pdl  bash scripts/study_moe_bound/run_pdl_ab.sh
OUT=reports/pdl2 bash scripts/study_moe_bound/run_pdl_ab.sh
.venv/bin/python scripts/study_moe_bound/pdl_ab_report.py

# 5. Scenario-1 aligned-vs-packed A/B
OUT=reports/align3 bash scripts/study_moe_bound/run_align_ab2.sh
ALIGN_REPORTS=reports/align3 .venv/bin/python scripts/study_moe_bound/analyze_align_ab2.py

# 6. Standalone child GEMM (mechanism experiments)
.venv/bin/python scripts/study_moe_bound/run_standalone_gemm.py EP NT ALIGN g1|g2 [--code out.py]

# 7. Derived tables and figures for this report
.venv/bin/python scripts/study_moe_bound/build_paper_tables.py
.venv/bin/python scripts/study_moe_bound/make_paper_figures.py
```

Notes: the alignment A/B edits the root `align_block_size` of the case in
`vllm/kernels/helion/configs/mega_moe_block_mm/nvidia_b200.json` and restores it from a tar
backup via a shell trap; the PDL A/B restores the working tree from the index version of the
four ops files.

## Appendix B — Artifact inventory

See `ARTIFACTS.md`. In short: `data/` holds the derived CSVs; `artifacts/` holds the copied Ncu
reports for the stage, metric, alignment, standalone and PDL campaigns; the large per-case
reports for the both-sides stage table and the earlier full-metric campaign remain at
`reports/both/` and `reports/ncu/` with their regeneration commands above.
