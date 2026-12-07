# SPDX-License-Identifier: Apache-2.0
"""Graph-mode wall time (cold L2) for Helion vs the custom baseline.

Usage:  python scripts/study_moe_bound/wall.py [--ep 8|1] [--nt N]...
Writes CSV to stdout: ep,nt,helion_us,baseline_us,speedup
"""
import argparse
import sys

import common


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", type=int, default=None)
    ap.add_argument("--nt", type=int, nargs="*", default=None)
    a = ap.parse_args()

    from vllm.benchmarks.lib.utils import default_vllm_config

    with default_vllm_config():
        kernel, baseline = common.setup()
        cache = common.empty_cache()
        print("ep,nt,helion_us,baseline_us,speedup")
        for key, args in common.cases(kernel, a.ep):
            if a.nt and key["num_tokens"] not in a.nt:
                continue
            hw = common.graph_wall(kernel, common.deep(args), cache)
            bw = common.graph_wall(baseline, common.deep(args), cache)
            print(f"{key['EP']},{key['num_tokens']},{hw:.2f},{bw:.2f},{bw / hw:.4f}", flush=True)


if __name__ == "__main__":
    main()
