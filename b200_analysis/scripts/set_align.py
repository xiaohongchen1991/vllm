# SPDX-License-Identifier: Apache-2.0
"""Set root align_block_size for one EP/num_tokens config entry in place.

Usage: set_align.py EP NT ALIGN
"""
import json
import sys

PATH = "vllm/kernels/helion/configs/mega_moe_block_mm/nvidia_b200.json"


def main() -> None:
    ep, nt, align = (int(x) for x in sys.argv[1:4])
    entries = json.load(open(PATH))
    hits = [
        e
        for e in entries
        if e.get("key", {}).get("EP") == ep
        and e.get("key", {}).get("num_tokens") == nt
    ]
    if len(hits) != 1:
        raise SystemExit(f"expected one entry for EP={ep} nt={nt}, got {len(hits)}")
    hits[0]["config"]["root"]["align_block_size"] = align
    with open(PATH, "w") as f:
        json.dump(entries, f, indent=4)
        f.write("\n")
    print(f"EP={ep} nt={nt} align={align}")


if __name__ == "__main__":
    main()
