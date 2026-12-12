#!/usr/bin/env python3
"""Write the fixed synthetic prompt ids for the 2k prefill arm.

The sequence is the one `qwen4_profile` builds for `TACHYON_PROFILE_OFFSETS`
(`rust/tachyon-model/src/qwen4/profile.rs`, `offset_stages`): a 64-bit LCG
seeded with `0x5eed0001`, ids `((state >> 33) % 150000) + 1000`. The wall-time
arm (`qwen4_speed` with `TACHYON_PROMPT_IDS`) and the op-profile arm therefore
prefill the same ids.

Usage: prompt.py [TOKENS] > ids.json
"""

import json
import sys

MASK = (1 << 64) - 1


def ids(n: int) -> list[int]:
    state = 0x5EED0001
    out = []
    for _ in range(n):
        state = (state * 6364136223846793005 + 1442695040888963407) & MASK
        out.append((state >> 33) % 150_000 + 1000)
    return out


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
    json.dump(ids(n), sys.stdout, separators=(",", ":"))


if __name__ == "__main__":
    main()
