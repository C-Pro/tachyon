#!/usr/bin/env python3
"""`mlx_lm.server` with the Qwen4 checkpoint patch of `mlx_lm_speed.py`.

A mlx-lm dev build that carries `qwen4_exp` still needs the checkpoint
remapping and the vision-tower drop before it loads this checkpoint; the
speed script applies them in-process, this wrapper applies them and then runs
the stock server, so the sweep driver can start it like any other engine:

    python3 bench/competitors/mlx_lm_server.py --model DIR --port 9001 \\
        --chat-template-args '{"enable_thinking": false}'

Every argument is mlx-lm's own (`python -m mlx_lm.server --help`).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mlx_lm_speed import patch_qwen4  # noqa: E402


def main():
    patch_qwen4()
    from mlx_lm.server import main as serve

    serve()


if __name__ == "__main__":
    main()
