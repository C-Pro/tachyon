#!/usr/bin/env python3
"""Non-model child that replays the dry-run fixture over the quality protocol.

Used by the harness self-tests to prove the runner path without loading any
weights. Stdout is protocol-only.
"""

import json
import os
import sys
from pathlib import Path

FIXTURE = json.loads(Path(__file__).with_name("dryrun.json").read_text())
LOG = os.environ.get("FAKE_RUNNER_LOG")
# FAKE_RUNNER_NONDET=1 makes a repeated request answer differently.
NONDET = os.environ.get("FAKE_RUNNER_NONDET") == "1"
_repeat = {}


def fnv(text):
    """Hash that depends on the request, like a hash of generated text."""
    value = 0xCBF29CE484222325
    for byte in text.encode():
        value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return value


def record(message):
    if LOG:
        with open(LOG, "a") as handle:
            handle.write(json.dumps(message) + "\n")


def emit(message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


for line in sys.stdin:
    message = json.loads(line)
    record(message)
    kind = message.get("type")
    if kind == "hello":
        emit({"type": "ready", "id": message.get("id"),
              "protocol": "tachyon-quality/1", "backend": "fake",
              "model": "/tmp/fake", "model_sha256": "0" * 64,
              "mlx_version": "0.0", "limits_applied": True,
              "family": os.environ.get("FAKE_RUNNER_FAMILY", "qwen4"),
              "reference": "fake reference"})
    elif kind == "kld":
        key = str(message["context_tokens"])
        emit({"type": "kld", "id": message["id"],
              "context_tokens": message["context_tokens"],
              "samples": FIXTURE["kld"][key]["samples"],
              "prompt_tokens": message["context_tokens"],
              "requested": message["samples"], "dropped": 0,
              "diverged_at": None,
              "token_hashes": [fnv(f"kld:{key}")]})
    elif kind == "ruler":
        key = str(message["context_tokens"])
        emit({"type": "ruler", "id": message["id"],
              "context_tokens": message["context_tokens"],
              "n": message["n"], "scores": FIXTURE["ruler"][key],
              "token_hashes": [fnv(f"ruler:{key}:{t}")
                               for t in FIXTURE["ruler"][key]]})
    elif kind == "task":
        block = FIXTURE["tasks"][message["task"]]
        emit({"type": "task", "id": message["id"], "task": message["task"],
              "n": block["n"], "correct": block["correct"],
              "score": block["score"],
              "token_hash": fnv(f"task:{message['task']}")})
    elif kind == "determinism":
        key = str(message["context_tokens"])
        hashes = []
        for _ in range(message["repeats"]):
            count = _repeat.get(key, 0)
            _repeat[key] = count + 1
            hashes.append((fnv(f"canary:{key}") + (count if NONDET else 0))
                          & 0xFFFFFFFFFFFFFFFF)
        emit({"type": "determinism", "id": message["id"],
              "context_tokens": message["context_tokens"],
              "token_hashes": hashes})
    elif kind == "shutdown":
        emit({"type": "bye", "id": message.get("id")})
        break
