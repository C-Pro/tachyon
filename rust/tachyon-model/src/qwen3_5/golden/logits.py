"""Assemble the family golden `logits.json` from the tiny Qwen3.5 fixture.

    .venv/bin/python rust/tachyon-model/src/qwen3_5/golden/logits.py \
        rust/tachyon-torch/fixtures/tiny-qwen3_5 rust/tachyon-model/src/qwen3_5/golden/logits.json

The fixture's mlx_lm capture (`gen_tiny_qwen3_5.py`) is the oracle: its first
row is the prefill's last position, the rest are greedy decode steps. Only
that prefill row fits the golden shape (rows of a prefill of the prompt);
the greedy tokens are kept whole.
"""
import json
import sys
from pathlib import Path

import numpy as np

TOP = 64

src = Path(sys.argv[1])
out = Path(sys.argv[2])
ref = json.loads((src / "reference.json").read_text())
logits = np.fromfile(src / "reference_logits.f32", dtype="<f4").reshape(ref["rows"], ref["vocab"])
prompt = ref["prompt"]
row = logits[0].astype(np.float64)
top = np.argsort(row)[-TOP:][::-1]
peak = float(row.max())
golden = {
    "prompt_ids": prompt,
    "logits_ids": prompt,
    "rows": [
        {
            "pos": len(prompt) - 1,
            "ids": [int(i) for i in top],
            "logits": [float(row[i]) for i in top],
            "logsumexp": peak + float(np.log(np.exp(row - peak).sum())),
        }
    ],
    "tokens": ref["greedy"],
}
out.write_text(json.dumps(golden, indent=1) + "\n")
print("wrote", out, "1 row,", len(golden["tokens"]), "tokens")
