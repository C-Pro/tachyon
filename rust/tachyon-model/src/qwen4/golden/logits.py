"""Assemble the family golden `logits.json` from the Qwen4 bench capture.

    .venv/bin/python rust/tachyon-bench/golden/capture.py \
        --model ~/.cache/qwen4-35b --out rust/tachyon-bench/golden
    .venv/bin/python rust/tachyon-model/src/qwen4/golden/logits.py \
        rust/tachyon-bench/golden rust/tachyon-model/src/qwen4/golden/logits.json

The bench capture is the oracle (one 8-token prefill plus a greedy run); this
script keeps its top-64 logits per row and the full-row logsumexp, the shape
every family's golden uses.
"""
import json
import sys
from pathlib import Path

import numpy as np

TOP = 64

src = Path(sys.argv[1])
out = Path(sys.argv[2])
meta = json.loads((src / "logits8.meta.json").read_text())
logits = np.fromfile(src / "logits8.f32", dtype="<f4").reshape(meta["shape"])
prompt_ids = json.loads((src / "prompt_ids.json").read_text())
tokens = json.loads((src / "tokens128.json").read_text())

rows = []
for pos, row in enumerate(logits):
    top = np.argsort(row)[-TOP:][::-1]
    peak = float(row.max())
    logsumexp = peak + float(np.log(np.exp(row.astype(np.float64) - peak).sum()))
    rows.append(
        {
            "pos": pos,
            "ids": [int(i) for i in top],
            "logits": [float(row[i]) for i in top],
            "logsumexp": logsumexp,
        }
    )

out.write_text(
    json.dumps(
        {
            "prompt_ids": prompt_ids,
            "logits_ids": prompt_ids[: len(logits)],
            "rows": rows,
            "tokens": tokens,
        },
        indent=1,
    )
    + "\n"
)
print(f"{len(rows)} rows, {len(prompt_ids)} prompt ids -> {out}")
