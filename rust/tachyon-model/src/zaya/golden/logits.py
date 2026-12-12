"""Assemble the family golden `logits.json` from the ZAYA torch capture.

    .venv/bin/python rust/tachyon-model/src/zaya/golden/logits.py

`capture.py` writes `prompt.json`, `prefill_top.json` and `greedy.json`; this
script folds them into the common shape every family's golden uses.
"""
import json
from pathlib import Path

here = Path(__file__).resolve().parent
prompt = json.loads((here / "prompt.json").read_text())
rows = json.loads((here / "prefill_top.json").read_text())
tokens = json.loads((here / "greedy.json").read_text())["tokens"]

(here / "logits.json").write_text(
    json.dumps(
        {
            "prompt_ids": prompt["ids"],
            "logits_ids": prompt["ids"],
            "rows": rows,
            "tokens": tokens,
        },
        indent=1,
    )
    + "\n"
)
print(f"{len(rows)} rows, {len(prompt['ids'])} prompt ids -> {here / 'logits.json'}")
