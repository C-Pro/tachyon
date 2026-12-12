"""Render Qwen4 chat-template fixtures with the reference Jinja template.

    .venv/bin/python rust/tachyon-model/src/qwen4/golden/template_cases.py \
        ~/.cache/qwen4-35b rust/tachyon-model/src/qwen4/golden/template_cases.json

The cases stay text-only: the Rust renderer serializes tool schemas with
sorted JSON keys while Jinja keeps request order, a documented divergence, so
a tools case would pin a shape the renderer deliberately does not produce.
"""
import json
import sys

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1])
cases = [
    ("user_only_high", [{"role": "user", "content": "Hi there"}], {}),
    (
        "system_effort_off",
        [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "2+2?"}],
        {"enable_thinking": False},
    ),
    ("effort_low", [{"role": "user", "content": "Prove it."}], {"reasoning_effort": "low"}),
    (
        "multi_turn_reasoning",
        [
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "B", "reasoning_content": "thinking about A"},
            {"role": "user", "content": "C"},
        ],
        {},
    ),
    (
        "developer_role",
        [{"role": "developer", "content": "Be exact."}, {"role": "user", "content": "1+1?"}],
        {},
    ),
    (
        "preserve_thinking_false",
        [
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "B", "reasoning_content": "old"},
            {"role": "user", "content": "C"},
        ],
        {"preserve_thinking": False},
    ),
]
out = []
for name, messages, kwargs in cases:
    text = tok.apply_chat_template(
        messages, tools=None, tokenize=False, add_generation_prompt=True, **kwargs
    )
    out.append({"name": name, "messages": messages, "tools": [], "kwargs": kwargs, "text": text})
json.dump(out, open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
print(len(out), "cases")
