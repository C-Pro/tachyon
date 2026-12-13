"""Render Qwen3.5 chat-template fixtures with the reference Jinja template.

    .venv/bin/python rust/tachyon-model/src/qwen3_5/golden/template_cases.py \
        <Qwen3.5 checkpoint dir> rust/tachyon-model/src/qwen3_5/golden/template_cases.json

Any Qwen3.5 checkpoint works: the 0.8B base and mlx-community's 4-bit chat
models ship the same `chat_template.jinja`. The cases stay text-only, the
part of the template the Rust renderer implements.
"""
import json
import sys

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1])
cases = [
    ("user_only", [{"role": "user", "content": "Hi there"}], {}),
    (
        "system_thinking_off",
        [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "2+2?"}],
        {"enable_thinking": False},
    ),
    ("thinking_on", [{"role": "user", "content": "Prove it."}], {"enable_thinking": True}),
    (
        "effort_is_ignored",
        [{"role": "user", "content": "Prove it."}],
        {"reasoning_effort": "high"},
    ),
    (
        "earlier_reasoning_is_dropped",
        [
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "B", "reasoning_content": "thinking about A"},
            {"role": "user", "content": "C"},
        ],
        {"enable_thinking": True},
    ),
    (
        "reasoning_after_the_query_is_kept",
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "B", "reasoning_content": "thinking about A"},
        ],
        {},
    ),
    (
        "reasoning_inside_the_content",
        [
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "<think>\nfirst\n</think>\n\nB"},
        ],
        {},
    ),
]
out = []
for name, messages, kwargs in cases:
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **kwargs
    )
    out.append({"name": name, "messages": messages, "tools": [], "kwargs": kwargs, "text": text})
json.dump(out, open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
print(len(out), "cases")
