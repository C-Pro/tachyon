"""A tiny DFlash 2 block draft for the tiny checkpoint (hidden 256, vocab 512,
4 layers): the tensors `expected_tensors` lists, random bf16, and the
`config.json` of RadixArk's draft scaled down (2 layers, block 8, window 16 so
a short prompt wraps the draft's context ring). The draft predicts nothing
useful; the tests need it to run, to agree between backends and to keep the
state consistent.

Run with the repo's mlx venv:
    ../../../.venv/bin/python gen_tiny_dflash.py tiny-dflash
"""

import json
import sys
from pathlib import Path

import mlx.core as mx

HIDDEN, VOCAB, TARGET_LAYERS = 256, 512, 4
LAYERS, HEADS, KV, HEAD_DIM, INTER = 2, 4, 2, 64, 128
BLOCK, WINDOW, TAPS, GROUP, RANK, TOP_K = 8, 16, 2, 16, 8, 4
TARGET_IDS = [0, 2]


def main(out: Path) -> None:
    mx.random.seed(20261212)
    d, groups = HIDDEN, HIDDEN // GROUP
    q, kv = HEADS * HEAD_DIM, KV * HEAD_DIM

    def lin(rows: int, cols: int, std: float = 0.05) -> mx.array:
        return (std * mx.random.normal((rows, cols))).astype(mx.bfloat16)

    def norm(n: int) -> mx.array:
        return (1.0 + 0.2 * mx.random.normal((n,))).astype(mx.bfloat16)

    def base() -> mx.array:
        taps = [1.0 + 0.2 * mx.random.normal((2, 1, d)), 0.3 * mx.random.normal((2, TAPS - 1, d))]
        return mx.concatenate(taps, axis=1).astype(mx.bfloat16)

    w = {
        "fc.weight": lin(d, len(TARGET_IDS) * d),
        "hidden_norm.weight": norm(d),
        "norm.weight": norm(d),
        "candidate_selector.hidden_projection.weight": lin(RANK, d),
        "candidate_selector.predecessor_codebook": lin(VOCAB, RANK, 0.3),
        "candidate_selector.successor_codebook": lin(VOCAB, RANK, 0.3),
    }
    for l in range(LAYERS):
        p = f"layers.{l}."
        w[p + "input_layernorm.weight"] = norm(d)
        w[p + "post_attention_layernorm.weight"] = norm(d)
        w[p + "self_attn.q_proj.weight"] = lin(q, d)
        w[p + "self_attn.k_proj.weight"] = lin(kv, d)
        w[p + "self_attn.v_proj.weight"] = lin(kv, d)
        w[p + "self_attn.o_proj.weight"] = lin(d, q)
        w[p + "self_attn.q_norm.weight"] = norm(HEAD_DIM)
        w[p + "self_attn.k_norm.weight"] = norm(HEAD_DIM)
        w[p + "mlp.gate_proj.weight"] = lin(INTER, d)
        w[p + "mlp.up_proj.weight"] = lin(INTER, d)
        w[p + "mlp.down_proj.weight"] = lin(d, INTER)
        for conv in ("attention_conv", "mlp_conv"):
            w[p + conv + ".base_kernel"] = base()
            w[p + conv + ".kernel_projection.weight"] = lin(2 * TAPS * groups, d, 0.02)
    config = {
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": d,
        "vocab_size": VOCAB,
        "num_hidden_layers": LAYERS,
        "intermediate_size": INTER,
        "rms_norm_eps": 1e-6,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV,
        "head_dim": HEAD_DIM,
        "rope_theta": 10000.0,
        "partial_rotary_factor": 1.0,
        "rope_is_neox_style": True,
        "hidden_act": "silu",
        "is_causal": True,
        "use_sliding_window": True,
        "sliding_window": WINDOW,
        "layer_types": ["sliding_attention"] * LAYERS,
        "has_embed_tokens": False,
        "dflash_config": {
            "block_size": BLOCK,
            "target_layer_ids": TARGET_IDS,
            "mask_token_id": VOCAB - 12,
            "conv_kernel_size": TAPS,
            "conv_group_size": GROUP,
            "selector_rank": RANK,
            "selector_top_k": TOP_K,
            "num_target_layers": TARGET_LAYERS,
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out / "model.safetensors"), w, {"format": "mlx"})
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print("wrote", out, len(w), "tensors")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
