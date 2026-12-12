"""Writes `tiny-zaya/`: a small random ZAYA checkpoint and the Hugging Face
transformers outputs (bf16, CPU) the torch backend is compared against.

    python gen_tiny_zaya.py

Needs torch and transformers>=5.22. The weights are random but not
degenerate: every router class (the skip class included) is picked somewhere,
the scales and biases are away from their identity values, and the QK
temperature is not zero.
"""

import json
import pathlib

import torch
from transformers import ZayaConfig, ZayaForCausalLM

OUT = pathlib.Path(__file__).parent / "tiny-zaya"
SEED = 7
PROMPT_LEN = 24
DECODE = 10


def main():
    torch.manual_seed(SEED)
    cfg = ZayaConfig(
        vocab_size=512,
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        moe_intermediate_size=32,
        num_experts=4,
        router_hidden_size=16,
        max_position_embeddings=512,
        eos_token_id=[1, 2],
        bos_token_id=2,
        pad_token_id=0,
        rope_parameters={
            "hybrid": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
            "hybrid_sliding": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
        },
    )
    model = ZayaForCausalLM(cfg).eval()
    g = torch.Generator().manual_seed(SEED)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("qk_norm.temp"):
                p.copy_(1.0 + 0.3 * torch.randn(p.shape, generator=g))
            elif "residual_scale" in name or name.endswith("input_hidden_states_scale"):
                if name.endswith("_scale.hidden_states_scale") or name.endswith("residual_scale.residual_scale") or name.endswith("input_hidden_states_scale"):
                    p.copy_(1.0 + 0.3 * torch.randn(p.shape, generator=g))
                else:
                    p.copy_(0.2 * torch.randn(p.shape, generator=g))
            elif name.endswith("router_states_scale"):
                p.copy_(1.0 + 0.3 * torch.randn(p.shape, generator=g))
            elif name.endswith("_bias") or name.endswith(".bias"):
                p.copy_(0.2 * torch.randn(p.shape, generator=g))
            elif name.endswith("norm.weight") or name.endswith("layernorm.weight"):
                p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=g))
            elif "experts" in name:
                p.copy_(0.25 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(0.35 * torch.randn(p.shape, generator=g))
        for layer in model.model.layers:
            b = layer.mlp.gate.balancing_biases
            b.copy_(0.03 * torch.randn(b.shape, generator=g))
            b[-1] = -0.01
            layer.mlp.gate.router_mlp.out_proj.weight.mul_(4.0)
    model = model.to(torch.bfloat16)
    # Buffers stay f32 in the real checkpoint.
    for layer in model.model.layers:
        layer.mlp.gate.balancing_biases = layer.mlp.gate.balancing_biases.float()

    OUT.mkdir(exist_ok=True)
    model.save_pretrained(OUT, safe_serialization=True)
    for stale in OUT.glob("generation_config.json"):
        stale.unlink()

    ids = torch.randint(5, cfg.vocab_size, (1, PROMPT_LEN), generator=g)
    experts = {}

    def hook(i):
        def fn(module, inputs, output):
            experts[i] = output[2].reshape(-1).tolist()

        return fn

    hooks = [layer.mlp.gate.register_forward_hook(hook(i)) for i, layer in enumerate(model.model.layers)]
    with torch.no_grad():
        full = model(ids, use_cache=True)
        prefill_logits = full.logits[0].float()
        cache = full.cache if hasattr(full, "cache") else full.past_key_values
        for h in hooks:
            h.remove()
        steps = []
        # Teacher forced: random tokens, so the decode steps do not fall into
        # a fixed point of the random weights.
        tokens = torch.randint(5, cfg.vocab_size, (DECODE,), generator=g).tolist()
        for t in tokens:
            out = model(torch.tensor([[t]]), cache=cache, use_cache=True)
            steps.append(out.logits[0, -1].float().tolist())

    def rounded(rows):
        return [[round(v, 5) for v in row] for row in rows]

    golden = {
        "prompt": ids[0].tolist(),
        "experts": [experts[i] for i in range(cfg.num_hidden_layers)],
        "prefill_logits": rounded(prefill_logits.tolist()),
        "decode_tokens": tokens,
        "decode_logits": rounded(steps),
    }
    (OUT / "golden.json").write_text(json.dumps(golden))
    print("tokens", tokens, "logit range", float(prefill_logits.min()), float(prefill_logits.max()))
    print("argmax per decode step", [max(range(len(r)), key=r.__getitem__) for r in steps])
    print("experts per layer", [sorted(set(e)) for e in golden["experts"]])


if __name__ == "__main__":
    main()
