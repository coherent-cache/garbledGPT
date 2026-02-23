from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .fixed_point import FixedPointConfig, quantize_array


PARAM_MAP = {
    "transformer.wte.weight": "embed.token",
    "transformer.wpe.weight": "embed.pos",
    "transformer.h.{i}.ln_1.weight": "block.{i}.ln1.gamma",
    "transformer.h.{i}.ln_1.bias": "block.{i}.ln1.beta",
    "transformer.h.{i}.attn.c_attn.weight": "block.{i}.attn.qkv.w",
    "transformer.h.{i}.attn.c_attn.bias": "block.{i}.attn.qkv.b",
    "transformer.h.{i}.attn.c_proj.weight": "block.{i}.attn.proj.w",
    "transformer.h.{i}.attn.c_proj.bias": "block.{i}.attn.proj.b",
    "transformer.h.{i}.ln_2.weight": "block.{i}.ln2.gamma",
    "transformer.h.{i}.ln_2.bias": "block.{i}.ln2.beta",
    "transformer.h.{i}.mlp.c_fc.weight": "block.{i}.mlp.fc.w",
    "transformer.h.{i}.mlp.c_fc.bias": "block.{i}.mlp.fc.b",
    "transformer.h.{i}.mlp.c_proj.weight": "block.{i}.mlp.proj.w",
    "transformer.h.{i}.mlp.c_proj.bias": "block.{i}.mlp.proj.b",
    "transformer.ln_f.weight": "ln_f.gamma",
    "transformer.ln_f.bias": "ln_f.beta",
}


_BLOCK_PATTERN = re.compile(r"^transformer\.h\.(\d+)\.(.+)$")


def _map_param_name(name: str) -> str:
    if name in PARAM_MAP:
        return PARAM_MAP[name]
    block_match = _BLOCK_PATTERN.match(name)
    if not block_match:
        return name

    idx = block_match.group(1)
    templated = f"transformer.h.{{i}}.{block_match.group(2)}"
    mapped = PARAM_MAP.get(templated)
    if mapped is None:
        return name
    return mapped.format(i=idx)


def load_gpt2_weights(model_dir: str) -> dict[str, np.ndarray]:
    model_path = Path(model_dir)
    try:
        import torch
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise RuntimeError(
            "Loading GPT-2 weights requires transformers and torch."
        ) from exc

    model = AutoModelForCausalLM.from_pretrained(str(model_path))
    state_dict = model.state_dict()

    output: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for name, tensor in state_dict.items():
            mapped = _map_param_name(name)
            output[mapped] = tensor.detach().cpu().numpy().astype(np.float32, copy=False)
    return output


def quantize_weights(
    weights: dict[str, np.ndarray], config: FixedPointConfig
) -> dict[str, np.ndarray]:
    return {k: quantize_array(v, config) for k, v in weights.items()}
