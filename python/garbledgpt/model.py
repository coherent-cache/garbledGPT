"""Full GPT-2 small forward pass in fixed-point arithmetic."""

from __future__ import annotations

import numpy as np

from garbledgpt.fixed_point import FixedPointConfig, _bounds, quantize_array
from garbledgpt.ops.embedding import embed
from garbledgpt.ops.layernorm import layernorm_fixed
from garbledgpt.ops.attention import attention_fixed
from garbledgpt.ops.feedforward import feedforward_fixed
from garbledgpt.ops.matmul import matmul_fixed


class GPT2Fixed:
    """GPT-2 small (124M params) in fixed-point.

    Architecture: 12 layers, 12 heads, 768 embed dim, 3072 MLP dim.
    Vocab size: 50257, max position: 1024.
    """

    def __init__(self, weights: dict[str, np.ndarray], config: FixedPointConfig):
        self.config = config
        self.n_layers = 12
        self.n_heads = 12
        self.d_model = 768
        self.weights = weights

    @classmethod
    def from_pretrained(
        cls, model_dir: str, config: FixedPointConfig
    ) -> "GPT2Fixed":
        """Load GPT-2 weights and quantize to fixed-point."""
        from garbledgpt.weights import load_gpt2_weights, quantize_weights

        float_weights = load_gpt2_weights(model_dir)
        fixed_weights = quantize_weights(float_weights, config)
        return cls(fixed_weights, config)

    def forward(self, token_ids: np.ndarray) -> np.ndarray:
        """Forward pass. token_ids: (L,) int -> logits: (L, V) int64."""
        w = self.weights
        cfg = self.config
        min_f, max_f = _bounds(cfg)
        L = len(token_ids)

        # Embedding: token + positional
        positions = np.arange(L)
        x = embed(token_ids, positions, w["embed.token"], w["embed.pos"], cfg)

        # 12 transformer blocks
        for i in range(self.n_layers):
            p = f"block.{i}"

            # LayerNorm 1
            h = layernorm_fixed(x, w[f"{p}.ln1.gamma"], w[f"{p}.ln1.beta"], cfg)

            # Multi-head attention
            attn_out = attention_fixed(
                h,
                w[f"{p}.attn.qkv.w"],
                w[f"{p}.attn.qkv.b"],
                w[f"{p}.attn.proj.w"],
                w[f"{p}.attn.proj.b"],
                cfg,
                n_heads=self.n_heads,
            )

            # Residual connection
            x = x.astype(np.int64) + attn_out.astype(np.int64)
            x = np.clip(x, min_f, max_f)

            # LayerNorm 2
            h = layernorm_fixed(x, w[f"{p}.ln2.gamma"], w[f"{p}.ln2.beta"], cfg)

            # Feed-forward MLP
            ff_out = feedforward_fixed(
                h,
                w[f"{p}.mlp.fc.w"],
                w[f"{p}.mlp.fc.b"],
                w[f"{p}.mlp.proj.w"],
                w[f"{p}.mlp.proj.b"],
                cfg,
            )

            # Residual connection
            x = x.astype(np.int64) + ff_out.astype(np.int64)
            x = np.clip(x, min_f, max_f)

        # Final LayerNorm
        x = layernorm_fixed(x, w["ln_f.gamma"], w["ln_f.beta"], cfg)

        # Output projection: multiply by token embedding transposed (weight tying)
        # (L, 768) @ (768, 50257) -> (L, 50257)
        logits = matmul_fixed(x, w["embed.token"].T, cfg)

        return logits

    def generate(
        self,
        token_ids: list[int],
        max_new_tokens: int = 20,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> list[int]:
        """Autoregressive generation. Returns full sequence including prompt."""
        sequence = list(token_ids)
        scale = 1 << self.config.frac_bits

        for _ in range(max_new_tokens):
            if len(sequence) > 1024:
                context = sequence[-1024:]
            else:
                context = sequence

            input_ids = np.array(context, dtype=np.int64)
            logits = self.forward(input_ids)

            # Take logits for last position
            last_logits = logits[-1]  # (V,) int64

            # Convert to float for sampling
            logits_float = last_logits.astype(np.float64) / float(scale)

            if temperature != 1.0:
                logits_float = logits_float / temperature

            if top_k is not None:
                # Zero out everything outside top-k
                topk_indices = np.argpartition(logits_float, -top_k)[-top_k:]
                mask = np.full_like(logits_float, -np.inf)
                mask[topk_indices] = logits_float[topk_indices]
                logits_float = mask

            # Softmax for probabilities
            logits_float = logits_float - np.max(logits_float)
            probs = np.exp(logits_float)
            probs = probs / probs.sum()

            # Sample
            next_token = int(np.random.choice(len(probs), p=probs))
            sequence.append(next_token)

        return sequence
