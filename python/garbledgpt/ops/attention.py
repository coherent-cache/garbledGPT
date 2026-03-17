import numpy as np

from garbledgpt.fixed_point import FixedPointConfig, _bounds, quantize
from garbledgpt.ops.matmul import matmul_fixed
from garbledgpt.ops.softmax import softmax_fixed


def _add_bias(x: np.ndarray, bias: np.ndarray, config: FixedPointConfig) -> np.ndarray:
    """Add bias with saturation. x: (..., D) int64, bias: (D,) int64."""
    result = x.astype(np.int64) + bias.astype(np.int64)
    min_f, max_f = _bounds(config)
    return np.clip(result, min_f, max_f)


def _rescale_and_saturate(acc: np.ndarray, config: FixedPointConfig) -> np.ndarray:
    """Rescale int64 products back to fixed-point."""
    scale = 1 << config.frac_bits
    result = np.where(
        acc >= 0,
        (acc + scale // 2) // scale,
        -(((-acc) + scale // 2) // scale),
    )
    min_f, max_f = _bounds(config)
    return np.clip(result, min_f, max_f)


def attention_fixed(
    x: np.ndarray,
    w_qkv: np.ndarray,
    b_qkv: np.ndarray,
    w_proj: np.ndarray,
    b_proj: np.ndarray,
    config: FixedPointConfig,
    n_heads: int = 12,
    causal: bool = True,
) -> np.ndarray:
    """Multi-head causal self-attention in fixed-point.

    x: (L, D) int64 — input activations
    w_qkv: (D, 3*D) int64 — QKV projection weight (GPT-2 Conv1D format)
    b_qkv: (3*D,) int64 — QKV projection bias
    w_proj: (D, D) int64 — output projection weight
    b_proj: (D,) int64 — output projection bias
    Returns: (L, D) int64
    """
    x = np.asarray(x, dtype=np.int64)
    L, D = x.shape
    head_dim = D // n_heads
    scale = 1 << config.frac_bits
    min_f, max_f = _bounds(config)

    # QKV projection: (L, D) @ (D, 3D) -> (L, 3D)
    qkv = matmul_fixed(x, w_qkv, config)
    qkv = _add_bias(qkv, b_qkv, config)

    # Split into Q, K, V: each (L, D)
    q, k, v = np.split(qkv, 3, axis=-1)

    # Reshape to (n_heads, L, head_dim)
    q = q.reshape(L, n_heads, head_dim).transpose(1, 0, 2)  # (n_heads, L, head_dim)
    k = k.reshape(L, n_heads, head_dim).transpose(1, 0, 2)
    v = v.reshape(L, n_heads, head_dim).transpose(1, 0, 2)

    # Scaled dot-product attention per head
    # scores = Q @ K^T / sqrt(head_dim)
    # For fixed-point: matmul gives double-precision, rescale, then scale by 1/sqrt(d)
    inv_sqrt_d = 1.0 / np.sqrt(float(head_dim))
    inv_sqrt_d_fixed = quantize(inv_sqrt_d, config)

    attn_out = np.zeros((n_heads, L, head_dim), dtype=np.int64)

    for h in range(n_heads):
        # scores[i,j] = dot(q[i,:], k[j,:]) for each (i,j)
        # Use matmul_fixed: (L, head_dim) @ (head_dim, L) -> (L, L)
        scores = matmul_fixed(q[h], k[h].T, config)  # (L, L)

        # Scale by 1/sqrt(head_dim): multiply each element
        scores_scaled = scores.astype(np.int64) * np.int64(inv_sqrt_d_fixed)
        scores_scaled = _rescale_and_saturate(scores_scaled, config)

        # Causal mask: set future positions to large negative
        if causal and L > 1:
            mask = np.triu(np.ones((L, L), dtype=bool), k=1)
            # Use minimum fixed-point value as -inf
            scores_scaled = np.where(mask, np.int64(min_f), scores_scaled)

        # Softmax
        attn_weights = softmax_fixed(scores_scaled, config, axis=-1)  # (L, L)

        # Value aggregation: (L, L) @ (L, head_dim) -> (L, head_dim)
        attn_out[h] = matmul_fixed(attn_weights, v[h], config)

    # Concatenate heads: (n_heads, L, head_dim) -> (L, D)
    concat = attn_out.transpose(1, 0, 2).reshape(L, D)

    # Output projection: (L, D) @ (D, D) -> (L, D)
    out = matmul_fixed(concat, w_proj, config)
    out = _add_bias(out, b_proj, config)

    return out
