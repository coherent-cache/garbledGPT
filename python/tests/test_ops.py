"""Tests for all GPT-2 operations in fixed-point."""

import numpy as np
import pytest

from garbledgpt.fixed_point import Q8_8, Q16_16, FixedPointConfig, quantize, quantize_array


# ---- Embedding ----

class TestEmbedding:
    def test_lookup_shape(self):
        from garbledgpt.ops.embedding import embedding_lookup
        table = np.arange(10 * 4, dtype=np.int64).reshape(10, 4)
        ids = np.array([0, 3, 7])
        out = embedding_lookup(ids, table)
        assert out.shape == (3, 4)
        np.testing.assert_array_equal(out[0], table[0])
        np.testing.assert_array_equal(out[1], table[3])
        np.testing.assert_array_equal(out[2], table[7])

    def test_add_embeddings_saturation(self):
        from garbledgpt.ops.embedding import add_embeddings
        cfg = Q8_8
        max_val = (1 << (cfg.total_bits - 1)) - 1
        a = np.array([[max_val, 0]], dtype=np.int64)
        b = np.array([[100, -100]], dtype=np.int64)
        result = add_embeddings(a, b, cfg)
        assert result[0, 0] == max_val  # saturated
        assert result[0, 1] == -100

    def test_embed_combines_token_and_pos(self):
        from garbledgpt.ops.embedding import embed
        cfg = Q8_8
        tok_table = quantize_array(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), cfg)
        pos_table = quantize_array(np.array([[0.1, 0.2], [0.3, 0.4]]), cfg)
        token_ids = np.array([1, 2])
        positions = np.array([0, 1])
        result = embed(token_ids, positions, tok_table, pos_table, cfg)
        assert result.shape == (2, 2)
        # token[1]=[3,4], pos[0]=[0.1,0.2] => ~[3.1, 4.2]
        # token[2]=[5,6], pos[1]=[0.3,0.4] => ~[5.3, 6.4]


# ---- LayerNorm ----

class TestLayerNorm:
    def test_basic_normalization(self):
        from garbledgpt.ops.layernorm import layernorm_fixed
        cfg = Q16_16
        # Input: [1.0, 2.0, 3.0, 4.0] -> mean=2.5, std~1.118
        x = quantize_array(np.array([1.0, 2.0, 3.0, 4.0]), cfg)
        gamma = quantize_array(np.ones(4), cfg)
        beta = quantize_array(np.zeros(4), cfg)
        out = layernorm_fixed(x, gamma, beta, cfg)
        # Output should be roughly [-1.34, -0.45, 0.45, 1.34]
        out_float = out.astype(np.float64) / float(1 << cfg.frac_bits)
        assert out_float[0] < -1.0
        assert out_float[1] < 0.0
        assert out_float[2] > 0.0
        assert out_float[3] > 1.0
        # Should be roughly zero-mean
        assert abs(out_float.mean()) < 0.1

    def test_2d_input(self):
        from garbledgpt.ops.layernorm import layernorm_fixed
        cfg = Q16_16
        x = quantize_array(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), cfg)
        gamma = quantize_array(np.ones(3), cfg)
        beta = quantize_array(np.zeros(3), cfg)
        out = layernorm_fixed(x, gamma, beta, cfg)
        assert out.shape == (2, 3)


# ---- GELU ----

class TestGelu:
    def test_gelu_known_values(self):
        from garbledgpt.ops.gelu import gelu_fixed
        cfg = Q16_16
        # GELU(0) = 0, GELU(large) ≈ large, GELU(negative large) ≈ 0
        x = quantize_array(np.array([0.0, 3.0, -3.0, 1.0, -1.0]), cfg)
        out = gelu_fixed(x, cfg)
        out_float = out.astype(np.float64) / float(1 << cfg.frac_bits)
        assert abs(out_float[0]) < 0.01  # GELU(0) = 0
        assert abs(out_float[1] - 2.9960) < 0.01  # GELU(3) ≈ 2.996
        assert abs(out_float[2]) < 0.02  # GELU(-3) ≈ -0.004
        assert abs(out_float[3] - 0.8412) < 0.01  # GELU(1) ≈ 0.841

    def test_gelu_preserves_shape(self):
        from garbledgpt.ops.gelu import gelu_fixed
        cfg = Q8_8
        x = quantize_array(np.random.randn(3, 4), cfg)
        out = gelu_fixed(x, cfg)
        assert out.shape == (3, 4)


# ---- Softmax ----

class TestSoftmax:
    def test_softmax_sums_to_one(self):
        from garbledgpt.ops.softmax import softmax_fixed
        cfg = Q16_16
        x = quantize_array(np.array([1.0, 2.0, 3.0]), cfg)
        out = softmax_fixed(x, cfg)
        out_float = out.astype(np.float64) / float(1 << cfg.frac_bits)
        assert abs(out_float.sum() - 1.0) < 0.01

    def test_softmax_2d(self):
        from garbledgpt.ops.softmax import softmax_fixed
        cfg = Q16_16
        x = quantize_array(np.array([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]]), cfg)
        out = softmax_fixed(x, cfg, axis=-1)
        out_float = out.astype(np.float64) / float(1 << cfg.frac_bits)
        # Each row should sum to ~1.0
        for row in out_float:
            assert abs(row.sum() - 1.0) < 0.01
        # Uniform input -> uniform output
        assert abs(out_float[1, 0] - out_float[1, 1]) < 0.01


# ---- Attention ----

class TestAttention:
    def test_attention_shape(self):
        from garbledgpt.ops.attention import attention_fixed
        cfg = Q16_16
        D = 64
        L = 4
        n_heads = 4
        head_dim = D // n_heads

        x = quantize_array(np.random.randn(L, D) * 0.1, cfg)
        w_qkv = quantize_array(np.random.randn(D, 3 * D) * 0.02, cfg)
        b_qkv = quantize_array(np.zeros(3 * D), cfg)
        w_proj = quantize_array(np.random.randn(D, D) * 0.02, cfg)
        b_proj = quantize_array(np.zeros(D), cfg)

        out = attention_fixed(x, w_qkv, b_qkv, w_proj, b_proj, cfg, n_heads=n_heads)
        assert out.shape == (L, D)


# ---- Feed-Forward ----

class TestFeedForward:
    def test_feedforward_shape(self):
        from garbledgpt.ops.feedforward import feedforward_fixed
        cfg = Q16_16
        D = 64
        L = 4
        mlp_dim = D * 4

        x = quantize_array(np.random.randn(L, D) * 0.1, cfg)
        w_fc = quantize_array(np.random.randn(D, mlp_dim) * 0.02, cfg)
        b_fc = quantize_array(np.zeros(mlp_dim), cfg)
        w_proj = quantize_array(np.random.randn(mlp_dim, D) * 0.02, cfg)
        b_proj = quantize_array(np.zeros(D), cfg)

        out = feedforward_fixed(x, w_fc, b_fc, w_proj, b_proj, cfg)
        assert out.shape == (L, D)
