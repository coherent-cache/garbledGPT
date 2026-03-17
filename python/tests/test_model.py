"""Integration tests for GPT-2 fixed-point model."""

import numpy as np
import pytest

from garbledgpt.fixed_point import Q16_16, quantize_array


class TestGPT2Forward:
    """Test full GPT-2 forward pass against HuggingFace reference."""

    @pytest.fixture(scope="class")
    def hf_model(self):
        """Load HuggingFace GPT-2 for comparison."""
        import torch
        from transformers import GPT2LMHeadModel
        model = GPT2LMHeadModel.from_pretrained("../weights/gpt2")
        model.eval()
        return model

    @pytest.fixture(scope="class")
    def fixed_model(self):
        """Load fixed-point GPT-2."""
        from garbledgpt.model import GPT2Fixed
        return GPT2Fixed.from_pretrained("../weights/gpt2", Q16_16)

    def test_forward_produces_logits(self, fixed_model):
        """Model produces valid logit tensor."""
        token_ids = np.array([464])  # 'The'
        logits = fixed_model.forward(token_ids)
        assert logits.shape == (1, 50257)
        assert logits.dtype == np.int64
        # Logits should not all be the same
        assert logits.max() != logits.min()

    def test_multi_token_forward(self, fixed_model):
        """Multi-token forward pass produces correct shape."""
        token_ids = np.array([464, 2068, 7586, 21831])  # 'The quick brown fox'
        logits = fixed_model.forward(token_ids)
        assert logits.shape == (4, 50257)

    def test_embedding_matches_hf(self, fixed_model, hf_model):
        """Embedding output should match HuggingFace closely."""
        import torch

        token_ids = np.array([464])
        cfg = Q16_16
        scale = float(1 << cfg.frac_bits)

        # Fixed-point embedding
        from garbledgpt.ops.embedding import embed
        w = fixed_model.weights
        x_fixed = embed(token_ids, np.array([0]), w["embed.token"], w["embed.pos"], cfg)
        x_fixed_float = x_fixed.astype(np.float64) / scale

        # HuggingFace embedding
        with torch.no_grad():
            tok = hf_model.transformer.wte(torch.tensor([[464]]))
            pos = hf_model.transformer.wpe(torch.arange(1))
            x_hf = (tok + pos).squeeze(0).numpy()

        # Should match within Q16.16 precision (~1/65536 ≈ 1.5e-5)
        np.testing.assert_allclose(x_fixed_float, x_hf, atol=1e-4, rtol=1e-3)

    def test_block0_matches_hf(self, fixed_model, hf_model):
        """First transformer block output should be close to HuggingFace."""
        import torch
        from garbledgpt.fixed_point import _bounds
        from garbledgpt.ops.embedding import embed
        from garbledgpt.ops.layernorm import layernorm_fixed
        from garbledgpt.ops.attention import attention_fixed
        from garbledgpt.ops.feedforward import feedforward_fixed

        cfg = Q16_16
        scale = float(1 << cfg.frac_bits)
        min_f, max_f = _bounds(cfg)
        w = fixed_model.weights

        token_ids = np.array([464])
        x = embed(token_ids, np.array([0]), w["embed.token"], w["embed.pos"], cfg)
        h = layernorm_fixed(x, w["block.0.ln1.gamma"], w["block.0.ln1.beta"], cfg)
        attn = attention_fixed(h, w["block.0.attn.qkv.w"], w["block.0.attn.qkv.b"],
                               w["block.0.attn.proj.w"], w["block.0.attn.proj.b"], cfg)
        x = np.clip(x.astype(np.int64) + attn.astype(np.int64), min_f, max_f)
        h = layernorm_fixed(x, w["block.0.ln2.gamma"], w["block.0.ln2.beta"], cfg)
        ff = feedforward_fixed(h, w["block.0.mlp.fc.w"], w["block.0.mlp.fc.b"],
                               w["block.0.mlp.proj.w"], w["block.0.mlp.proj.b"], cfg)
        x = np.clip(x.astype(np.int64) + ff.astype(np.int64), min_f, max_f)
        x_float = x.astype(np.float64) / scale

        # HuggingFace block 0
        with torch.no_grad():
            tok = hf_model.transformer.wte(torch.tensor([[464]]))
            pos = hf_model.transformer.wpe(torch.arange(1))
            hf_x = tok + pos
            hf_x = hf_model.transformer.h[0](hf_x)[0]
            hf_block0 = hf_x.squeeze(0).numpy()

        # Block 0 should match reasonably well (within a few percent)
        norm_diff = np.linalg.norm(x_float - hf_block0) / np.linalg.norm(hf_block0)
        assert norm_diff < 0.01, f"Block 0 relative error too large: {norm_diff:.4f}"

    def test_generate_produces_tokens(self, fixed_model):
        """Generation loop produces new tokens."""
        np.random.seed(42)
        token_ids = [464]  # 'The'
        generated = fixed_model.generate(token_ids, max_new_tokens=5, temperature=1.0, top_k=50)
        assert len(generated) == 6  # 1 prompt + 5 new
        assert all(0 <= t < 50257 for t in generated)

    def test_precision_degradation_analysis(self, fixed_model, hf_model):
        """Measure per-layer error growth — this is a research finding, not a pass/fail test."""
        import torch
        from garbledgpt.fixed_point import _bounds
        from garbledgpt.ops.embedding import embed
        from garbledgpt.ops.layernorm import layernorm_fixed
        from garbledgpt.ops.attention import attention_fixed
        from garbledgpt.ops.feedforward import feedforward_fixed

        cfg = Q16_16
        scale = float(1 << cfg.frac_bits)
        min_f, max_f = _bounds(cfg)
        w = fixed_model.weights

        # Fixed-point trace
        token_ids = np.array([464])
        x_fp = embed(token_ids, np.array([0]), w["embed.token"], w["embed.pos"], cfg)

        # HuggingFace trace
        with torch.no_grad():
            tok = hf_model.transformer.wte(torch.tensor([[464]]))
            pos = hf_model.transformer.wpe(torch.arange(1))
            x_hf = tok + pos

        errors = []
        for i in range(12):
            p = f"block.{i}"
            # Fixed-point block
            h = layernorm_fixed(x_fp, w[f"{p}.ln1.gamma"], w[f"{p}.ln1.beta"], cfg)
            attn = attention_fixed(h, w[f"{p}.attn.qkv.w"], w[f"{p}.attn.qkv.b"],
                                   w[f"{p}.attn.proj.w"], w[f"{p}.attn.proj.b"], cfg)
            x_fp = np.clip(x_fp.astype(np.int64) + attn.astype(np.int64), min_f, max_f)
            h = layernorm_fixed(x_fp, w[f"{p}.ln2.gamma"], w[f"{p}.ln2.beta"], cfg)
            ff = feedforward_fixed(h, w[f"{p}.mlp.fc.w"], w[f"{p}.mlp.fc.b"],
                                   w[f"{p}.mlp.proj.w"], w[f"{p}.mlp.proj.b"], cfg)
            x_fp = np.clip(x_fp.astype(np.int64) + ff.astype(np.int64), min_f, max_f)

            # HuggingFace block
            with torch.no_grad():
                x_hf = hf_model.transformer.h[i](x_hf)[0]

            fp_float = x_fp.astype(np.float64) / scale
            hf_np = x_hf.squeeze(0).numpy()
            rel_err = np.linalg.norm(fp_float - hf_np) / np.linalg.norm(hf_np)
            errors.append(rel_err)

        # Block 0 should be accurate; later blocks degrade
        assert errors[0] < 0.01, f"Block 0 error too high: {errors[0]:.4f}"
        # This is a measurement test — just verify we computed errors
        assert len(errors) == 12
        print(f"\nPer-layer relative errors: {[f'{e:.4f}' for e in errors]}")
