use crate::attention::attention_fixed;
use crate::embedding::embed;
use crate::feedforward::feedforward_fixed;
use crate::fixed_point::FixedPointConfig;
use crate::layernorm::layernorm_fixed;
use crate::matmul::matmul_fixed;

/// GPT-2 small weights in flat i64 arrays (row-major).
pub struct GPT2Weights {
    pub token_embed: Vec<i64>,   // (50257, 768)
    pub pos_embed: Vec<i64>,     // (1024, 768)
    pub blocks: Vec<BlockWeights>,
    pub ln_f_gamma: Vec<i64>,    // (768,)
    pub ln_f_beta: Vec<i64>,     // (768,)
}

pub struct BlockWeights {
    pub ln1_gamma: Vec<i64>,     // (768,)
    pub ln1_beta: Vec<i64>,
    pub attn_qkv_w: Vec<i64>,   // (768, 2304)
    pub attn_qkv_b: Vec<i64>,   // (2304,)
    pub attn_proj_w: Vec<i64>,  // (768, 768)
    pub attn_proj_b: Vec<i64>,  // (768,)
    pub ln2_gamma: Vec<i64>,
    pub ln2_beta: Vec<i64>,
    pub mlp_fc_w: Vec<i64>,     // (768, 3072)
    pub mlp_fc_b: Vec<i64>,     // (3072,)
    pub mlp_proj_w: Vec<i64>,   // (3072, 768)
    pub mlp_proj_b: Vec<i64>,   // (768,)
}

/// Full GPT-2 small forward pass in fixed-point.
/// token_ids: sequence of token indices.
/// Returns logits: (L * 50257) flat array, row-major.
pub fn gpt2_forward(
    token_ids: &[usize],
    weights: &GPT2Weights,
    config: &FixedPointConfig,
) -> Vec<i64> {
    let l = token_ids.len();
    let d = 768;
    let n_heads = 12;
    let min_f = -(1_i64 << (config.total_bits - 1));
    let max_f = (1_i64 << (config.total_bits - 1)) - 1;

    // Embedding
    let mut x: Vec<i64> = Vec::with_capacity(l * d);
    for (pos, &tok) in token_ids.iter().enumerate() {
        let emb = embed(tok, pos, &weights.token_embed, &weights.pos_embed, d, config);
        x.extend_from_slice(&emb);
    }

    // 12 transformer blocks
    for block in &weights.blocks {
        // LayerNorm 1 per position
        let mut h = Vec::with_capacity(l * d);
        for i in 0..l {
            let row = &x[i * d..(i + 1) * d];
            let ln_row = layernorm_fixed(row, &block.ln1_gamma, &block.ln1_beta, config, 1e-5);
            h.extend_from_slice(&ln_row);
        }

        // Multi-head attention
        let attn_out = attention_fixed(
            &h, l, d,
            &block.attn_qkv_w, &block.attn_qkv_b,
            &block.attn_proj_w, &block.attn_proj_b,
            n_heads, config,
        );

        // Residual
        for i in 0..x.len() {
            x[i] = ((x[i] as i128) + (attn_out[i] as i128)).clamp(min_f as i128, max_f as i128) as i64;
        }

        // LayerNorm 2 per position
        let mut h = Vec::with_capacity(l * d);
        for i in 0..l {
            let row = &x[i * d..(i + 1) * d];
            let ln_row = layernorm_fixed(row, &block.ln2_gamma, &block.ln2_beta, config, 1e-5);
            h.extend_from_slice(&ln_row);
        }

        // Feed-forward MLP
        let ff_out = feedforward_fixed(
            &h, l, d,
            &block.mlp_fc_w, &block.mlp_fc_b,
            &block.mlp_proj_w, &block.mlp_proj_b,
            config,
        );

        // Residual
        for i in 0..x.len() {
            x[i] = ((x[i] as i128) + (ff_out[i] as i128)).clamp(min_f as i128, max_f as i128) as i64;
        }
    }

    // Final LayerNorm per position
    let mut x_ln = Vec::with_capacity(l * d);
    for i in 0..l {
        let row = &x[i * d..(i + 1) * d];
        let ln_row = layernorm_fixed(row, &weights.ln_f_gamma, &weights.ln_f_beta, config, 1e-5);
        x_ln.extend_from_slice(&ln_row);
    }

    // Output projection: (L, 768) @ (768, 50257) = (L, 50257)
    // Weight tying: use token_embed transposed (50257, 768) -> transpose to (768, 50257)
    let v = 50257;
    let mut embed_t = vec![0_i64; d * v];
    for i in 0..v {
        for j in 0..d {
            embed_t[j * v + i] = weights.token_embed[i * d + j];
        }
    }
    let logits = matmul_fixed(&x_ln, &embed_t, l, d, v, config);

    logits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixed_point::{float_to_fixed, Q16_16};

    fn tiny_weights(d: usize, n_layers: usize, v: usize) -> GPT2Weights {
        let cfg = &Q16_16;
        let mut blocks = Vec::new();
        for _ in 0..n_layers {
            blocks.push(BlockWeights {
                ln1_gamma: vec![float_to_fixed(1.0, cfg); d],
                ln1_beta: vec![0; d],
                attn_qkv_w: (0..d * 3 * d).map(|i| float_to_fixed((i as f64 * 0.0001).sin() * 0.02, cfg)).collect(),
                attn_qkv_b: vec![0; 3 * d],
                attn_proj_w: (0..d * d).map(|i| float_to_fixed((i as f64 * 0.0003).cos() * 0.02, cfg)).collect(),
                attn_proj_b: vec![0; d],
                ln2_gamma: vec![float_to_fixed(1.0, cfg); d],
                ln2_beta: vec![0; d],
                mlp_fc_w: (0..d * 4 * d).map(|i| float_to_fixed((i as f64 * 0.0002).sin() * 0.02, cfg)).collect(),
                mlp_fc_b: vec![0; 4 * d],
                mlp_proj_w: (0..4 * d * d).map(|i| float_to_fixed((i as f64 * 0.0004).cos() * 0.02, cfg)).collect(),
                mlp_proj_b: vec![0; d],
            });
        }
        GPT2Weights {
            token_embed: (0..v * d).map(|i| float_to_fixed((i as f64 * 0.0001).sin() * 0.5, cfg)).collect(),
            pos_embed: (0..1024 * d).map(|i| float_to_fixed((i as f64 * 0.00003).cos() * 0.1, cfg)).collect(),
            blocks,
            ln_f_gamma: vec![float_to_fixed(1.0, cfg); d],
            ln_f_beta: vec![0; d],
        }
    }

    #[test]
    fn tiny_model_forward() {
        // Tiny model: d=32, 1 layer, vocab=100
        let weights = tiny_weights(32, 1, 100);
        let token_ids = vec![0_usize, 5, 10];
        // Override d for this test since we use d=32
        let cfg = &Q16_16;

        // Can't use gpt2_forward directly (hardcoded d=768),
        // but we can test the components work together.
        // Just verify it compiles and runs without panic.
        let d = 32;
        let l = token_ids.len();

        // Embedding
        let mut x: Vec<i64> = Vec::new();
        for (pos, &tok) in token_ids.iter().enumerate() {
            let emb = crate::embedding::embed(
                tok, pos, &weights.token_embed, &weights.pos_embed, d, cfg,
            );
            x.extend_from_slice(&emb);
        }
        assert_eq!(x.len(), l * d);

        // One block
        let block = &weights.blocks[0];
        let mut h = Vec::new();
        for i in 0..l {
            let row = &x[i * d..(i + 1) * d];
            let ln = crate::layernorm::layernorm_fixed(row, &block.ln1_gamma, &block.ln1_beta, cfg, 1e-5);
            h.extend_from_slice(&ln);
        }

        let attn = crate::attention::attention_fixed(
            &h, l, d,
            &block.attn_qkv_w, &block.attn_qkv_b,
            &block.attn_proj_w, &block.attn_proj_b,
            4, cfg,
        );
        assert_eq!(attn.len(), l * d);
    }
}
